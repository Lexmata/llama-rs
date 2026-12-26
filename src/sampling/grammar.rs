//! Grammar-constrained sampling for structured output
//!
//! This module implements real token-masking enforcement for three grammar
//! families. Enforcement works over **vocab token strings** (not single chars):
//! a token is masked out iff its *entire* string cannot be consumed from the
//! current match state (byte-level-BPE / multi-char tokens are handled).
//!
//! - **Regular expressions** — enforced. The pattern is compiled to a Thompson
//!   NFA over chars for the supported subset (literals, `.`, char classes
//!   `[...]` with ranges/negation, `\d`/`\w`/`\s` and negations, quantifiers
//!   `* + ?`, grouping `(...)`, concatenation, and alternation `|`). The NFA's
//!   active state-set is advanced per accepted token; a token is masked when
//!   feeding its chars drives the NFA to the empty (dead) set. Patterns that use
//!   features outside this subset fail to compile and fall back to permissive
//!   (advisory) behavior.
//! - **Context-free grammars (GBNF)** — enforced via a stack-based CFG matcher.
//!   The rule AST is normalized (literals expand to per-char terminals;
//!   `?`/`*`/`+` desugar to synthetic recursive rules) and the matcher tracks a
//!   set of partial-parse stacks. Continuation terminals are derived by
//!   expanding nonterminals/alternatives at the stack tops; a token is masked
//!   when its chars cannot be derived. Grammars that reference an undefined rule
//!   fall back to permissive behavior. (A very large / deeply-nullable grammar
//!   may hit an expansion cap and conservatively under-allow rather than admit
//!   invalid tokens.)
//! - **JSON** — enforced as **structural** JSON. A pushdown state machine tracks
//!   container nesting and the per-position expectation (value / object-key /
//!   colon / comma-or-close) plus string/number/literal lexing, so tokens that
//!   would make `generated + token` a non-prefix of any valid JSON document are
//!   masked (e.g. an unquoted key, or a value where a key is expected). The
//!   top-level document is constrained to an object or array. Schema /
//!   `required_fields` constraints beyond structural validity are **not** yet
//!   enforced (the schema is stored but ignored by the filter).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Grammar constraint for token sampling
#[derive(Debug, Clone, Default)]
pub enum Grammar {
    /// JSON output constraint
    Json(JsonGrammar),
    /// Regular expression pattern
    Regex(RegexGrammar),
    /// Context-free grammar (GBNF format)
    Gbnf(GbnfGrammar),
    /// Choice between multiple strings
    Choice(Vec<String>),
    /// No constraint
    #[default]
    None,
}

// ===========================================================================
// Shared character matcher (used by both the regex NFA and the GBNF matcher)
// ===========================================================================

/// A predicate matching exactly one character.
#[derive(Debug, Clone)]
enum CharMatcher {
    /// A specific literal character.
    Literal(char),
    /// `.` — any character.
    Any,
    /// `\d`
    Digit,
    /// `\D`
    NotDigit,
    /// `\w`
    Word,
    /// `\W`
    NotWord,
    /// `\s`
    Space,
    /// `\S`
    NotSpace,
    /// A `[...]` character class.
    Class(CharClass),
}

/// A `[...]` character class body.
#[derive(Debug, Clone)]
struct CharClass {
    negated: bool,
    items: Vec<ClassItem>,
}

/// A single item inside a character class.
#[derive(Debug, Clone)]
enum ClassItem {
    Char(char),
    Range(char, char),
    Digit,
    Word,
    Space,
}

impl ClassItem {
    fn matches(&self, c: char) -> bool {
        match self {
            ClassItem::Char(x) => *x == c,
            ClassItem::Range(a, b) => *a <= c && c <= *b,
            ClassItem::Digit => c.is_ascii_digit(),
            ClassItem::Word => c.is_ascii_alphanumeric() || c == '_',
            ClassItem::Space => c.is_ascii_whitespace(),
        }
    }
}

impl CharMatcher {
    fn matches(&self, c: char) -> bool {
        match self {
            CharMatcher::Literal(x) => *x == c,
            CharMatcher::Any => true,
            CharMatcher::Digit => c.is_ascii_digit(),
            CharMatcher::NotDigit => !c.is_ascii_digit(),
            CharMatcher::Word => c.is_ascii_alphanumeric() || c == '_',
            CharMatcher::NotWord => !(c.is_ascii_alphanumeric() || c == '_'),
            CharMatcher::Space => c.is_ascii_whitespace(),
            CharMatcher::NotSpace => !c.is_ascii_whitespace(),
            CharMatcher::Class(cc) => {
                let hit = cc.items.iter().any(|it| it.matches(c));
                hit ^ cc.negated
            }
        }
    }
}

// ===========================================================================
// JSON structural grammar
// ===========================================================================

/// JSON grammar constraint.
///
/// Filtering enforces **structural** JSON validity via a pushdown state machine
/// (see module docs). The `schema` / `required_fields` / `allow_any` fields are
/// stored but the token filter enforces structure only; schema-field
/// constraints beyond structure are not yet applied.
#[derive(Debug, Clone)]
pub struct JsonGrammar {
    /// JSON schema (optional)
    pub schema: Option<String>,
    /// Whether to allow any valid JSON
    pub allow_any: bool,
    /// Required fields for objects
    pub required_fields: Vec<String>,
}

impl Default for JsonGrammar {
    fn default() -> Self {
        Self {
            schema: None,
            allow_any: true,
            required_fields: Vec::new(),
        }
    }
}

impl JsonGrammar {
    /// Create a grammar for any valid JSON
    pub fn any() -> Self {
        Self::default()
    }

    /// Create a grammar carrying a JSON schema.
    ///
    /// The schema is stored for future use but is **not** enforced during token
    /// filtering today; only structural JSON validity is applied (see module
    /// docs).
    pub fn with_schema(schema: impl Into<String>) -> Self {
        Self {
            schema: Some(schema.into()),
            allow_any: false,
            required_fields: Vec::new(),
        }
    }
}

/// Container kind on the JSON parse stack.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Container {
    Object,
    Array,
}

/// Structural expectation for the next non-whitespace character.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Expect {
    /// Top-level, before the document value: only `{` or `[` (or whitespace).
    TopValue,
    /// A value must begin here (after `:`, or after `,` in an array).
    Value,
    /// Beginning of an array element: a value, or `]` (empty array).
    ArrayValueOrClose,
    /// Right after `{`: a `"` key or `}` (empty object).
    ObjKeyOrClose,
    /// After `,` in an object: a `"` key.
    ObjKey,
    /// After an object key string: `:`.
    Colon,
    /// After a completed value: consult the stack top for `,` / `]` / `}`.
    AfterValue,
}

/// Numeric lexer sub-state (JSON number grammar).
#[derive(Debug, Clone, Copy, PartialEq)]
enum NumSt {
    LeadMinus,
    Zero,
    Int,
    DotNeedDigit,
    Frac,
    ExpSign,
    ExpNeedDigit,
    Exp,
}

/// Token-level lexer state (spans multiple characters).
#[derive(Debug, Clone, Copy)]
enum Lex {
    None,
    Str { is_key: bool, escape: bool, uni: u8 },
    Num(NumSt),
    Lit { s: &'static str, pos: usize },
}

enum NumRes {
    Ok,
    Complete,
    Invalid,
}

/// Incremental structural-JSON prefix validator.
///
/// `feed` returns `false` when a character makes the accumulated text no longer
/// a prefix of any valid JSON document; otherwise the state advances and returns
/// `true`. A mid-string / mid-number position is a valid prefix.
#[derive(Debug)]
struct JsonPrefixState {
    stack: Vec<Container>,
    expect: Expect,
    lex: Lex,
}

/// Manual so `clone_from` reuses the stack's allocation: the mask pass
/// resets one scratch state per token instead of allocating a clone.
impl Clone for JsonPrefixState {
    fn clone(&self) -> Self {
        Self {
            stack: self.stack.clone(),
            expect: self.expect,
            lex: self.lex,
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.stack.clone_from(&source.stack);
        self.expect = source.expect;
        self.lex = source.lex;
    }
}

impl JsonPrefixState {
    fn new() -> Self {
        Self {
            stack: Vec::new(),
            expect: Expect::TopValue,
            lex: Lex::None,
        }
    }

    fn is_ws(c: char) -> bool {
        matches!(c, ' ' | '\t' | '\n' | '\r')
    }

    /// True once a single well-formed JSON value has been fully consumed.
    ///
    /// All containers must be closed, no lexeme may be in progress (an
    /// unterminated string or a `12` that could still become `123` is
    /// incomplete), and a top-level value must have landed. The grammar only
    /// accepts an object or array at the top level, so scalars are never
    /// reported complete. A prose check on the first/last character is not
    /// enough: a nested payload such as
    /// `{"tool_calls":[{"name":"x","arguments":{}}}` starts with `{` and ends
    /// with `}` while its array and root object are still open.
    fn is_complete(&self) -> bool {
        self.stack.is_empty() && matches!(self.lex, Lex::None) && self.expect == Expect::AfterValue
    }

    fn feed(&mut self, c: char) -> bool {
        loop {
            match self.lex {
                Lex::Str { .. } => return self.feed_str(c),
                Lex::Lit { .. } => return self.feed_lit(c),
                Lex::Num(_) => match self.feed_num(c) {
                    NumRes::Ok => return true,
                    NumRes::Invalid => return false,
                    NumRes::Complete => {
                        // Number terminated by `c`; `c` is structural. Re-feed.
                        self.lex = Lex::None;
                        self.expect = Expect::AfterValue;
                        continue;
                    }
                },
                Lex::None => return self.feed_struct(c),
            }
        }
    }

    fn start_value(&mut self, c: char) -> bool {
        match c {
            '"' => {
                self.lex = Lex::Str {
                    is_key: false,
                    escape: false,
                    uni: 0,
                };
                true
            }
            '{' => {
                self.stack.push(Container::Object);
                self.expect = Expect::ObjKeyOrClose;
                true
            }
            '[' => {
                self.stack.push(Container::Array);
                self.expect = Expect::ArrayValueOrClose;
                true
            }
            '-' => {
                self.lex = Lex::Num(NumSt::LeadMinus);
                true
            }
            '0' => {
                self.lex = Lex::Num(NumSt::Zero);
                true
            }
            '1'..='9' => {
                self.lex = Lex::Num(NumSt::Int);
                true
            }
            't' => {
                self.lex = Lex::Lit { s: "true", pos: 1 };
                true
            }
            'f' => {
                self.lex = Lex::Lit { s: "false", pos: 1 };
                true
            }
            'n' => {
                self.lex = Lex::Lit { s: "null", pos: 1 };
                true
            }
            _ => false,
        }
    }

    fn feed_struct(&mut self, c: char) -> bool {
        if Self::is_ws(c) {
            return true;
        }
        match self.expect {
            Expect::TopValue => match c {
                '{' => {
                    self.stack.push(Container::Object);
                    self.expect = Expect::ObjKeyOrClose;
                    true
                }
                '[' => {
                    self.stack.push(Container::Array);
                    self.expect = Expect::ArrayValueOrClose;
                    true
                }
                _ => false,
            },
            Expect::Value => self.start_value(c),
            Expect::ArrayValueOrClose => {
                if c == ']' {
                    self.stack.pop();
                    self.expect = Expect::AfterValue;
                    true
                } else {
                    self.start_value(c)
                }
            }
            Expect::ObjKeyOrClose => match c {
                '"' => {
                    self.lex = Lex::Str {
                        is_key: true,
                        escape: false,
                        uni: 0,
                    };
                    true
                }
                '}' => {
                    self.stack.pop();
                    self.expect = Expect::AfterValue;
                    true
                }
                _ => false,
            },
            Expect::ObjKey => {
                if c == '"' {
                    self.lex = Lex::Str {
                        is_key: true,
                        escape: false,
                        uni: 0,
                    };
                    true
                } else {
                    false
                }
            }
            Expect::Colon => {
                if c == ':' {
                    self.expect = Expect::Value;
                    true
                } else {
                    false
                }
            }
            Expect::AfterValue => match self.stack.last().copied() {
                Some(Container::Array) => match c {
                    ',' => {
                        self.expect = Expect::Value;
                        true
                    }
                    ']' => {
                        self.stack.pop();
                        self.expect = Expect::AfterValue;
                        true
                    }
                    _ => false,
                },
                Some(Container::Object) => match c {
                    ',' => {
                        self.expect = Expect::ObjKey;
                        true
                    }
                    '}' => {
                        self.stack.pop();
                        self.expect = Expect::AfterValue;
                        true
                    }
                    _ => false,
                },
                None => false, // top-level document complete: only whitespace
            },
        }
    }

    fn feed_str(&mut self, c: char) -> bool {
        if let Lex::Str {
            is_key,
            escape,
            uni,
        } = self.lex
        {
            if uni > 0 {
                if c.is_ascii_hexdigit() {
                    self.lex = Lex::Str {
                        is_key,
                        escape: false,
                        uni: uni - 1,
                    };
                    true
                } else {
                    false
                }
            } else if escape {
                match c {
                    '"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't' => {
                        self.lex = Lex::Str {
                            is_key,
                            escape: false,
                            uni: 0,
                        };
                        true
                    }
                    'u' => {
                        self.lex = Lex::Str {
                            is_key,
                            escape: false,
                            uni: 4,
                        };
                        true
                    }
                    _ => false,
                }
            } else if c == '\\' {
                self.lex = Lex::Str {
                    is_key,
                    escape: true,
                    uni: 0,
                };
                true
            } else if c == '"' {
                self.lex = Lex::None;
                self.expect = if is_key {
                    Expect::Colon
                } else {
                    Expect::AfterValue
                };
                true
            } else if (c as u32) < 0x20 {
                false // raw control char in string is invalid
            } else {
                true
            }
        } else {
            unreachable!()
        }
    }

    fn feed_lit(&mut self, c: char) -> bool {
        if let Lex::Lit { s, pos } = self.lex {
            let bytes = s.as_bytes();
            if pos < bytes.len() && bytes[pos] as char == c {
                let np = pos + 1;
                if np == bytes.len() {
                    self.lex = Lex::None;
                    self.expect = Expect::AfterValue;
                } else {
                    self.lex = Lex::Lit { s, pos: np };
                }
                true
            } else {
                false
            }
        } else {
            unreachable!()
        }
    }

    fn feed_num(&mut self, c: char) -> NumRes {
        let st = if let Lex::Num(st) = self.lex {
            st
        } else {
            unreachable!()
        };
        let set = |this: &mut Self, s: NumSt| {
            this.lex = Lex::Num(s);
            NumRes::Ok
        };
        match st {
            NumSt::LeadMinus => match c {
                '0' => set(self, NumSt::Zero),
                '1'..='9' => set(self, NumSt::Int),
                _ => NumRes::Invalid,
            },
            NumSt::Zero => match c {
                '.' => set(self, NumSt::DotNeedDigit),
                'e' | 'E' => set(self, NumSt::ExpSign),
                '0'..='9' => NumRes::Invalid, // leading zero
                _ => NumRes::Complete,
            },
            NumSt::Int => match c {
                '0'..='9' => set(self, NumSt::Int),
                '.' => set(self, NumSt::DotNeedDigit),
                'e' | 'E' => set(self, NumSt::ExpSign),
                _ => NumRes::Complete,
            },
            NumSt::DotNeedDigit => match c {
                '0'..='9' => set(self, NumSt::Frac),
                _ => NumRes::Invalid,
            },
            NumSt::Frac => match c {
                '0'..='9' => set(self, NumSt::Frac),
                'e' | 'E' => set(self, NumSt::ExpSign),
                _ => NumRes::Complete,
            },
            NumSt::ExpSign => match c {
                '+' | '-' => set(self, NumSt::ExpNeedDigit),
                '0'..='9' => set(self, NumSt::Exp),
                _ => NumRes::Invalid,
            },
            NumSt::ExpNeedDigit => match c {
                '0'..='9' => set(self, NumSt::Exp),
                _ => NumRes::Invalid,
            },
            NumSt::Exp => match c {
                '0'..='9' => set(self, NumSt::Exp),
                _ => NumRes::Complete,
            },
        }
    }
}

// ===========================================================================
// Regular expression grammar (Thompson NFA over chars)
// ===========================================================================

/// Regular expression grammar constraint.
///
/// Enforced for the supported subset (see module docs): the pattern is compiled
/// to a Thompson NFA over chars, and the active state-set is advanced per
/// accepted token. A token is masked when feeding its full string drives the
/// NFA to the empty (dead) set. Patterns outside the subset fail to compile and
/// fall back to permissive (advisory) behavior.
#[derive(Debug, Clone)]
pub struct RegexGrammar {
    /// The regex pattern
    pub pattern: String,
    /// Compiled NFA (`None` if the pattern is outside the supported subset).
    nfa: Option<RegexNfa>,
    /// Current epsilon-closed active state-set.
    active: Vec<usize>,
}

#[derive(Debug, Clone)]
struct RegexNfa {
    states: Vec<NfaState>,
    start: usize,
    /// The accepting state of the Thompson construction.
    accept: usize,
}

#[derive(Debug, Clone)]
struct NfaState {
    eps: Vec<usize>,
    trans: Option<(CharMatcher, usize)>,
}

impl RegexNfa {
    fn closure(&self, set: &[usize]) -> Vec<usize> {
        let mut seen = vec![false; self.states.len()];
        let mut stack: Vec<usize> = set.to_vec();
        let mut out = Vec::new();
        while let Some(s) = stack.pop() {
            if seen[s] {
                continue;
            }
            seen[s] = true;
            out.push(s);
            for &e in &self.states[s].eps {
                if !seen[e] {
                    stack.push(e);
                }
            }
        }
        out.sort_unstable();
        out
    }

    fn step(&self, set: &[usize], c: char) -> Vec<usize> {
        let mut targets = Vec::new();
        for &s in set {
            if let Some((m, t)) = &self.states[s].trans
                && m.matches(c)
            {
                targets.push(*t);
            }
        }
        self.closure(&targets)
    }
}

impl RegexGrammar {
    /// Create a new regex grammar
    pub fn new(pattern: impl Into<String>) -> Self {
        let pattern = pattern.into();
        let nfa = compile_regex(&pattern);
        let active = match &nfa {
            Some(n) => n.closure(&[n.start]),
            None => Vec::new(),
        };
        Self {
            pattern,
            nfa,
            active,
        }
    }

    /// Check if a character is allowed from the current state.
    ///
    /// Returns whether consuming `c` from the current active state-set leaves a
    /// viable (non-empty) NFA state. For patterns outside the supported subset
    /// (no compiled NFA) this is permissive and returns `true`.
    pub fn allows_char(&self, c: char) -> bool {
        match &self.nfa {
            None => true,
            Some(n) => !n.step(&self.active, c).is_empty(),
        }
    }

    /// Check whether the full token string can be consumed from the current
    /// state without hitting a dead state.
    fn token_viable(&self, token: &str) -> bool {
        let n = match &self.nfa {
            Some(n) => n,
            None => return true, // permissive fallback
        };
        let mut cur = self.active.clone();
        if cur.is_empty() {
            return false;
        }
        for c in token.chars() {
            cur = n.step(&cur, c);
            if cur.is_empty() {
                return false;
            }
        }
        true
    }

    /// Whether, after consuming `text`, any further character is possible
    /// (some active state has an outgoing transition). Permissive without a
    /// compiled NFA.
    fn can_continue_after(&self, text: &str) -> bool {
        let Some(n) = &self.nfa else {
            return true;
        };
        let mut cur = self.active.clone();
        for c in text.chars() {
            cur = n.step(&cur, c);
        }
        cur.iter().any(|&s| n.states[s].trans.is_some())
    }

    /// Whether the input consumed so far matches the whole pattern. A
    /// pattern outside the supported subset (no compiled NFA) is
    /// permissive and always matches.
    pub fn is_accepting(&self) -> bool {
        match &self.nfa {
            None => true,
            Some(n) => self.active.contains(&n.accept),
        }
    }

    /// Advance state after accepting a character
    pub fn advance(&mut self, c: char) {
        if let Some(n) = &self.nfa {
            self.active = n.step(&self.active, c);
        }
    }

    /// Reset to initial state
    pub fn reset(&mut self) {
        self.active = match &self.nfa {
            Some(n) => n.closure(&[n.start]),
            None => Vec::new(),
        };
    }
}

/// Regex AST for the supported subset.
enum Ast {
    Empty,
    Ch(CharMatcher),
    Concat(Vec<Ast>),
    Alt(Vec<Ast>),
    Star(Box<Ast>),
    Plus(Box<Ast>),
    Quest(Box<Ast>),
}

/// Recursive-descent parser over the pattern characters.
struct RegexParser {
    chars: Vec<char>,
    i: usize,
}

impl RegexParser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.i).copied()
    }

    fn next_char(&mut self) -> Option<char> {
        let c = self.chars.get(self.i).copied();
        if c.is_some() {
            self.i += 1;
        }
        c
    }

    fn alt(&mut self) -> Option<Ast> {
        let mut v = vec![self.concat()?];
        while self.peek() == Some('|') {
            self.i += 1;
            v.push(self.concat()?);
        }
        Some(if v.len() == 1 {
            v.pop().unwrap()
        } else {
            Ast::Alt(v)
        })
    }

    fn concat(&mut self) -> Option<Ast> {
        let mut v = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            v.push(self.repeat()?);
        }
        Some(if v.is_empty() {
            Ast::Empty
        } else if v.len() == 1 {
            v.pop().unwrap()
        } else {
            Ast::Concat(v)
        })
    }

    fn repeat(&mut self) -> Option<Ast> {
        let a = self.atom()?;
        match self.peek() {
            Some('*') => {
                self.i += 1;
                Some(Ast::Star(Box::new(a)))
            }
            Some('+') => {
                self.i += 1;
                Some(Ast::Plus(Box::new(a)))
            }
            Some('?') => {
                self.i += 1;
                Some(Ast::Quest(Box::new(a)))
            }
            _ => Some(a),
        }
    }

    fn atom(&mut self) -> Option<Ast> {
        let c = self.peek()?;
        match c {
            '(' => {
                self.i += 1;
                let a = self.alt()?;
                if self.peek() != Some(')') {
                    return None;
                }
                self.i += 1;
                Some(a)
            }
            '[' => self.class(),
            '.' => {
                self.i += 1;
                Some(Ast::Ch(CharMatcher::Any))
            }
            '\\' => {
                self.i += 1;
                let e = self.next_char()?;
                Some(Ast::Ch(escape_matcher(e)))
            }
            // A dangling quantifier or closing/alternation metachar with no atom
            // is a parse error.
            '*' | '+' | '?' | ')' | '|' => None,
            _ => {
                self.i += 1;
                Some(Ast::Ch(CharMatcher::Literal(c)))
            }
        }
    }

    fn class(&mut self) -> Option<Ast> {
        self.i += 1; // consume '['
        let mut negated = false;
        if self.peek() == Some('^') {
            negated = true;
            self.i += 1;
        }
        let mut items = Vec::new();
        loop {
            let c = self.peek()?;
            if c == ']' {
                self.i += 1;
                break;
            }
            if c == '\\' {
                self.i += 1;
                let e = self.next_char()?;
                match e {
                    'd' => items.push(ClassItem::Digit),
                    'w' => items.push(ClassItem::Word),
                    's' => items.push(ClassItem::Space),
                    other => items.push(ClassItem::Char(other)),
                }
                continue;
            }
            self.i += 1;
            // Range `a-z` when a `-` follows and it isn't the closing `]`.
            if self.peek() == Some('-')
                && self.chars.get(self.i + 1).copied() != Some(']')
                && self.i + 1 < self.chars.len()
            {
                self.i += 1; // consume '-'
                let hi = self.next_char()?;
                items.push(ClassItem::Range(c, hi));
                continue;
            }
            items.push(ClassItem::Char(c));
        }
        if items.is_empty() {
            return None;
        }
        Some(Ast::Ch(CharMatcher::Class(CharClass { negated, items })))
    }
}

fn escape_matcher(e: char) -> CharMatcher {
    match e {
        'd' => CharMatcher::Digit,
        'D' => CharMatcher::NotDigit,
        'w' => CharMatcher::Word,
        'W' => CharMatcher::NotWord,
        's' => CharMatcher::Space,
        'S' => CharMatcher::NotSpace,
        other => CharMatcher::Literal(other),
    }
}

fn compile_regex(pattern: &str) -> Option<RegexNfa> {
    let chars: Vec<char> = pattern.chars().collect();
    let mut p = RegexParser { chars, i: 0 };
    let ast = p.alt()?;
    if p.i != p.chars.len() {
        return None; // trailing unparsed input
    }
    let mut states: Vec<NfaState> = Vec::new();
    let (start, accept) = build_nfa(&ast, &mut states);
    Some(RegexNfa {
        states,
        start,
        accept,
    })
}

fn new_state(states: &mut Vec<NfaState>) -> usize {
    states.push(NfaState {
        eps: Vec::new(),
        trans: None,
    });
    states.len() - 1
}

/// Thompson construction: returns `(start, accept)` for the fragment.
fn build_nfa(ast: &Ast, states: &mut Vec<NfaState>) -> (usize, usize) {
    match ast {
        Ast::Empty => {
            let s = new_state(states);
            let a = new_state(states);
            states[s].eps.push(a);
            (s, a)
        }
        Ast::Ch(m) => {
            let s = new_state(states);
            let a = new_state(states);
            states[s].trans = Some((m.clone(), a));
            (s, a)
        }
        Ast::Concat(v) => {
            if v.is_empty() {
                return build_nfa(&Ast::Empty, states);
            }
            let (start, mut acc) = build_nfa(&v[0], states);
            for child in &v[1..] {
                let (cs, ca) = build_nfa(child, states);
                states[acc].eps.push(cs);
                acc = ca;
            }
            (start, acc)
        }
        Ast::Alt(v) => {
            let s = new_state(states);
            let a = new_state(states);
            for child in v {
                let (cs, ca) = build_nfa(child, states);
                states[s].eps.push(cs);
                states[ca].eps.push(a);
            }
            (s, a)
        }
        Ast::Star(f) => {
            let s = new_state(states);
            let a = new_state(states);
            let (fs, fa) = build_nfa(f, states);
            states[s].eps.push(fs);
            states[s].eps.push(a);
            states[fa].eps.push(fs);
            states[fa].eps.push(a);
            (s, a)
        }
        Ast::Plus(f) => {
            let s = new_state(states);
            let a = new_state(states);
            let (fs, fa) = build_nfa(f, states);
            states[s].eps.push(fs);
            states[fa].eps.push(fs);
            states[fa].eps.push(a);
            (s, a)
        }
        Ast::Quest(f) => {
            let s = new_state(states);
            let a = new_state(states);
            let (fs, fa) = build_nfa(f, states);
            states[s].eps.push(fs);
            states[s].eps.push(a);
            states[fa].eps.push(a);
            (s, a)
        }
    }
}

// ===========================================================================
// GBNF grammar (stack-based CFG matcher)
// ===========================================================================

/// GBNF grammar constraint.
///
/// Enforced via a stack-based CFG matcher over a normalized form of the rule
/// AST (see module docs). `parse` builds the rule tree; `allowed_chars` and
/// token filtering derive continuations from the current partial-parse stacks.
/// A grammar that references an undefined rule falls back to permissive
/// behavior.
#[derive(Debug, Clone)]
pub struct GbnfGrammar {
    /// Grammar rules
    pub rules: Vec<GbnfRule>,
    /// Root rule name
    pub root: String,
    /// Current parse state
    state: GbnfState,
    /// Normalized grammar for enforcement (`None` if not fully buildable).
    norm: Option<NormGrammar>,
}

/// A single GBNF rule
#[derive(Debug, Clone)]
pub struct GbnfRule {
    /// Rule name
    pub name: String,
    /// Rule alternatives
    pub alternatives: Vec<GbnfAlternative>,
}

/// An alternative in a GBNF rule
#[derive(Debug, Clone)]
pub struct GbnfAlternative {
    /// Sequence of elements
    pub elements: Vec<GbnfElement>,
}

/// An element in a GBNF alternative
#[derive(Debug, Clone)]
pub enum GbnfElement {
    /// Literal string
    Literal(String),
    /// Reference to another rule
    RuleRef(String),
    /// Character range [a-z]
    CharRange(char, char),
    /// Character class
    CharClass(Vec<char>),
    /// Optional element (?)
    Optional(Box<GbnfElement>),
    /// Zero or more (*)
    ZeroOrMore(Box<GbnfElement>),
    /// One or more (+)
    OneOrMore(Box<GbnfElement>),
}

/// A parse-stack frame: `(rule_index, alt_index, symbol_index)`.
type Frame = (usize, usize, usize);

#[derive(Debug, Clone, Default)]
struct GbnfState {
    /// Set of active partial-parse stacks.
    stacks: Vec<Vec<Frame>>,
}

/// A normalized symbol: either a one-char terminal or a nonterminal reference.
#[derive(Debug, Clone)]
enum NSym {
    Term(CharMatcher),
    Rule(usize),
}

/// Normalized, index-based grammar: `rules[r]` is a list of alternatives, each a
/// sequence of [`NSym`]. Literals are expanded to per-char terminals and
/// `?`/`*`/`+` are desugared to synthetic recursive rules.
#[derive(Debug, Clone)]
struct NormGrammar {
    rules: Vec<Vec<Vec<NSym>>>,
    root: usize,
}

impl NormGrammar {
    fn initial_stacks(&self) -> Vec<Vec<Frame>> {
        (0..self.rules[self.root].len())
            .map(|a| vec![(self.root, a, 0)])
            .collect()
    }

    /// Compute the set of shift options (a terminal matcher plus the stack that
    /// results from consuming one matching char) reachable from `stacks` by
    /// expanding nonterminals/alternatives, and whether any stack can complete.
    fn shifts(&self, stacks: &[Vec<Frame>]) -> Vec<(CharMatcher, Vec<Frame>)> {
        self.expand(stacks).0
    }

    /// Whether some derivation from `stacks` is complete: the input so far
    /// is a full sentence of the grammar.
    fn can_complete(&self, stacks: &[Vec<Frame>]) -> bool {
        self.expand(stacks).1
    }

    /// [`Self::shifts`] plus whether any expanded stack is empty (complete).
    fn expand(&self, stacks: &[Vec<Frame>]) -> (Vec<(CharMatcher, Vec<Frame>)>, bool) {
        let mut completes = false;
        let mut work: Vec<Vec<Frame>> = stacks.to_vec();
        let mut seen: HashSet<Vec<Frame>> = HashSet::new();
        let mut shifts: Vec<(CharMatcher, Vec<Frame>)> = Vec::new();
        let mut guard = 0usize;

        while let Some(stack) = work.pop() {
            if !seen.insert(stack.clone()) {
                continue;
            }
            guard += 1;
            if guard > 200_000 {
                break; // pathological grammar: stop expanding (conservative)
            }
            match stack.last().copied() {
                None => {
                    // Empty stack => this derivation can complete. No shift.
                    completes = true;
                }
                Some((r, a, i)) => {
                    let alt = &self.rules[r][a];
                    if i >= alt.len() {
                        // Alternative finished: pop and advance the parent frame.
                        let mut s = stack.clone();
                        s.pop();
                        if let Some(top) = s.last_mut() {
                            top.2 += 1;
                        }
                        work.push(s);
                    } else {
                        match &alt[i] {
                            NSym::Term(m) => {
                                let mut s = stack.clone();
                                s.last_mut().unwrap().2 += 1;
                                shifts.push((m.clone(), s));
                            }
                            NSym::Rule(rn) => {
                                for an in 0..self.rules[*rn].len() {
                                    let mut s = stack.clone();
                                    s.push((*rn, an, 0));
                                    work.push(s);
                                }
                            }
                        }
                    }
                }
            }
        }
        (shifts, completes)
    }

    /// Advance the stack-set by consuming one character.
    fn step(&self, stacks: &[Vec<Frame>], c: char) -> Vec<Vec<Frame>> {
        let mut next: Vec<Vec<Frame>> = Vec::new();
        for (m, s) in self.shifts(stacks) {
            if m.matches(c) && !next.contains(&s) {
                next.push(s);
            }
        }
        next
    }

    fn token_viable(&self, stacks: &[Vec<Frame>], token: &str) -> bool {
        let mut cur = stacks.to_vec();
        if cur.is_empty() {
            return false;
        }
        for c in token.chars() {
            cur = self.step(&cur, c);
            if cur.is_empty() {
                return false;
            }
        }
        true
    }
}

/// Builds a [`NormGrammar`] from the parsed rule AST.
struct NormBuilder {
    names: HashMap<String, usize>,
    rules: Vec<Vec<Vec<NSym>>>,
    ok: bool,
}

impl NormBuilder {
    fn new_rule(&mut self) -> usize {
        self.rules.push(Vec::new());
        self.rules.len() - 1
    }

    fn convert_alt(&mut self, alt: &GbnfAlternative) -> Vec<NSym> {
        let mut out = Vec::new();
        for e in &alt.elements {
            out.extend(self.convert_elem(e));
        }
        out
    }

    fn convert_elem(&mut self, e: &GbnfElement) -> Vec<NSym> {
        match e {
            GbnfElement::Literal(s) => s
                .chars()
                .map(|c| NSym::Term(CharMatcher::Literal(c)))
                .collect(),
            GbnfElement::RuleRef(name) => match self.names.get(name) {
                Some(&idx) => vec![NSym::Rule(idx)],
                None => {
                    self.ok = false;
                    Vec::new()
                }
            },
            GbnfElement::CharRange(a, b) => vec![NSym::Term(CharMatcher::Class(CharClass {
                negated: false,
                items: vec![ClassItem::Range(*a, *b)],
            }))],
            GbnfElement::CharClass(chars) => vec![NSym::Term(CharMatcher::Class(CharClass {
                negated: false,
                items: chars.iter().map(|&c| ClassItem::Char(c)).collect(),
            }))],
            GbnfElement::Optional(inner) => {
                let syn = self.new_rule();
                let is = self.convert_elem(inner);
                self.rules[syn] = vec![is, Vec::new()];
                vec![NSym::Rule(syn)]
            }
            GbnfElement::ZeroOrMore(inner) => {
                let syn = self.new_rule();
                let is = self.convert_elem(inner);
                let mut a0 = is;
                a0.push(NSym::Rule(syn));
                self.rules[syn] = vec![a0, Vec::new()];
                vec![NSym::Rule(syn)]
            }
            GbnfElement::OneOrMore(inner) => {
                let syn = self.new_rule();
                let is = self.convert_elem(inner);
                let mut a0 = is.clone();
                a0.push(NSym::Rule(syn));
                // syn ::= <inner> syn | <inner>   (one or more)
                self.rules[syn] = vec![a0, is];
                vec![NSym::Rule(syn)]
            }
        }
    }
}

fn build_norm(rules: &[GbnfRule], root: &str) -> Option<NormGrammar> {
    let mut names = HashMap::new();
    for (i, r) in rules.iter().enumerate() {
        names.insert(r.name.clone(), i);
    }
    let root_idx = *names.get(root)?;

    let mut builder = NormBuilder {
        names,
        rules: vec![Vec::new(); rules.len()],
        ok: true,
    };
    for (i, r) in rules.iter().enumerate() {
        let alts: Vec<Vec<NSym>> = r
            .alternatives
            .iter()
            .map(|a| builder.convert_alt(a))
            .collect();
        builder.rules[i] = alts;
    }
    if !builder.ok {
        return None;
    }
    Some(NormGrammar {
        rules: builder.rules,
        root: root_idx,
    })
}

impl GbnfGrammar {
    /// Create a new GBNF grammar
    pub fn new(rules: Vec<GbnfRule>, root: impl Into<String>) -> Self {
        let root = root.into();
        let norm = build_norm(&rules, &root);
        let stacks = norm
            .as_ref()
            .map(|n| n.initial_stacks())
            .unwrap_or_default();
        Self {
            rules,
            root,
            state: GbnfState { stacks },
            norm,
        }
    }

    /// Parse GBNF grammar from string
    pub fn parse(input: &str) -> Result<Self, String> {
        let mut rules = Vec::new();
        let mut root = String::new();

        for line in input.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }

            // Parse rule: name ::= alternatives
            if let Some(pos) = line.find("::=") {
                let name = line[..pos].trim().to_string();
                let body = line[pos + 3..].trim();

                if root.is_empty() {
                    root = name.clone();
                }

                let alternatives = Self::parse_alternatives(body)?;
                rules.push(GbnfRule { name, alternatives });
            }
        }

        if rules.is_empty() {
            return Err("No rules found in grammar".to_string());
        }

        Ok(Self::new(rules, root))
    }

    fn parse_alternatives(body: &str) -> Result<Vec<GbnfAlternative>, String> {
        let mut alternatives = Vec::new();

        for alt in body.split('|') {
            let elements = Self::parse_elements(alt.trim())?;
            alternatives.push(GbnfAlternative { elements });
        }

        Ok(alternatives)
    }

    fn parse_elements(body: &str) -> Result<Vec<GbnfElement>, String> {
        let mut elements = Vec::new();
        let mut chars = body.chars().peekable();

        while let Some(c) = chars.next() {
            match c {
                '"' => {
                    // Literal string
                    let mut literal = String::new();
                    while let Some(&next) = chars.peek() {
                        if next == '"' {
                            chars.next();
                            break;
                        }
                        if next == '\\' {
                            chars.next();
                            if let Some(escaped) = chars.next() {
                                literal.push(escaped);
                            }
                        } else {
                            literal.push(chars.next().unwrap());
                        }
                    }
                    elements.push(GbnfElement::Literal(literal));
                }
                '[' => {
                    // Character class or range
                    let mut class_chars = Vec::new();
                    while let Some(&next) = chars.peek() {
                        if next == ']' {
                            chars.next();
                            break;
                        }
                        class_chars.push(chars.next().unwrap());
                    }

                    // Check for range (e.g., a-z)
                    if class_chars.len() == 3 && class_chars[1] == '-' {
                        elements.push(GbnfElement::CharRange(class_chars[0], class_chars[2]));
                    } else {
                        elements.push(GbnfElement::CharClass(class_chars));
                    }
                }
                ' ' | '\t' => {
                    // Skip whitespace
                }
                _ if c.is_alphabetic() || c == '_' => {
                    // Rule reference
                    let mut name = String::from(c);
                    while let Some(&next) = chars.peek() {
                        if next.is_alphanumeric() || next == '_' || next == '-' {
                            name.push(chars.next().unwrap());
                        } else {
                            break;
                        }
                    }
                    elements.push(GbnfElement::RuleRef(name));
                }
                _ => {}
            }
        }

        Ok(elements)
    }

    /// Get the set of characters that can legally continue from the current
    /// state.
    ///
    /// Derived from the current partial-parse stacks by expanding
    /// nonterminals/alternatives; enumerated over printable ASCII plus common
    /// whitespace. For a grammar that isn't fully buildable (undefined rule
    /// reference) this is permissive and returns all printable ASCII.
    pub fn allowed_chars(&self) -> HashSet<char> {
        let mut out = HashSet::new();
        match &self.norm {
            None => {
                for c in ' '..='~' {
                    out.insert(c);
                }
            }
            Some(n) => {
                let shifts = n.shifts(&self.state.stacks);
                let candidates = ('\t'..='\r').chain(' '..='~');
                for c in candidates {
                    if shifts.iter().any(|(m, _)| m.matches(c)) {
                        out.insert(c);
                    }
                }
            }
        }
        out
    }

    /// Whether the full token string can be derived from the current state.
    fn token_viable(&self, token: &str) -> bool {
        match &self.norm {
            None => true, // permissive fallback
            Some(n) => n.token_viable(&self.state.stacks, token),
        }
    }

    /// Whether, after consuming `text`, any further character is possible.
    /// Permissive for a grammar that isn't fully buildable.
    fn can_continue_after(&self, text: &str) -> bool {
        let Some(n) = &self.norm else {
            return true;
        };
        let mut cur = self.state.stacks.clone();
        for c in text.chars() {
            cur = n.step(&cur, c);
        }
        !n.shifts(&cur).is_empty()
    }

    /// Whether the input consumed so far is a complete sentence of the
    /// grammar. A grammar that isn't fully buildable is permissive and
    /// always counts as complete.
    pub fn is_accepting(&self) -> bool {
        match &self.norm {
            None => true,
            Some(n) => n.can_complete(&self.state.stacks),
        }
    }

    /// Advance the parse-stack set by one character.
    pub fn step_char(&mut self, c: char) {
        if let Some(n) = &self.norm {
            self.state.stacks = n.step(&self.state.stacks, c);
        }
    }

    /// Reset to initial state
    pub fn reset(&mut self) {
        self.state.stacks = self
            .norm
            .as_ref()
            .map(|n| n.initial_stacks())
            .unwrap_or_default();
    }
}

// ===========================================================================
// Grammar-aware token filter
// ===========================================================================

/// Grammar-aware token filter
#[derive(Debug)]
pub struct GrammarSampler {
    /// The grammar constraint
    grammar: Grammar,
    /// Current generated text
    generated: String,
    /// Token vocabulary for filtering, shared so a long-lived caller can build
    /// it once and hand the same allocation to every sampler it creates.
    vocab: Arc<[String]>,
    /// Ids that end generation (EOS / end-of-turn). They decode to nothing,
    /// so the empty-piece rule masks them; they are re-admitted exactly
    /// when the grammar is in an accepting state, so a constrained run can
    /// stop on a complete match instead of being forced to `max_tokens`.
    end_ids: Vec<u32>,
    /// Structural-JSON validator state advanced across `record_token`/`reset`.
    json_state: JsonPrefixState,
    /// Set once a recorded character is rejected by the JSON grammar.
    ///
    /// A rejected character proves `generated` is not valid JSON, so it must
    /// never be reported complete — even if a later closer happens to leave
    /// `json_state` balanced.
    json_tainted: bool,
    /// Raw bytes of the pieces that are not complete UTF-8 on their own
    /// (byte-fallback / byte-level fragments of one character), by token id.
    /// Masking and recording go through bytes for these, so a character
    /// split across tokens is checked as the whole character it forms.
    partial: Arc<HashMap<u32, Box<[u8]>>>,
    /// Bytes recorded but not yet a complete character.
    pending: Vec<u8>,
}

/// A grammar vocabulary: the decoded piece of every id, plus the raw bytes
/// of the pieces that are only part of a UTF-8 character (see
/// [`GrammarSampler::from_vocab`]).
#[derive(Debug, Default)]
pub struct GrammarVocab {
    /// Decoded text per id (`""` for ids that are never admissible).
    pub pieces: Arc<[String]>,
    /// Raw bytes per id whose decode is not complete UTF-8.
    pub partial: Arc<HashMap<u32, Box<[u8]>>>,
}

impl GrammarVocab {
    /// A vocabulary of whole-text pieces only (no partial-UTF-8 entries).
    pub fn from_pieces(pieces: impl Into<Arc<[String]>>) -> Self {
        Self {
            pieces: pieces.into(),
            partial: Arc::new(HashMap::new()),
        }
    }
}

/// Split `bytes` into its complete UTF-8 text and an incomplete tail;
/// `None` when they are not a valid UTF-8 prefix.
fn split_utf8(bytes: &[u8]) -> Option<(&str, &[u8])> {
    match std::str::from_utf8(bytes) {
        Ok(text) => Some((text, &[])),
        Err(e) if e.error_len().is_none() => {
            let (head, tail) = bytes.split_at(e.valid_up_to());
            // `head` is valid by construction.
            Some((std::str::from_utf8(head).ok()?, tail))
        }
        Err(_) => None,
    }
}

impl GrammarSampler {
    /// Create a new grammar sampler.
    ///
    /// `vocab` accepts an owned `Vec<String>` (the common case) or a shared
    /// `Arc<[String]>` from a caller that caches the vocabulary across
    /// requests, which avoids rebuilding it per request.
    pub fn new(grammar: Grammar, vocab: impl Into<Arc<[String]>>) -> Self {
        Self {
            grammar,
            generated: String::new(),
            vocab: vocab.into(),
            end_ids: Vec::new(),
            json_state: JsonPrefixState::new(),
            json_tainted: false,
            partial: Arc::new(HashMap::new()),
            pending: Vec::new(),
        }
    }

    /// A sampler over a [`GrammarVocab`]: pieces that are only part of a
    /// UTF-8 character are masked and recorded through their bytes (see
    /// [`Self::record_token_id`]).
    pub fn from_vocab(grammar: Grammar, vocab: &GrammarVocab) -> Self {
        let mut s = Self::new(grammar, Arc::clone(&vocab.pieces));
        s.partial = Arc::clone(&vocab.partial);
        s
    }

    /// Whether appending `text` keeps the grammar viable and, when
    /// `need_more` (a token leaving an incomplete character pending), the
    /// grammar can still take at least one more character after it
    /// (otherwise the pending bytes could only end as U+FFFD). One walk per
    /// grammar answers both. `scratch` is a caller-held JSON state (reset
    /// from the current state here), so a pass over the vocabulary does not
    /// allocate per token.
    fn viable_in(&self, text: &str, need_more: bool, scratch: &mut JsonPrefixState) -> bool {
        match &self.grammar {
            Grammar::None => true,
            Grammar::Json(_) => {
                scratch.clone_from(&self.json_state);
                text.chars().all(|c| scratch.feed(c)) && !(need_more && scratch.is_complete())
            }
            Grammar::Regex(r) => r.token_viable(text) && (!need_more || r.can_continue_after(text)),
            Grammar::Gbnf(g) => g.token_viable(text) && (!need_more || g.can_continue_after(text)),
            Grammar::Choice(choices) => {
                let would_be = format!("{}{}", self.generated, text);
                // The output must stay a prefix of some choice: a token
                // overshooting one ("yesterday" past "yes") matches nothing
                // and could never complete.
                choices
                    .iter()
                    .any(|c| c.starts_with(&would_be) && (!need_more || c.len() > would_be.len()))
            }
        }
    }

    /// Record generated token `id` through its bytes: a character split
    /// across tokens is recorded once, whole, when its last byte arrives
    /// (the same text the byte-safe streaming decode yields).
    pub fn record_token_id(&mut self, id: u32) {
        let i = id as usize;
        if i >= self.vocab.len() {
            return;
        }
        let mut pending = std::mem::take(&mut self.pending);
        match self.partial.get(&id) {
            Some(bytes) => pending.extend_from_slice(bytes),
            None => pending.extend_from_slice(self.vocab[i].as_bytes()),
        }
        match split_utf8(&pending) {
            Some((text, tail)) => {
                // The validated text, copied once before the buffer is
                // drained down to the incomplete tail.
                let text = text.to_string();
                let tail_len = tail.len();
                if !text.is_empty() {
                    self.record_token(&text);
                }
                pending.drain(..pending.len() - tail_len);
                self.pending = pending;
            }
            None => {
                let text = String::from_utf8_lossy(&pending).into_owned();
                self.record_token(&text);
            }
        }
    }

    /// Set the ids that end generation (see the `end_ids` field): they are
    /// admissible exactly when [`Self::is_accepting`] holds.
    pub fn with_end_ids(mut self, ids: impl IntoIterator<Item = u32>) -> Self {
        self.end_ids = ids.into_iter().collect();
        self
    }

    /// Whether the output so far is a complete match, so generation may
    /// stop here: a regex/GBNF accept state, a complete JSON document, an
    /// exact choice. (Unconstrained output is always acceptable.)
    pub fn is_accepting(&self) -> bool {
        match &self.grammar {
            Grammar::None => true,
            Grammar::Regex(r) => r.is_accepting(),
            Grammar::Gbnf(g) => g.is_accepting(),
            Grammar::Json(_) => self.is_complete(),
            // Any exact choice may end (the end ids open there), even one
            // that a longer choice extends ("yes" under "yesterday").
            Grammar::Choice(choices) => choices.iter().any(|c| c == &self.generated),
        }
    }

    /// A sampler restricting generation to structurally valid JSON.
    ///
    /// The one constructor for the OpenAI tools path: the direct server handler
    /// and the cluster gateway's JSON-constrained generation both build the
    /// same `Grammar::Json(allow_any)` sampler here, so a routed tools request
    /// samples under exactly the grammar the direct path uses.
    pub fn json(vocab: &GrammarVocab) -> Self {
        Self::from_vocab(Grammar::Json(JsonGrammar::any()), vocab)
    }

    /// Whether a token whose own bytes are `own`, appended to the pending
    /// bytes, keeps the output a viable prefix: the complete characters
    /// must be viable text, and an incomplete tail is admissible only where
    /// the grammar can still take a character after that text. `scratch`
    /// and `st` are reused across a whole mask pass.
    fn bytes_viable(&self, scratch: &mut Vec<u8>, own: &[u8], st: &mut JsonPrefixState) -> bool {
        scratch.clear();
        scratch.extend_from_slice(&self.pending);
        scratch.extend_from_slice(own);
        match split_utf8(scratch) {
            Some((text, tail)) => self.viable_in(text, !tail.is_empty(), st),
            None => false,
        }
    }

    /// Fill `mask` with the allowed-token flags (true = allowed, false =
    /// blocked), reusing the buffer's allocation. `mask` is resized to the
    /// vocabulary, so a caller can keep one `Vec<bool>` across decode steps.
    pub fn get_token_mask_into(&self, mask: &mut Vec<bool>) {
        mask.clear();
        mask.resize(self.vocab.len(), true);

        // A character half written (pending bytes): every token is checked
        // by the text it completes (pending plus its own bytes), its
        // incomplete tail being a valid UTF-8 start. Only mid-character, so
        // the common step takes the per-grammar pass below.
        if !matches!(self.grammar, Grammar::None) && !self.pending.is_empty() {
            let mut scratch: Vec<u8> = Vec::with_capacity(self.pending.len() + 16);
            let mut st = self.json_state.clone();
            for (i, allowed) in mask.iter_mut().enumerate() {
                let own: &[u8] = match self.partial.get(&(i as u32)) {
                    Some(bytes) => bytes,
                    None => self.vocab[i].as_bytes(),
                };
                *allowed = !own.is_empty() && self.bytes_viable(&mut scratch, own, &mut st);
            }
            // Never end while a character is half written (it would come
            // out as U+FFFD, which the grammar never checked), whatever an
            // end id's own text is.
            for &id in &self.end_ids {
                if let Some(allowed) = mask.get_mut(id as usize) {
                    *allowed = false;
                }
            }
            return;
        }
        match &self.grammar {
            Grammar::None => {
                // No filtering
            }
            Grammar::Json(_) => {
                self.filter_json_tokens(mask);
            }
            Grammar::Regex(regex) => {
                self.filter_regex_tokens(mask, regex);
            }
            Grammar::Gbnf(gbnf) => {
                self.filter_gbnf_tokens(mask, gbnf);
            }
            Grammar::Choice(choices) => {
                self.filter_choice_tokens(mask, choices);
            }
        }
        // An empty piece (a padded id past the tokenizer, or one with no
        // text) would pass every check without advancing the grammar, so a
        // constrained run could emit it forever; it is never admissible.
        if !matches!(self.grammar, Grammar::None) {
            for (allowed, piece) in mask.iter_mut().zip(self.vocab.iter()) {
                if piece.is_empty() {
                    *allowed = false;
                }
            }
            // A token leaving an incomplete character (its own bytes start
            // one) is decided by those bytes, not its lossy text: only these
            // ids are re-checked, never the whole vocabulary.
            if !self.partial.is_empty() {
                let mut scratch: Vec<u8> = Vec::with_capacity(16);
                let mut st = self.json_state.clone();
                for (&id, bytes) in self.partial.iter() {
                    if let Some(allowed) = mask.get_mut(id as usize) {
                        *allowed =
                            !bytes.is_empty() && self.bytes_viable(&mut scratch, bytes, &mut st);
                    }
                }
            }
            // The end ids are admissible exactly at a complete match, and
            // blocked anywhere else -- even an end id whose piece is text
            // the grammar would take (an HF special token that decodes as
            // `<|endoftext|>` inside a JSON string), which would otherwise
            // end the turn mid-document.
            let accepting = self.is_accepting();
            for &id in &self.end_ids {
                if let Some(allowed) = mask.get_mut(id as usize) {
                    *allowed = accepting;
                }
            }
        }
    }

    /// Get mask of allowed tokens (true = allowed, false = blocked)
    pub fn get_token_mask(&self) -> Vec<bool> {
        let mut mask = Vec::new();
        self.get_token_mask_into(&mut mask);
        mask
    }

    fn filter_json_tokens(&self, mask: &mut [bool]) {
        // One scratch state, reset per token (no per-token allocation).
        let mut st = self.json_state.clone();
        for (i, token) in self.vocab.iter().enumerate() {
            st.clone_from(&self.json_state);
            mask[i] = token.chars().all(|c| st.feed(c));
        }
    }

    fn filter_regex_tokens(&self, mask: &mut [bool], regex: &RegexGrammar) {
        for (i, token) in self.vocab.iter().enumerate() {
            mask[i] = regex.token_viable(token);
        }
    }

    fn filter_gbnf_tokens(&self, mask: &mut [bool], gbnf: &GbnfGrammar) {
        for (i, token) in self.vocab.iter().enumerate() {
            mask[i] = gbnf.token_viable(token);
        }
    }

    fn filter_choice_tokens(&self, mask: &mut [bool], choices: &[String]) {
        for (i, token) in self.vocab.iter().enumerate() {
            let would_be = format!("{}{}", self.generated, token);

            // Only a prefix of some choice (a token overshooting a choice
            // matches nothing and could never complete).
            let could_match = choices.iter().any(|choice| choice.starts_with(&would_be));

            mask[i] = could_match;
        }
    }

    /// Apply mask to logits (set blocked tokens to -inf)
    /// Returns whether any token is still allowed (see
    /// [`Self::apply_mask_into`]).
    pub fn apply_mask(&self, logits: &mut [f32]) -> bool {
        let mut mask = Vec::new();
        self.apply_mask_into(logits, &mut mask)
    }

    /// Apply the mask to `logits`, reusing `mask` as scratch so the hot decode
    /// loop does not allocate a fresh mask per token. Blocked tokens are set
    /// to -inf.
    ///
    /// Returns whether any token in `logits` is still allowed. A grammar
    /// state that blocks every token must stop generation: sampling a
    /// fully masked row would pick a token the grammar forbids.
    pub fn apply_mask_into(&self, logits: &mut [f32], mask: &mut Vec<bool>) -> bool {
        self.get_token_mask_into(mask);

        // An id past the grammar's vocabulary (a padded LM head) is never
        // admissible under a grammar; without one nothing is constrained.
        let beyond_allowed = matches!(self.grammar, Grammar::None);
        let mut any_allowed = false;
        let mut any_usable = false;
        for (i, logit) in logits.iter_mut().enumerate() {
            if mask.get(i).copied().unwrap_or(beyond_allowed) {
                any_allowed = true;
                if !logit.is_nan() && *logit != f32::NEG_INFINITY {
                    any_usable = true;
                }
            } else {
                *logit = f32::NEG_INFINITY;
            }
        }
        // Every allowed logit is NaN/-inf (a numerically broken step): make
        // the allowed ids uniform, so the sampler's degenerate-row fallback
        // can never pick a token the grammar forbids.
        if any_allowed && !any_usable {
            for (i, logit) in logits.iter_mut().enumerate() {
                if mask.get(i).copied().unwrap_or(beyond_allowed) {
                    *logit = 0.0;
                }
            }
        }
        any_allowed
    }

    /// Record a generated token
    pub fn record_token(&mut self, token: &str) {
        self.generated.push_str(token);

        // Advance the structural-JSON validator only when JSON-constrained.
        // Any rejected character taints the document: it can never be a valid
        // complete JSON value, so `is_complete` must not report success.
        if matches!(self.grammar, Grammar::Json(_)) {
            for c in token.chars() {
                if !self.json_state.feed(c) {
                    if !self.json_tainted {
                        tracing::debug!(
                            rejected = ?c,
                            "json grammar rejected input; document can no longer complete"
                        );
                    }
                    self.json_tainted = true;
                    break;
                }
            }
        }

        // Advance regex / GBNF match state.
        match &mut self.grammar {
            Grammar::Regex(r) => {
                for c in token.chars() {
                    r.advance(c);
                }
            }
            Grammar::Gbnf(g) => {
                for c in token.chars() {
                    g.step_char(c);
                }
            }
            _ => {}
        }
    }

    /// Reset the sampler state
    pub fn reset(&mut self) {
        self.generated.clear();
        self.pending.clear();
        self.json_state = JsonPrefixState::new();
        self.json_tainted = false;
        match &mut self.grammar {
            Grammar::Regex(r) => r.reset(),
            Grammar::Gbnf(g) => g.reset(),
            _ => {}
        }
    }

    /// Whether a state that admits no further token ends the output as
    /// complete: a regex or GBNF grammar whose consumed input is a full
    /// match (its accept state is reached) is done, not failed. A dead end
    /// short of a match is never complete, nor is an empty mask before any
    /// output; JSON and choice grammars report completion through
    /// [`Self::is_complete`].
    pub fn exhausted_is_complete(&self) -> bool {
        // Not with a character half written (see the end-id rule).
        if self.generated.is_empty() || !self.pending.is_empty() {
            return false;
        }
        matches!(
            self.grammar,
            Grammar::Regex(_) | Grammar::Gbnf(_) | Grammar::Choice(_)
        ) && self.is_accepting()
    }

    /// Check if generation is complete according to grammar.
    ///
    /// For `Grammar::Json` completeness is structural: every container closed,
    /// no string/number lexeme mid-flight, and a top-level object or array
    /// consumed — and the document must not have been tainted by rejected
    /// input. Always `false` for `Grammar::None`, `Grammar::Regex`, and
    /// `Grammar::Gbnf`; for `Grammar::Choice`, exact equality with a choice
    /// that no longer choice extends.
    pub fn is_complete(&self) -> bool {
        match &self.grammar {
            Grammar::None => false,
            Grammar::Json(_) => !self.json_tainted && self.json_state.is_complete(),
            // Complete -- the decoders stop on their own -- once no longer
            // choice can still follow: at "yes" under ["yes", "yesterday"]
            // the model may end (an end id) or go on. With no end ids to end
            // on, the shorter choice completes outright (else it could never
            // be produced).
            Grammar::Choice(choices) => {
                self.is_accepting()
                    && (self.end_ids.is_empty()
                        || !choices.iter().any(|c| {
                            c.len() > self.generated.len() && c.starts_with(&self.generated)
                        }))
            }
            _ => false,
        }
    }
}

/// A nested tool-call payload split at the truncation point the JSON grammar
/// used to stop at. Shared by the grammar and server-handler tests.
#[cfg(test)]
pub(crate) const NESTED_TOOL_CALL_TOKENS: [&str; 2] = [
    r#"{"tool_calls":[{"name":"bash","arguments":{"command":"ls /tmp"}}"#,
    "]}",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_json_grammar() {
        let grammar = JsonGrammar::any();
        assert!(grammar.allow_any);
    }

    fn json_sampler() -> GrammarSampler {
        GrammarSampler::new(Grammar::Json(JsonGrammar::any()), Vec::new())
    }

    /// Record each piece in order and report whether the grammar considers the
    /// accumulated text a finished document.
    fn complete_after_tokens(tokens: &[&str]) -> bool {
        let mut gs = json_sampler();
        for token in tokens {
            gs.record_token(token);
        }
        gs.is_complete()
    }

    #[test]
    fn test_json_complete_only_when_balanced() {
        // Inner object and arguments object have closed, so the text starts
        // with `{` and ends with `}` — but the array and root object are still
        // open. This is the shape of every OpenAI tool call.
        let mut gs = json_sampler();
        gs.record_token(NESTED_TOOL_CALL_TOKENS[0]);
        assert!(
            !gs.is_complete(),
            "truncated nested JSON must not be complete"
        );

        gs.record_token("]");
        assert!(!gs.is_complete(), "array closed but root object still open");

        gs.record_token("}");
        assert!(gs.is_complete(), "balanced document is complete");
    }

    #[test]
    fn test_json_object_complete() {
        let mut gs = json_sampler();
        gs.record_token(r#"{"a": 1}"#);
        assert!(gs.is_complete());
    }

    #[test]
    fn test_json_brace_inside_string_is_not_complete() {
        let mut gs = json_sampler();
        gs.record_token(r#"{"key": "}"#);
        assert!(
            !gs.is_complete(),
            "brace inside a string is not a closing brace"
        );
        // The same brace, with the string closed, is a balanced document.
        gs.record_token(r#""}"#);
        assert!(gs.is_complete());
    }

    #[test]
    fn test_json_truncated_shapes_are_not_complete() {
        for (label, text) in [
            ("empty", ""),
            ("whitespace", "  \n"),
            ("open object", "{"),
            ("open array", "["),
            ("missing closer", r#"[{"a":1}"#),
            ("key with no value", r#"{"a":"#),
            ("int mid-number", r#"{"a": 1"#),
            ("negative mid-number", r#"{"a": -"#),
            ("fraction mid-number", r#"{"a": 1."#),
            ("exponent mid-number", r#"{"a": 1e"#),
            ("unterminated string", r#"{"a":"x"#),
        ] {
            assert!(
                !complete_after_tokens(&[text]),
                "{label} must not be complete: {text:?}"
            );
        }
    }

    #[test]
    fn test_json_rejected_input_never_completes() {
        // Each of these is invalid JSON; the mismatched closer is the dangerous
        // one because it leaves the opening brace closed again.
        for (label, text) in [
            ("mismatched closer", r#"{]}"#),
            ("closer inside object", r#"{"a":1]}"#),
            ("leading zero", r#"{"a": 01}"#),
            ("double comma", r#"{"a":1,,"b":2}"#),
            ("trailing comma", r#"{"a":1,}"#),
            ("bare word", r#"{"a":tru}"#),
            ("two decimal points", r#"{"a":1.2.3}"#),
            ("dangling exponent", r#"{"a":1e}"#),
            ("exponent sign without digit", r#"{"a":1e+}"#),
            ("lone minus", r#"{"a":-}"#),
            ("trailing decimal point", r#"{"a":1.}"#),
            ("literal newline in string", "{\"a\":\"x\ny\"}"),
            ("trailing junk after object", "{}{}"),
        ] {
            assert!(
                !complete_after_tokens(&[text]),
                "{label} must not be complete: {text:?}"
            );
        }
    }

    #[test]
    fn test_json_taint_persists_across_tokens() {
        // The rejected `]` and the closing `}` arrive as separate tokens; the
        // document must stay incomplete after both, not just within one token.
        let mut gs = json_sampler();
        gs.record_token("{");
        assert!(!gs.is_complete());
        gs.record_token("]"); // mismatched closer, rejected
        gs.record_token("}"); // would balance the object if the taint were lost
        assert!(
            !gs.is_complete(),
            "a rejection in an earlier token must still poison the document"
        );
    }

    #[test]
    fn test_json_reset_clears_taint() {
        let mut gs = json_sampler();
        gs.record_token(r#"{]}"#);
        assert!(!gs.is_complete());
        gs.reset();
        gs.record_token(r#"{"a":1}"#);
        assert!(gs.is_complete(), "reset must clear the rejection flag");
    }

    #[test]
    fn test_json_escaped_brace_in_string_is_complete() {
        // An escaped quote then a brace is string content, and the object is
        // balanced; this must complete even though it ends with `}`.
        assert!(complete_after_tokens(&[r#"{"a":"\"}"}"#]));
        assert!(complete_after_tokens(&[r#"{"a":"\\"}"#]));
    }

    #[test]
    fn test_json_closed_forms_are_complete() {
        for (label, text) in [
            ("empty object", "{}"),
            ("empty array", "[]"),
            ("array of object", r#"[{"a":1}]"#),
            ("bool", r#"{"a":true}"#),
            ("null", r#"{"a":null}"#),
            ("string with brace", r#"{"a":"}"}"#),
            ("trailing whitespace", "{\"a\":1}\n"),
        ] {
            assert!(
                complete_after_tokens(&[text]),
                "{label} must be complete: {text:?}"
            );
        }
    }

    #[test]
    fn test_choice_grammar_completes_only_on_exact_match() {
        let mut gs = GrammarSampler::new(
            Grammar::Choice(vec!["yes".to_string(), "no".to_string()]),
            Vec::new(),
        );
        gs.record_token("ye");
        assert!(!gs.is_complete());
        gs.record_token("s");
        assert!(gs.is_complete());
        // A longer generation is no longer an exact choice.
        gs.record_token("!");
        assert!(!gs.is_complete());
    }

    #[test]
    fn test_non_json_grammars_never_report_complete() {
        let mut regex = GrammarSampler::new(Grammar::Regex(RegexGrammar::new(r"\d+")), Vec::new());
        regex.record_token("42");
        assert!(!regex.is_complete());

        let gbnf = GbnfGrammar::parse(r#"root ::= "ok""#).unwrap();
        let mut gbnf = GrammarSampler::new(Grammar::Gbnf(gbnf), Vec::new());
        gbnf.record_token("ok");
        assert!(!gbnf.is_complete());

        let mut none = GrammarSampler::new(Grammar::None, Vec::new());
        none.record_token("anything");
        assert!(!none.is_complete());
    }

    #[test]
    fn test_regex_grammar() {
        let regex = RegexGrammar::new(r"\d+");
        assert!(regex.allows_char('5'));
    }

    #[test]
    fn test_gbnf_parse() {
        let grammar_str = r#"
            root ::= "hello" | "world"
        "#;

        let grammar = GbnfGrammar::parse(grammar_str).unwrap();
        assert_eq!(grammar.root, "root");
        assert_eq!(grammar.rules.len(), 1);
    }

    #[test]
    fn test_grammar_sampler_json() {
        let grammar = Grammar::Json(JsonGrammar::any());
        let vocab = vec!["{".to_string(), "}".to_string(), "hello".to_string()];
        let sampler = GrammarSampler::new(grammar, vocab);

        let mask = sampler.get_token_mask();
        assert!(mask[0]); // { should be allowed at start
    }

    /// The shared tools-path constructor builds the structural-JSON sampler the
    /// direct handler and the cluster gateway both use: a leading `{` is
    /// allowed, a letter is not.
    #[test]
    fn json_sampler_constructor_masks_like_the_json_grammar() {
        let sampler = GrammarSampler::json(&GrammarVocab::from_pieces(vec![
            "{".to_string(),
            "x".to_string(),
        ]));
        let mask = sampler.get_token_mask();
        assert!(mask[0], "`{{` must be allowed at the start");
        assert!(!mask[1], "a letter cannot start a JSON document");
    }

    /// A state that blocks every token reports it (`false`), so callers stop
    /// instead of sampling a forbidden token from a fully masked row.
    #[test]
    fn apply_mask_reports_when_no_token_is_allowed() {
        let sampler = GrammarSampler::json(&GrammarVocab::from_pieces(vec![
            "x".to_string(),
            "y".to_string(),
        ]));
        let mut logits = vec![1.0, 2.0];
        assert!(!sampler.apply_mask(&mut logits));
        assert!(logits.iter().all(|&l| l == f32::NEG_INFINITY));
        let sampler = GrammarSampler::json(&GrammarVocab::from_pieces(vec![
            "{".to_string(),
            "x".to_string(),
        ]));
        let mut logits = vec![1.0, 2.0];
        assert!(sampler.apply_mask(&mut logits));
        assert_eq!(logits[1], f32::NEG_INFINITY);
    }

    /// A regex/GBNF grammar that cannot be extended after some output has
    /// matched as far as it goes (complete); with no output, or for JSON,
    /// an empty mask is a dead end.
    #[test]
    fn exhausted_grammar_is_complete_only_after_output() {
        let vocab = vec!["5".to_string(), "a".to_string()];
        let mut re = GrammarSampler::new(Grammar::Regex(RegexGrammar::new("5")), vocab.clone());
        assert!(!re.exhausted_is_complete(), "nothing generated yet");
        re.record_token("5");
        assert!(re.exhausted_is_complete());
        // A dead end short of a match is not complete: `ab|ac` after "a".
        let mut partial =
            GrammarSampler::new(Grammar::Regex(RegexGrammar::new("ab|ac")), vocab.clone());
        partial.record_token("a");
        assert!(
            !partial.exhausted_is_complete(),
            "\"a\" does not match ab|ac"
        );
        // GBNF: a full sentence completes, a prefix does not.
        let g = GbnfGrammar::parse(r#"root ::= "yes" | "no""#).expect("gbnf");
        let mut full = GrammarSampler::new(Grammar::Gbnf(g.clone()), vocab.clone());
        full.record_token("yes");
        assert!(full.exhausted_is_complete());
        let mut prefix = GrammarSampler::new(Grammar::Gbnf(g), vocab.clone());
        prefix.record_token("ye");
        assert!(!prefix.exhausted_is_complete());
        let mut json = GrammarSampler::json(&GrammarVocab::from_pieces(vocab));
        json.record_token("5");
        assert!(
            !json.exhausted_is_complete(),
            "JSON reports completion itself"
        );
    }

    /// End ids (which decode to nothing) are admissible exactly in an
    /// accepting state, so `[0-9]+` can stop after "42" instead of being
    /// forced to `max_tokens`.
    #[test]
    fn end_ids_are_admissible_only_when_accepting() {
        let vocab = vec!["4".to_string(), "2".to_string(), String::new()];
        let mut re = GrammarSampler::new(Grammar::Regex(RegexGrammar::new("[0-9]+")), vocab)
            .with_end_ids([2]);
        assert!(!re.get_token_mask()[2], "nothing matched yet: no EOS");
        re.record_token("4");
        let mask = re.get_token_mask();
        assert!(mask[2], "a complete match may end");
        assert!(mask[0] && mask[1], "and may still continue");
    }

    /// An end id whose piece is text the grammar would take (an HF special
    /// token decoding as `<|endoftext|>`) is still blocked mid-document.
    #[test]
    fn a_text_end_id_is_blocked_until_the_json_is_complete() {
        let vocab = GrammarVocab::from_pieces(vec![
            "{\"a\":\"".to_string(),
            "<|endoftext|>".to_string(),
            "\"}".to_string(),
        ]);
        let mut js = GrammarSampler::json(&vocab).with_end_ids([1]);
        js.record_token("{\"a\":\"");
        let mask = js.get_token_mask();
        assert!(!mask[1], "inside the string the end id is blocked");
        assert!(mask[2]);
    }

    /// A token overshooting a choice ("yesterday" past "yes") is never
    /// admissible: the output must stay a prefix of some choice, so it can
    /// complete and the end ids open there.
    #[test]
    fn choice_refuses_a_token_that_overshoots_a_choice() {
        let vocab = vec![
            "yesterday".to_string(),
            "yes".to_string(),
            "</s>".to_string(),
        ];
        let mut ch = GrammarSampler::new(
            Grammar::Choice(vec!["yes".to_string(), "no".to_string()]),
            vocab,
        )
        .with_end_ids([2]);
        let mask = ch.get_token_mask();
        assert!(!mask[0], "an overshooting token matches no choice");
        assert!(mask[1]);
        ch.record_token("yes");
        assert!(ch.is_complete());
    }

    /// A choice that is a prefix of another ("yes" under "yesterday") is
    /// accepting -- the end ids open there -- but not complete, so the longer
    /// choice stays reachable; the longer one completes.
    #[test]
    fn a_choice_prefix_of_another_is_accepting_not_complete() {
        let vocab = vec!["yes".to_string(), "terday".to_string(), "</s>".to_string()];
        let mut ch = GrammarSampler::new(
            Grammar::Choice(vec!["yes".to_string(), "yesterday".to_string()]),
            vocab,
        )
        .with_end_ids([2]);
        ch.record_token("yes");
        assert!(ch.is_accepting() && !ch.is_complete());
        let mask = ch.get_token_mask();
        assert!(mask[1] && mask[2], "may continue or end");
        ch.record_token("terday");
        assert!(ch.is_complete());

        // With no end ids nothing could end at "yes": it completes there.
        let mut no_end = GrammarSampler::new(
            Grammar::Choice(vec!["yes".to_string(), "yesterday".to_string()]),
            vec!["yes".to_string(), "terday".to_string()],
        );
        no_end.record_token("yes");
        assert!(no_end.is_complete());
    }

    /// Logits past the grammar vocabulary (a padded head) are masked, and a
    /// step whose allowed logits are all NaN stays inside the grammar.
    #[test]
    fn mask_covers_padded_ids_and_nan_rows() {
        let sampler = GrammarSampler::new(
            Grammar::Choice(vec!["yes".to_string()]),
            vec!["y".to_string(), "x".to_string()],
        );
        let mut logits = vec![1.0, 2.0, 9.0, 9.0];
        assert!(sampler.apply_mask(&mut logits));
        assert_eq!(&logits[1..], &[f32::NEG_INFINITY; 3]);
        let mut nan = vec![f32::NAN, f32::NAN, f32::NAN];
        assert!(sampler.apply_mask(&mut nan));
        assert_eq!(nan[0], 0.0, "the allowed id is usable");
        assert_eq!(&nan[1..], &[f32::NEG_INFINITY; 2]);
        // A dead end over the vocabulary is not hidden by padding.
        let dead = GrammarSampler::json(&GrammarVocab::from_pieces(vec!["x".to_string()]));
        let mut logits = vec![1.0, 1.0, 1.0];
        assert!(!dead.apply_mask(&mut logits));
    }

    /// A character split across byte tokens is masked and recorded as the
    /// whole character: a choice of "é" (0xC3 0xA9) is reachable through its
    /// two byte pieces, and the recorder sees "é" once it completes.
    #[test]
    fn byte_split_characters_are_checked_whole() {
        let vocab = GrammarVocab {
            pieces: vec![
                "\u{FFFD}".to_string(),
                "\u{FFFD}".to_string(),
                "x".to_string(),
            ]
            .into(),
            partial: Arc::new(
                [
                    (0u32, vec![0xC3u8].into_boxed_slice()),
                    (1, vec![0xA9u8].into_boxed_slice()),
                ]
                .into_iter()
                .collect(),
            ),
        };
        let mut gs = GrammarSampler::from_vocab(Grammar::Choice(vec!["é".to_string()]), &vocab);
        let mask = gs.get_token_mask();
        assert!(mask[0], "the first byte of é may start it");
        assert!(!mask[2], "x is not a prefix of é");
        gs.record_token_id(0);
        let mask = gs.get_token_mask();
        assert!(mask[1], "0xA9 completes é");
        assert!(!mask[2], "x after a lone lead byte is not valid UTF-8");
        gs.record_token_id(1);
        assert!(gs.is_complete(), "the recorder saw the whole character");
    }

    /// A lone lead byte is refused where the grammar can take no further
    /// character (it could only end as U+FFFD).
    #[test]
    fn lead_byte_needs_room_to_continue() {
        let vocab = GrammarVocab {
            pieces: vec!["yes".to_string(), "\u{FFFD}".to_string()].into(),
            partial: Arc::new(
                [(1u32, vec![0xC3u8].into_boxed_slice())]
                    .into_iter()
                    .collect(),
            ),
        };
        let mut gs = GrammarSampler::from_vocab(Grammar::Choice(vec!["yes".to_string()]), &vocab);
        gs.record_token_id(0);
        assert!(
            !gs.get_token_mask()[1],
            "nothing may follow a complete choice"
        );
    }

    /// An empty piece (a padded id) is never admissible under a grammar.
    #[test]
    fn empty_pieces_are_masked() {
        let sampler = GrammarSampler::new(
            Grammar::Choice(vec!["yes".to_string()]),
            vec!["y".to_string(), String::new()],
        );
        let mask = sampler.get_token_mask();
        assert!(mask[0]);
        assert!(!mask[1]);
    }

    #[test]
    fn test_grammar_sampler_choice() {
        let grammar = Grammar::Choice(vec!["yes".to_string(), "no".to_string()]);
        let vocab = vec!["y".to_string(), "n".to_string(), "x".to_string()];
        let sampler = GrammarSampler::new(grammar, vocab);

        let mask = sampler.get_token_mask();
        assert!(mask[0]); // "y" could lead to "yes"
        assert!(mask[1]); // "n" could lead to "no"
        assert!(!mask[2]); // "x" can't lead to either
    }

    /// F1 — Regex enforcement. For `\d+`, digit tokens (single and multi-char)
    /// are allowed and any token containing a non-digit is masked. After
    /// consuming a digit the state still accepts digits and still masks alpha.
    #[test]
    fn test_regex_enforcement_digits() {
        let vocab = vec![
            "5".to_string(),
            "7".to_string(),
            "a".to_string(),
            "55".to_string(),
            "5a".to_string(),
        ];
        let grammar = Grammar::Regex(RegexGrammar::new(r"\d+"));
        let mut sampler = GrammarSampler::new(grammar, vocab);

        let mask = sampler.get_token_mask();
        assert!(mask[0]); // "5"
        assert!(mask[1]); // "7"
        assert!(!mask[2]); // "a" — disallowed token masked out
        assert!(mask[3]); // "55" — whole multi-char token consumable
        assert!(!mask[4]); // "5a" — 'a' drives NFA dead, masked

        // Advance by a digit; state must still accept digits and mask alpha.
        sampler.record_token("5");
        let mask = sampler.get_token_mask();
        assert!(mask[0]); // digit still allowed
        assert!(mask[3]); // "55" still allowed
        assert!(!mask[2]); // alpha still masked
    }

    /// F1 — alternation is honored: `cat|dog` masks a token that can't begin
    /// either branch.
    #[test]
    fn test_regex_enforcement_alternation() {
        let vocab = vec!["c".to_string(), "d".to_string(), "x".to_string()];
        let grammar = Grammar::Regex(RegexGrammar::new("cat|dog"));
        let sampler = GrammarSampler::new(grammar, vocab);
        let mask = sampler.get_token_mask();
        assert!(mask[0]); // 'c' -> "cat"
        assert!(mask[1]); // 'd' -> "dog"
        assert!(!mask[2]); // 'x' -> neither, masked
    }

    /// F2 — GBNF enforcement. `root ::= "a" "b" "c"` allows only "a" first,
    /// then "b", then "c", masking everything else at each step.
    #[test]
    fn test_gbnf_enforcement_sequence() {
        let grammar = GbnfGrammar::parse(r#"root ::= "a" "b" "c""#).unwrap();
        let vocab = vec![
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
            "x".to_string(),
        ];
        let mut sampler = GrammarSampler::new(Grammar::Gbnf(grammar), vocab);

        let mask = sampler.get_token_mask();
        assert!(mask[0]); // only "a" allowed first
        assert!(!mask[1]);
        assert!(!mask[2]);
        assert!(!mask[3]);

        sampler.record_token("a");
        let mask = sampler.get_token_mask();
        assert!(!mask[0]);
        assert!(mask[1]); // now only "b"
        assert!(!mask[2]);
        assert!(!mask[3]);

        sampler.record_token("b");
        let mask = sampler.get_token_mask();
        assert!(!mask[0]);
        assert!(!mask[1]);
        assert!(mask[2]); // now only "c"
        assert!(!mask[3]);
    }

    /// F2 — GBNF with a nonterminal + repetition: `root ::= "[" digit "]"`,
    /// `digit ::= [0-9]+`. After "[" only a digit is allowed (not "]"), and a
    /// bare letter is masked.
    #[test]
    fn test_gbnf_enforcement_nonterminal() {
        let src = "root ::= \"[\" digit \"]\"\ndigit ::= [0-9]";
        let grammar = GbnfGrammar::parse(src).unwrap();
        let vocab = vec![
            "[".to_string(),
            "]".to_string(),
            "5".to_string(),
            "a".to_string(),
        ];
        let mut sampler = GrammarSampler::new(Grammar::Gbnf(grammar), vocab);

        let mask = sampler.get_token_mask();
        assert!(mask[0]); // "[" first
        assert!(!mask[2]);

        sampler.record_token("[");
        let mask = sampler.get_token_mask();
        assert!(mask[2]); // digit allowed
        assert!(!mask[1]); // "]" not allowed yet (digit required)
        assert!(!mask[3]); // letter masked

        sampler.record_token("5");
        let mask = sampler.get_token_mask();
        assert!(mask[1]); // now "]" closes
        assert!(!mask[2]);
    }

    /// F3 — JSON structural enforcement. After `{`, the next allowed token must
    /// start a string key or be `}`; a bare identifier or a nested `{` (where a
    /// key is required) is masked.
    #[test]
    fn test_json_structural_after_open_brace() {
        let vocab = vec![
            "\"".to_string(),      // start of a key string
            "}".to_string(),       // close empty object
            "abc".to_string(),     // bare identifier (invalid key)
            "{".to_string(),       // nested object where a key is required
            "\"key\"".to_string(), // full quoted key
        ];
        let grammar = Grammar::Json(JsonGrammar::any());
        let mut sampler = GrammarSampler::new(grammar, vocab);

        sampler.record_token("{");
        let mask = sampler.get_token_mask();
        assert!(mask[0]); // '"' begins a key
        assert!(mask[1]); // '}' closes the object
        assert!(!mask[2]); // bare identifier masked
        assert!(!mask[3]); // '{' where a key is required, masked
        assert!(mask[4]); // full "key" token accepted
    }

    /// F3 — a value where a key is expected is masked; after a key + colon, a
    /// value is required (not another key/colon).
    #[test]
    fn test_json_structural_key_colon_value() {
        let vocab = vec![
            "\"k\"".to_string(),
            ":".to_string(),
            "123".to_string(),
            ",".to_string(),
        ];
        let grammar = Grammar::Json(JsonGrammar::any());
        let mut sampler = GrammarSampler::new(grammar, vocab);

        sampler.record_token("{");
        // Expect a key: ':' , number, and ',' are all structurally invalid here.
        let mask = sampler.get_token_mask();
        assert!(mask[0]); // "k" key
        assert!(!mask[1]); // ':' not allowed as key
        assert!(!mask[2]); // number not allowed as key
        assert!(!mask[3]); // ',' not allowed as key

        sampler.record_token("\"k\"");
        let mask = sampler.get_token_mask();
        assert!(mask[1]); // now ':' expected
        assert!(!mask[2]); // value not yet (colon first)

        sampler.record_token(":");
        let mask = sampler.get_token_mask();
        assert!(mask[2]); // now a value is required
        assert!(!mask[1]); // another ':' invalid
    }

    /// Structural JSON masking must reject invalid continuations, and `reset`
    /// must clear the recorded text and validator state.
    #[test]
    fn test_json_structural_masking_and_reset() {
        let vocab = vec![
            "{".to_string(),
            "}".to_string(),
            "\"a\"".to_string(),
            "  ".to_string(),
        ];
        let grammar = Grammar::Json(JsonGrammar::any());
        let mut sampler = GrammarSampler::new(grammar, vocab);

        // Empty: only an opener (or blank) may start a JSON document.
        let mask = sampler.get_token_mask();
        assert!(mask[0]); // "{"
        assert!(!mask[1]); // "}" cannot start
        assert!(!mask[2]); // a bare string is not allowed as the top-level start here

        // After "{": a key or the closing "}" is allowed, but NOT another "{"
        // (structural JSON requires a string key before a value).
        sampler.record_token("{");
        let mask = sampler.get_token_mask();
        assert!(!mask[0]); // nested "{" is invalid where a key is required
        assert!(mask[1]); // "}" -> closes the object
        assert!(mask[2]); // "\"a\"" -> a key string

        // Close it: "{}" -> top-level document complete -> further content blocked.
        sampler.record_token("}");
        assert!(sampler.is_complete());
        let mask = sampler.get_token_mask();
        assert!(!mask[0]); // no more openers after closure
        assert!(!mask[2]); // no more content
        assert!(mask[3]); // trailing whitespace still allowed

        // reset() clears generated text and structural state.
        sampler.reset();
        assert!(!sampler.is_complete());
        assert!(sampler.generated.is_empty());
    }

    /// A token that would close a container twice (an unmatched closer after
    /// the document is already complete) is masked out.
    #[test]
    fn test_json_unbalanced_closer_blocked() {
        let vocab = vec!["}".to_string()];
        let grammar = Grammar::Json(JsonGrammar::any());
        let mut sampler = GrammarSampler::new(grammar, vocab);

        sampler.record_token("{"); // opens the root object
        sampler.record_token("}"); // closes it; generated = "{}", document complete
        let mask = sampler.get_token_mask();
        // Document already complete => an extra "}" is disallowed.
        assert!(!mask[0]);
    }
}
