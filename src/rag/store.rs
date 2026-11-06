//! RAG vector store with pgvector

use deadpool_postgres::{Config, Pool, Runtime};
use pgvector::Vector;
use serde::{Deserialize, Serialize};
use tokio_postgres::NoTls;

use super::{RagConfig, RagError, RagResult};

/// Metadata filter for search queries
///
/// Filters can be combined using AND/OR logic and support various comparison operators
/// for JSONB fields in PostgreSQL.
///
/// # Example
///
/// ```rust,ignore
/// use llama_rs::rag::MetadataFilter;
///
/// // Simple equality filter
/// let filter = MetadataFilter::eq("source", "docs/readme.md");
///
/// // Combine filters with AND
/// let filter = MetadataFilter::and(vec![
///     MetadataFilter::eq("type", "documentation"),
///     MetadataFilter::gte("version", 2),
/// ]);
///
/// // Complex filter with OR
/// let filter = MetadataFilter::or(vec![
///     MetadataFilter::eq("category", "api"),
///     MetadataFilter::contains("tags", "important"),
/// ]);
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum MetadataFilter {
    /// Equality, typed: a string value matches a JSON string, or a number
    /// with the same text; a number matches a JSON number of equal value
    /// (`2020` = `2020.0`), or a string with the same text; a boolean a
    /// JSON boolean. `null`, objects and arrays are refused (use
    /// [`Self::Exists`] / [`Self::NotExists`]).
    Eq {
        field: String,
        value: serde_json::Value,
    },

    /// Not [`Self::Eq`] -- a row without the key matches too.
    Ne {
        field: String,
        value: serde_json::Value,
    },

    /// Greater than a number: only rows whose value is a JSON number
    /// (others never match). `value` is a JSON number or a string holding
    /// a decimal literal (compared exactly as written, beyond f64
    /// precision); anything else is refused.
    Gt {
        field: String,
        value: serde_json::Value,
    },

    /// Greater than or equal (as [`Self::Gt`]).
    Gte {
        field: String,
        value: serde_json::Value,
    },

    /// Less than (as [`Self::Gt`]).
    Lt {
        field: String,
        value: serde_json::Value,
    },

    /// Less than or equal (as [`Self::Gt`]).
    Lte {
        field: String,
        value: serde_json::Value,
    },

    /// The key is present (any value, `null` included).
    Exists { field: String },

    /// The key is absent.
    NotExists { field: String },

    /// A string value contains `value`, case-insensitive, literally (`%`
    /// and `_` match only themselves) -- or an array holds such a string
    /// (Bedrock's `stringContains`). Other values never match.
    Contains { field: String, value: String },

    /// A string value starts with `value` (literally; strings only).
    StartsWith { field: String, value: String },

    /// A string value ends with `value` (literally; strings only).
    EndsWith { field: String, value: String },

    /// An array value holds the string `value` (only JSON arrays match).
    InArray { field: String, value: String },

    /// [`Self::Eq`] to any of `values` (empty: nothing matches).
    In {
        field: String,
        values: Vec<serde_json::Value>,
    },

    /// Not [`Self::In`] -- a row without the key matches too (empty:
    /// everything matches).
    NotIn {
        field: String,
        values: Vec<serde_json::Value>,
    },

    /// A raw SQL/JSON path predicate: `metadata @? path`.
    JsonPath { path: String },

    /// Logical AND of multiple filters (empty: everything matches)
    And { filters: Vec<MetadataFilter> },

    /// Logical OR of multiple filters (empty: nothing matches)
    Or { filters: Vec<MetadataFilter> },

    /// Logical NOT; a condition false on a row (a missing key included)
    /// makes its `Not` true there.
    Not { filter: Box<MetadataFilter> },
}

impl MetadataFilter {
    // Convenience constructors

    /// Create an equality filter
    pub fn eq(field: impl Into<String>, value: impl Into<serde_json::Value>) -> Self {
        Self::Eq {
            field: field.into(),
            value: value.into(),
        }
    }

    /// Create a not-equal filter
    pub fn ne(field: impl Into<String>, value: impl Into<serde_json::Value>) -> Self {
        Self::Ne {
            field: field.into(),
            value: value.into(),
        }
    }

    /// Create a greater-than filter
    pub fn gt(field: impl Into<String>, value: impl Into<serde_json::Value>) -> Self {
        Self::Gt {
            field: field.into(),
            value: value.into(),
        }
    }

    /// Create a greater-than-or-equal filter
    pub fn gte(field: impl Into<String>, value: impl Into<serde_json::Value>) -> Self {
        Self::Gte {
            field: field.into(),
            value: value.into(),
        }
    }

    /// Create a less-than filter
    pub fn lt(field: impl Into<String>, value: impl Into<serde_json::Value>) -> Self {
        Self::Lt {
            field: field.into(),
            value: value.into(),
        }
    }

    /// Create a less-than-or-equal filter
    pub fn lte(field: impl Into<String>, value: impl Into<serde_json::Value>) -> Self {
        Self::Lte {
            field: field.into(),
            value: value.into(),
        }
    }

    /// Create an exists filter
    pub fn exists(field: impl Into<String>) -> Self {
        Self::Exists {
            field: field.into(),
        }
    }

    /// Create a not-exists filter
    pub fn not_exists(field: impl Into<String>) -> Self {
        Self::NotExists {
            field: field.into(),
        }
    }

    /// Create a contains filter (case-insensitive substring match)
    pub fn contains(field: impl Into<String>, value: impl Into<String>) -> Self {
        Self::Contains {
            field: field.into(),
            value: value.into(),
        }
    }

    /// Create a starts-with filter
    pub fn starts_with(field: impl Into<String>, value: impl Into<String>) -> Self {
        Self::StartsWith {
            field: field.into(),
            value: value.into(),
        }
    }

    /// Create an ends-with filter
    pub fn ends_with(field: impl Into<String>, value: impl Into<String>) -> Self {
        Self::EndsWith {
            field: field.into(),
            value: value.into(),
        }
    }

    /// Create a filter for checking if value is in a JSON array field
    pub fn in_array(field: impl Into<String>, value: impl Into<String>) -> Self {
        Self::InArray {
            field: field.into(),
            value: value.into(),
        }
    }

    /// Create an IN filter
    pub fn in_values(field: impl Into<String>, values: Vec<serde_json::Value>) -> Self {
        Self::In {
            field: field.into(),
            values,
        }
    }

    /// Create a NOT IN filter
    pub fn not_in(field: impl Into<String>, values: Vec<serde_json::Value>) -> Self {
        Self::NotIn {
            field: field.into(),
            values,
        }
    }

    /// Create a JSON path filter
    pub fn json_path(path: impl Into<String>) -> Self {
        Self::JsonPath { path: path.into() }
    }

    /// Create an AND filter combining multiple filters
    pub fn and(filters: Vec<MetadataFilter>) -> Self {
        Self::And { filters }
    }

    /// Create an OR filter combining multiple filters
    pub fn or(filters: Vec<MetadataFilter>) -> Self {
        Self::Or { filters }
    }

    /// Create a NOT filter
    /// Named `not` to match `and`/`or` in this builder. Implementing
    /// `std::ops::Not` instead would be wrong: this constructs a filter
    /// node from an argument rather than negating `self`, and `!filter`
    /// would read as an operation on a value that does not exist yet.
    #[allow(clippy::should_implement_trait)]
    pub fn not(filter: MetadataFilter) -> Self {
        Self::Not {
            filter: Box::new(filter),
        }
    }

    /// Convert the filter to a SQL WHERE clause fragment
    ///
    /// Returns the SQL string and a list of parameter values.
    /// Returns an error if any field name contains invalid characters.
    pub fn to_sql(&self, param_offset: usize) -> RagResult<(String, Vec<String>)> {
        let mut params = Vec::new();
        let sql = self.to_sql_inner(param_offset, &mut params)?;
        Ok((sql, params))
    }

    fn to_sql_inner(&self, param_offset: usize, params: &mut Vec<String>) -> RagResult<String> {
        // The next bind parameter, `$n`, holding `value`.
        let mut bind = |value: String| {
            params.push(value);
            format!("${}", param_offset + params.len())
        };
        let sql = match self {
            // Combinators.
            Self::And { filters } => {
                if filters.is_empty() {
                    return Ok("TRUE".to_string());
                }
                let mut parts = Vec::with_capacity(filters.len());
                for f in filters {
                    // Pass param_offset unchanged — each child reads params.len()
                    // internally to determine its own parameter index.
                    parts.push(f.to_sql_inner(param_offset, params)?);
                }
                return Ok(format!("({})", parts.join(" AND ")));
            }

            Self::Or { filters } => {
                if filters.is_empty() {
                    return Ok("FALSE".to_string());
                }
                let mut parts = Vec::with_capacity(filters.len());
                for f in filters {
                    parts.push(f.to_sql_inner(param_offset, params)?);
                }
                return Ok(format!("({})", parts.join(" OR ")));
            }

            // Negation is where SQL's third value would show: a condition
            // that is `NULL` on a row (a missing key) is false here first,
            // so its `NOT` is true -- "is not", missing keys included, the
            // same as `notEquals`. Positive conditions stay bare: `WHERE`
            // already treats `NULL` as false, and a bare comparison is one
            // an index (the source btree, an operator's own) can serve.
            Self::Not { filter } => {
                return Ok(format!(
                    "NOT COALESCE({}, FALSE)",
                    filter.to_sql_inner(param_offset, params)?
                ));
            }

            Self::JsonPath { path } => format!("metadata @? {}::jsonpath", sql_literal(path)),

            // Leaves.
            Self::Eq { field, value } => equality(field, value, &mut bind)?,

            // A row without the key is "not equal" too (`NOT NULL` is
            // `NULL`, so the equality is made false first).
            Self::Ne { field, value } => format!(
                "NOT COALESCE({}, FALSE)",
                equality(field, value, &mut bind)?
            ),

            Self::Gt { field, value } => numeric_comparison(field, ">", value, &mut bind)?,
            Self::Gte { field, value } => numeric_comparison(field, ">=", value, &mut bind)?,
            Self::Lt { field, value } => numeric_comparison(field, "<", value, &mut bind)?,
            Self::Lte { field, value } => numeric_comparison(field, "<=", value, &mut bind)?,

            Self::Exists { field } => format!("({}) IS NOT NULL", field_json(field)?),

            Self::NotExists { field } => format!("({}) IS NULL", field_json(field)?),

            // The text operators test string values only: an array's or
            // object's `->>` is its JSON text, where a match could span
            // elements or punctuation.
            // `stringContains` also matches a list holding such a string
            // (the Bedrock semantics `/retrieve` follows).
            Self::Contains { field, value } => {
                let pattern = bind(format!("%{}%", escape_like(value)));
                let json = field_json(field)?;
                // The `CASE` guarantees `jsonb_array_elements` only ever
                // sees an array (`AND` does not fix evaluation order, and on
                // a scalar or object it raises an error).
                format!(
                    "({} OR CASE WHEN jsonb_typeof({json}) = 'array' THEN EXISTS (\
                     SELECT 1 FROM jsonb_array_elements({json}) element \
                     WHERE jsonb_typeof(element) = 'string' \
                     AND element #>> '{{}}' ILIKE {pattern} {LIKE_ESCAPE}) ELSE FALSE END)",
                    string_like(field, "ILIKE", &pattern)?
                )
            }

            Self::StartsWith { field, value } => {
                let pattern = bind(format!("{}%", escape_like(value)));
                string_like(field, "LIKE", &pattern)?
            }

            Self::EndsWith { field, value } => {
                let pattern = bind(format!("%{}", escape_like(value)));
                string_like(field, "LIKE", &pattern)?
            }

            // Arrays only: on an object `?` tests for a key, on a string
            // for equality.
            Self::InArray { field, value } => {
                let json = field_json(field)?;
                format!(
                    "(jsonb_typeof({json}) = 'array' AND ({json}) ? {})",
                    bind(value.clone())
                )
            }

            Self::In { field, values } => {
                if values.is_empty() {
                    return Ok("FALSE".to_string());
                }
                any_equal(field, values, &mut bind)?
            }

            // As `Ne`: a row without the key is in none of the values.
            Self::NotIn { field, values } => {
                if values.is_empty() {
                    return Ok("TRUE".to_string());
                }
                format!(
                    "NOT COALESCE({}, FALSE)",
                    any_equal(field, values, &mut bind)?
                )
            }
        };
        Ok(sql)
    }

    /// Parse a filter from a simple string syntax
    ///
    /// Supported formats:
    /// - `field=value` - equality
    /// - `field!=value` - not equal
    /// - `field>value` - greater than
    /// - `field>=value` - greater than or equal
    /// - `field<value` - less than
    /// - `field<=value` - less than or equal
    /// - `field~value` - contains (case-insensitive)
    /// - `field^value` - starts with
    /// - `field$value` - ends with
    /// - `field?` - exists
    /// - `!field?` - not exists
    pub fn parse(s: &str) -> Result<Self, String> {
        let s = s.trim();

        // Check for exists/not exists (a key with no operator in it: in
        // `a=b?` the `?` is part of the value)
        let has_operator = |text: &str| text.contains(['=', '>', '<', '~', '^', '$']);
        if let Some(key) = s.strip_suffix('?')
            && !has_operator(key)
        {
            if let Some(key) = key.strip_prefix('!') {
                return Ok(Self::not_exists(key));
            }
            return Ok(Self::exists(key));
        }

        // The operator is the first one in the text (the longer of two at
        // the same place: `>=` over `>`); everything after it is the value,
        // which may itself contain operator characters (`msg~a!=b` is
        // "msg contains a!=b"). A field name cannot contain one -- it
        // would make the filter mean something else -- which the earliest
        // match guarantees.
        let operators = [">=", "<=", "!=", "=", ">", "<", "~", "^", "$"];
        let found = s.char_indices().find_map(|(pos, _)| {
            operators
                .iter()
                .find(|op| s[pos..].starts_with(*op))
                .map(|op| (pos, op))
        });

        let Some((pos, op)) = found else {
            return Err(format!("Invalid filter syntax: {}", s));
        };
        let field = s[..pos].trim();
        let value = s[pos + op.len()..].trim();
        if field.is_empty() {
            return Err(format!("Invalid filter syntax (no field name): {}", s));
        }

        // Try to parse as number first, then as string
        let json_value: serde_json::Value = if let Ok(n) = value.parse::<i64>() {
            serde_json::Value::Number(n.into())
        } else if let Ok(n) = value.parse::<f64>() {
            serde_json::Number::from_f64(n)
                .map(serde_json::Value::Number)
                .unwrap_or_else(|| serde_json::Value::String(value.to_string()))
        } else if value == "true" {
            serde_json::Value::Bool(true)
        } else if value == "false" {
            serde_json::Value::Bool(false)
        } else if value == "null" {
            serde_json::Value::Null
        } else {
            serde_json::Value::String(value.to_string())
        };

        Ok(match *op {
            "=" => text_equality(field, json_value, value),
            "!=" => Self::not(text_equality(field, json_value, value)),
            // A comparison bound is the text as typed when it is a decimal
            // literal (compared exactly, see `numeric_comparison`), never
            // the f64 it parsed to.
            ">" => Self::gt(field, numeric_bound(json_value, value)),
            ">=" => Self::gte(field, numeric_bound(json_value, value)),
            "<" => Self::lt(field, numeric_bound(json_value, value)),
            "<=" => Self::lte(field, numeric_bound(json_value, value)),
            "~" => Self::contains(field, value),
            "^" => Self::starts_with(field, value),
            "$" => Self::ends_with(field, value),
            _ => unreachable!(),
        })
    }

    /// Parse multiple filters from a string, combining with AND
    ///
    /// Filters are separated by `;` or newlines
    pub fn parse_many(s: &str) -> Result<Self, String> {
        let filters: Result<Vec<_>, _> = s
            .split([';', '\n'])
            .map(|p| p.trim())
            .filter(|p| !p.is_empty())
            .map(Self::parse)
            .collect();

        let filters = filters?;

        if filters.is_empty() {
            return Err("No filters provided".to_string());
        }

        if filters.len() == 1 {
            Ok(filters.into_iter().next().unwrap())
        } else {
            Ok(Self::and(filters))
        }
    }
}

/// Validate a field name for use in SQL: non-empty, at most 128 bytes,
/// no control characters (it is quoted, never spliced raw)
fn validate_field_name(field: &str) -> Result<&str, RagError> {
    if field.is_empty() {
        return Err(RagError::Unsupported("Empty field name".into()));
    }
    if field.len() > 128 {
        return Err(RagError::Unsupported("Field name too long".into()));
    }
    // Any key ingested metadata can hold (`doc-type`, `x-amz-...`) is
    // filterable: keys reach the SQL as quoted literals (`sql_literal`).
    // Control characters (NUL above all, which Postgres text cannot hold)
    // are refused; `.` separates the segments of a nested path.
    if field.chars().any(char::is_control) {
        return Err(RagError::Unsupported(format!(
            "Invalid field name {field:?}: control characters are not allowed"
        )));
    }
    Ok(field)
}

/// The SQL path of a validated field: a plain key is a top-level metadata
/// key; a dotted one (`parent.tenant`) a path into nested objects.
fn field_path(field: &str) -> Result<Vec<&str>, RagError> {
    let field = validate_field_name(field)?;
    let parts: Vec<&str> = field.split('.').collect();
    if parts.iter().any(|part| part.is_empty()) {
        return Err(RagError::Unsupported(format!(
            "Invalid field name '{field}': empty path segment"
        )));
    }
    Ok(parts)
}

/// `text` as a SQL string literal: an escape string (`E'...'`) with its
/// backslashes and quotes escaped, which reads the same whatever the
/// server's `standard_conforming_strings` -- a plain `'...'` literal with
/// only its quotes doubled would let a backslash escape the closing quote
/// on a server with that setting off.
fn sql_literal(text: &str) -> String {
    format!("E'{}'", text.replace('\\', "\\\\").replace('\'', "''"))
}

/// The escape character of every `LIKE` pattern (see [`escape_like`]), as
/// an escape-string literal for the same reason as [`sql_literal`].
const LIKE_ESCAPE: &str = "ESCAPE E'\\\\'";

/// The SQL path expression after `#>` / `#>>`: an array of literal keys.
fn path_array(parts: &[&str]) -> String {
    let keys: Vec<String> = parts.iter().map(|part| sql_literal(part)).collect();
    format!("ARRAY[{}]::text[]", keys.join(", "))
}

/// The field's value as text (`->>` / `#>>`), `NULL` when absent.
fn field_text(field: &str) -> Result<String, RagError> {
    let parts = field_path(field)?;
    Ok(match parts.as_slice() {
        [key] => format!("metadata->>{}", sql_literal(key)),
        path => format!("metadata#>>{}", path_array(path)),
    })
}

/// The field's value as JSON (`->` / `#>`), `NULL` when absent.
fn field_json(field: &str) -> Result<String, RagError> {
    let parts = field_path(field)?;
    Ok(match parts.as_slice() {
        [key] => format!("metadata->{}", sql_literal(key)),
        path => format!("metadata#>{}", path_array(path)),
    })
}

/// Whether a field equals `value`, typed: a string matches a JSON string,
/// a boolean a JSON boolean, and a number a JSON number of equal value
/// (`2020` equals `2020.0`; the `CASE` keeps the cast off non-numbers) or
/// a string of the same text (`"3"`: a typed `version=3` filter cannot say
/// which the author stored).
/// `NULL` when the field is absent. `null`, objects and arrays are refused
/// -- use `exists` / `notExists` for presence.
fn equality(
    field: &str,
    value: &serde_json::Value,
    bind: &mut impl FnMut(String) -> String,
) -> RagResult<String> {
    let json = field_json(field)?;
    match value {
        // A string also matches a stored number of the same text (`"2020"`
        // finds 2020), as a number matches a stored string: clients that
        // send every value as a string, and a typed `version=3`, both work.
        serde_json::Value::String(text) => {
            let text_expr = field_text(field)?;
            let param = bind(text.clone());
            Ok(format!(
                "(jsonb_typeof({json}) IN ('string', 'number') AND {text_expr} = {param})"
            ))
        }
        serde_json::Value::Bool(_) => {
            let param = bind(value.to_string());
            Ok(format!("({json} = {param}::text::jsonb)"))
        }
        serde_json::Value::Number(_) => {
            let text_expr = field_text(field)?;
            let param = bind(value.to_string());
            Ok(format!(
                "CASE jsonb_typeof({json}) \
                 WHEN 'number' THEN ({text_expr})::numeric = {param}::text::numeric \
                 WHEN 'string' THEN {text_expr} = {param}::text END"
            ))
        }
        _ => Err(RagError::Unsupported(format!(
            "an equality filter on '{field}' needs a string, number or boolean, not {value}"
        ))),
    }
}

/// Whether a field equals any of `values` (each as in [`equality`]): the
/// values grouped by type, each group one array comparison (`= ANY`) -- a
/// thousand-value list costs a row three comparisons, not a thousand.
fn any_equal(
    field: &str,
    values: &[serde_json::Value],
    bind: &mut impl FnMut(String) -> String,
) -> RagResult<String> {
    let mut strings = Vec::new();
    let mut numbers = Vec::new();
    let mut booleans = Vec::new();
    for value in values {
        match value {
            serde_json::Value::String(text) => strings.push(text.clone()),
            serde_json::Value::Number(_) => numbers.push(value.to_string()),
            serde_json::Value::Bool(_) => booleans.push(value.to_string()),
            _ => {
                return Err(RagError::Unsupported(format!(
                    "an equality filter on '{field}' needs strings, numbers or booleans, \
                     not {value}"
                )));
            }
        }
    }
    let json = field_json(field)?;
    let text = field_text(field)?;
    let mut parts = Vec::new();
    if !strings.is_empty() {
        let param = bind(array_literal(&strings));
        parts.push(format!(
            "(jsonb_typeof({json}) IN ('string', 'number') AND {text} = ANY({param}::text::text[]))"
        ));
    }
    if !numbers.is_empty() {
        let param = bind(array_literal(&numbers));
        parts.push(format!(
            "CASE jsonb_typeof({json}) \
             WHEN 'number' THEN ({text})::numeric = ANY({param}::text::numeric[]) \
             WHEN 'string' THEN {text} = ANY({param}::text::text[]) END"
        ));
    }
    if !booleans.is_empty() {
        let param = bind(array_literal(&booleans));
        parts.push(format!("{json} = ANY({param}::text::jsonb[])"));
    }
    Ok(format!("({})", parts.join(" OR ")))
}

/// `items` as a Postgres array literal (`{"a","b"}`), every element quoted
/// with its `\` and `"` escaped: the text a bound parameter is cast from.
fn array_literal(items: &[String]) -> String {
    let quoted: Vec<String> = items
        .iter()
        .map(|item| format!("\"{}\"", item.replace('\\', "\\\\").replace('"', "\\\"")))
        .collect();
    format!("{{{}}}", quoted.join(","))
}

/// A numeric comparison of a field with `value`, which must be a number. A
/// row whose field is not a JSON number simply does not match: the `CASE`
/// keeps the cast from ever running on it (an error would fail the whole
/// search). The value is bound as text (`$n::text::numeric`: a bare
/// `$n::numeric` would make Postgres expect a numeric parameter, which a
/// text value cannot be sent as).
fn numeric_comparison(
    field: &str,
    op: &str,
    value: &serde_json::Value,
    bind: &mut impl FnMut(String) -> String,
) -> RagResult<String> {
    // A JSON number, or a string holding a plain decimal literal -- bound
    // as that exact text, so a bound beyond f64 precision (a 23-digit id,
    // `1e-400`) is compared as written, not as a rounded float.
    let literal = match value {
        serde_json::Value::Number(n) => n.to_string(),
        serde_json::Value::String(text) if is_decimal_literal(text) => text.clone(),
        _ => {
            return Err(RagError::Unsupported(format!(
                "a numeric comparison on '{field}' needs a number, not {value}"
            )));
        }
    };
    let json = field_json(field)?;
    let text = field_text(field)?;
    let param = bind(literal);
    Ok(format!(
        "CASE WHEN jsonb_typeof({json}) = 'number' THEN ({text})::numeric {op} {param}::text::numeric \
         ELSE FALSE END"
    ))
}

/// A filter-text comparison bound: the text as typed when it is a decimal
/// literal (exact, beyond f64), else what it parsed to (refused later if
/// not a number).
fn numeric_bound(parsed: serde_json::Value, text: &str) -> serde_json::Value {
    if is_decimal_literal(text) {
        serde_json::Value::String(text.to_string())
    } else {
        parsed
    }
}

/// The most digits, and the largest exponent, a numeric filter bound may
/// have (see [`is_decimal_literal`]).
const MAX_LITERAL_DIGITS: u32 = 1000;

/// Whether `text` is a plain decimal literal Postgres `numeric` reads
/// exactly: an optional sign, digits with an optional fraction (or a bare
/// fraction), an optional exponent. No `NaN` / `Infinity`, no spaces.
fn is_decimal_literal(text: &str) -> bool {
    let body = text.strip_prefix(['+', '-']).unwrap_or(text);
    let (mantissa, exponent) = match body.find(['e', 'E']) {
        Some(at) => (&body[..at], Some(&body[at + 1..])),
        None => (body, None),
    };
    let (whole, fraction) = match mantissa.split_once('.') {
        Some((whole, fraction)) => (whole, Some(fraction)),
        None => (mantissa, None),
    };
    let digits = |part: &str| part.bytes().all(|b| b.is_ascii_digit());
    let mantissa_ok = digits(whole)
        && fraction.is_none_or(digits)
        && !(whole.is_empty() && fraction.is_none_or(str::is_empty));
    // Bounded so every accepted literal is one Postgres `numeric` holds
    // (up to 131072 digits before the point, 16383 after): at most
    // MAX_LITERAL_DIGITS digits and an exponent of at most that size, so
    // an out-of-range bound is the client's 400 here, never a query error.
    let exponent_ok = exponent.is_none_or(|e| {
        let e = e.strip_prefix(['+', '-']).unwrap_or(e);
        !e.is_empty() && digits(e) && e.parse::<u32>().is_ok_and(|e| e <= MAX_LITERAL_DIGITS)
    });
    let digit_count = whole.len() + fraction.map_or(0, str::len);
    mantissa_ok && exponent_ok && digit_count <= MAX_LITERAL_DIGITS as usize
}

/// The equality a filter-text `field=value` means. A number whose text
/// survives parsing (`3`, `1.5`) is that number (matching numerically, and
/// a string of the same text). One written another way (`02134`, `10.50`,
/// `1e3`) means either reading: a stored JSON number of equal value
/// (`10.50` finds 10.5) -- numbers only, through the numeric comparisons,
/// so `02134` never finds the different string "2134" -- or the exact text
/// as written (`02134` finds "02134").
///
/// The numeric reading's bounds are the text as typed (see
/// `numeric_comparison`), never the f64 it parsed to. `true` / `false`
/// likewise mean the JSON boolean or the stored text "true" / "false".
fn text_equality(field: &str, parsed: serde_json::Value, text: &str) -> MetadataFilter {
    match &parsed {
        // A number whose text survives parsing: that number.
        serde_json::Value::Number(n) if n.to_string() == text => MetadataFilter::eq(field, parsed),
        // A decimal literal written another way, or beyond f64 range
        // (`1e400`, which parses to infinity): an equal JSON number,
        // compared exactly as typed, or the exact text.
        _ if is_decimal_literal(text) => MetadataFilter::or(vec![
            MetadataFilter::and(vec![
                MetadataFilter::gte(field, text),
                MetadataFilter::lte(field, text),
            ]),
            MetadataFilter::eq(field, text),
        ]),
        // Too long to compare exactly: the text reading only.
        serde_json::Value::Number(_) => MetadataFilter::eq(field, text),
        serde_json::Value::Bool(_) => MetadataFilter::or(vec![
            MetadataFilter::eq(field, parsed.clone()),
            MetadataFilter::eq(field, text),
        ]),
        _ => MetadataFilter::eq(field, parsed),
    }
}

/// A string value matched against a bound `LIKE` / `ILIKE` pattern (see
/// [`LIKE_ESCAPE`]); a non-string value never matches.
fn string_like(field: &str, op: &str, pattern: &str) -> RagResult<String> {
    let json = field_json(field)?;
    let text = field_text(field)?;
    Ok(format!(
        "(jsonb_typeof({json}) = 'string' AND {text} {op} {pattern} {LIKE_ESCAPE})"
    ))
}

/// `value` as a literal inside a `LIKE` pattern (with `ESCAPE '\'`): its
/// `%`, `_` and `\` match only themselves, so a filter never matches more
/// than it states.
fn escape_like(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for c in value.chars() {
        if matches!(c, '%' | '_' | '\\') {
            escaped.push('\\');
        }
        escaped.push(c);
    }
    escaped
}

/// A document with its embedding stored in the vector database
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Document {
    /// Unique identifier
    pub id: i64,
    /// Text content
    pub content: String,
    /// Optional metadata as JSON
    pub metadata: Option<serde_json::Value>,
    /// Similarity score from search (only populated in search results)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f32>,
}

/// A document to be inserted (without ID)
#[derive(Debug, Clone)]
pub struct NewDocument {
    /// Text content
    pub content: String,
    /// Embedding vector
    pub embedding: Vec<f32>,
    /// Optional metadata
    pub metadata: Option<serde_json::Value>,
}

/// The comment [`RagStore::ensure_table`] puts on a table it created: index
/// repair ([`RagStore::ensure_indexes`]) only touches a table carrying it.
const OWNED_TABLE_MARKER: &str = "llama-rs: table created by the server";

/// Rows per IVFFlat list a table must hold before
/// [`RagStore::ensure_indexes`] builds its IVFFlat index: each centroid is
/// then trained on several real points (an index trained on a handful of
/// rows keeps poor centroids, and so poor recall, for good).
const IVFFLAT_ROWS_PER_LIST: i64 = 10;

/// What [`RagStore::ensure_indexes`] found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexState {
    /// Every index exists as configured.
    Complete,
    /// The table is not the store's own (an operator's): never indexed by
    /// it.
    Unmanaged,
    /// An IVFFlat index waits for the table to hold rows enough.
    Waiting,
    /// Another session holds the table's build lock (it is building).
    Busy,
}

/// A failed query, as the store reports it: the one conversion every store
/// method uses.
fn query_failed(e: tokio_postgres::Error) -> RagError {
    RagError::QueryFailed(format!("{}", e))
}

/// Why a hybrid search or keyword index is refused on a table without the
/// `content_tsv` column (one created while the store was semantic).
pub(super) const NO_KEYWORD_COLUMN: &str = "this knowledge base's table was created for semantic search and \
     has no keyword column; hybrid search needs the table created as hybrid";

/// Whether `table` has the generated `content_tsv` column hybrid search
/// reads. A table created while the store was semantic has none, and is
/// never altered to add it (that rewrites the whole table under an
/// exclusive lock).
async fn has_keyword_column(client: &tokio_postgres::Client, table: &str) -> RagResult<bool> {
    let row = client
        .query_one(
            "SELECT EXISTS (SELECT 1 FROM pg_attribute WHERE attrelid = to_regclass($1) \
             AND attname = 'content_tsv' AND NOT attisdropped)",
            &[&table],
        )
        .await
        .map_err(query_failed)?;
    Ok(row.get(0))
}

/// What one index needs (see [`RagStore::index_action`]).
enum IndexAction {
    Present,
    Wait,
    /// Missing (`replace: false`) or left invalid by a failed build
    /// (`replace: true`: dropped first, it serves nothing).
    Build {
        replace: bool,
    },
    /// Valid but not as configured: built anew under a temporary name and
    /// swapped in, the old one serving until then.
    Rebuild,
}

/// One index of a store's table (see [`RagStore::index_statements`]).
struct IndexStatement {
    /// The `CREATE INDEX ... IF NOT EXISTS` statement.
    sql: String,
    /// Whether it indexes the keyword column (hybrid search's GIN index),
    /// which a table created as semantic lacks.
    keyword: bool,
    /// The index's name, schema-qualified like its table (for lookups).
    qualified_name: String,
    /// The IVFFlat list count, for an IVFFlat vector index.
    ivfflat_lists: Option<u16>,
    /// Text the existing index's definition (`pg_get_indexdef`) must all
    /// contain to be this index as configured -- method, operator class,
    /// options: one built otherwise (by an earlier version, or before the
    /// distance metric, index type or parameters changed) is rebuilt.
    /// Each entry is a group of renderings, any one of which satisfies it
    /// (Postgres renders some text more than one way).
    expect: Vec<Vec<String>>,
    /// The CONCURRENTLY build of the same index under its temporary name
    /// (`staged`): a valid but outdated index is replaced by building this,
    /// then swapping it in, the old one serving until then.
    rebuild_sql: String,
    /// The index's bare name.
    name: String,
    /// Whether an outdated index is rebuilt on its own: for an index whose
    /// definition does not depend on the configuration (every version and
    /// every process builds it alike). A vector index built for another
    /// configuration is only reported, and rebuilt by
    /// [`RagStore::reindex`]: two processes with different settings must
    /// never rebuild it back and forth.
    auto_rebuild: bool,
    /// The temporary names of a rebuild, qualified and bare: the new index
    /// built aside (`staged`) and the old one renamed aside at the swap
    /// (`retired`). Short and hashed from the index's name, so they never
    /// lengthen an identifier or collide with a knowledge base's
    /// relations.
    staged: (String, String),
    retired: (String, String),
}

/// RAG vector store backed by PostgreSQL + pgvector. Cloning shares the
/// connection pool (see [`Self::for_table_config`]).
#[derive(Clone)]
pub struct RagStore {
    pool: Pool,
    config: std::sync::Arc<RagConfig>,
    /// The pool's own connection settings (host, credentials, connect
    /// timeout, options), for the one-off connection an index build uses:
    /// it reaches the database exactly as a pooled connection does.
    pg: std::sync::Arc<tokio_postgres::Config>,
    /// Whether the server's pgvector has iterative index scans (0.8+):
    /// an index scan that keeps going until enough rows pass the query's
    /// filters, instead of filtering one fixed-size candidate list.
    iterative_scans: bool,
    /// Whether this table has the keyword column, once looked up: 0 not
    /// yet known, [`KEYWORD_PRESENT`] or [`KEYWORD_ABSENT`]. Both answers
    /// are kept -- a table never gains or loses the column while in use (a
    /// semantic table is never altered), so a refused hybrid request costs
    /// no lookup after the first.
    keyword_column: std::sync::Arc<std::sync::atomic::AtomicU8>,
    /// The in-process queue per source for replacements (see
    /// [`Self::locked_replace`]), shared by every store on this pool.
    source_locks: SourceLocks,
    /// Whether an index built for another configuration was reported
    /// already (said once per store, not every recheck).
    outdated_warned: Warned,
}

/// [`RagStore::keyword_column`]: the table has the keyword column.
const KEYWORD_PRESENT: u8 = 1;
/// [`RagStore::keyword_column`]: the table has no keyword column.
const KEYWORD_ABSENT: u8 = 2;

/// The `origin` of chunks ingested from files (see
/// [`RagStore::replace_source`]); must match the knowledge base's.
pub(super) const ORIGIN_FILE: &str = "file";

/// One in-process lock per source key, created on first use and dropped
/// once nobody holds or waits for it (so the map holds only sources in
/// flight). Cloning shares the map.
#[derive(Clone, Default)]
struct SourceLocks(
    #[allow(clippy::type_complexity)] // key -> its lock: one map, used in one place
    std::sync::Arc<
        std::sync::Mutex<std::collections::HashMap<String, std::sync::Arc<tokio::sync::Mutex<()>>>>,
    >,
);

impl SourceLocks {
    /// The lock for `key`, after dropping the map's entries nobody uses.
    fn lock_for(&self, key: &str) -> std::sync::Arc<tokio::sync::Mutex<()>> {
        let mut map = match self.0.lock() {
            Ok(map) => map,
            Err(poisoned) => poisoned.into_inner(),
        };
        map.retain(|_, lock| std::sync::Arc::strong_count(lock) > 1);
        std::sync::Arc::clone(map.entry(key.to_string()).or_default())
    }
}

/// Which rows of a source a replacement or removal takes.
#[derive(Clone, Copy)]
enum Scope {
    /// Rows of exactly the origin.
    Only,
    /// Rows of the origin, and rows with no origin at all (a file's:
    /// loaded elsewhere, or before origins were recorded).
    OrNone,
}

impl Scope {
    /// A file's re-ingest or removal also takes origin-less rows; a client
    /// document's never does.
    fn for_origin(origin: &str) -> Self {
        if origin == ORIGIN_FILE {
            Self::OrNone
        } else {
            Self::Only
        }
    }

    /// The rows this scope takes, the origin bound as `$<origin_param>`:
    /// the one statement of the rule, for deletes and lookups alike.
    fn origin_condition(self, origin_param: usize) -> String {
        match self {
            Self::Only => format!("metadata->>'origin' = ${origin_param}"),
            Self::OrNone => {
                format!("(metadata->>'origin' = ${origin_param} OR NOT (metadata ? 'origin'))")
            }
        }
    }

    /// The DELETE of one source (`$1`) of origin `$2`.
    fn delete_one(self, table: &str) -> String {
        format!(
            "DELETE FROM {table} WHERE metadata->>'source' = $1 AND {}",
            self.origin_condition(2)
        )
    }

    /// The DELETE of a list of sources (`$1`, `text[]`) of origin `$2`.
    fn delete_any(self, table: &str) -> String {
        format!(
            "DELETE FROM {table} WHERE metadata->>'source' = ANY($1) AND {}",
            self.origin_condition(2)
        )
    }
}

/// How many sources one batched removal transaction takes (see
/// [`RagStore::remove_sources`]): each holds one advisory lock until the
/// transaction ends, and every lock is a slot in Postgres's shared lock
/// table (`max_locks_per_transaction` per connection, 64 by default) --
/// kept well under it so a removal can never exhaust the table.
const REMOVE_BATCH: usize = 50;

/// How long a replacement of one source waits for another process's
/// replacement of it to finish before giving up.
const REPLACE_LOCK_WAIT: std::time::Duration = std::time::Duration::from_secs(120);

/// 64-bit FNV-1a of `bytes`: a stable, dependency-free name hash (for the
/// temporary index names of a rebuild).
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The advisory-lock key of one source's re-ingests and removals: the one
/// format both the in-process queue and the database lock use.
fn source_lock_key(table: &str, origin: &str, source: &str) -> String {
    format!("llama-rs source: {table}: {origin}: {source}")
}

/// The index warnings a store has given: each said once (per index and
/// kind), not on every recheck -- and one never silencing another.
#[derive(Clone, Default)]
struct Warned(std::sync::Arc<std::sync::Mutex<std::collections::HashSet<String>>>);

impl Warned {
    /// Whether `key` is warned about for the first time (and now marked).
    fn first(&self, key: &str) -> bool {
        match self.0.lock() {
            Ok(mut warned) => warned.insert(key.to_string()),
            Err(poisoned) => poisoned.into_inner().insert(key.to_string()),
        }
    }
}

/// See [`RagStore::stray_indexes`].
#[derive(Default)]
struct StrayIndexes {
    /// Store indexes the configuration no longer has.
    obsolete: Vec<String>,
    /// Temporary indexes of a rebuild that was cut off.
    leftovers: Vec<String>,
}

/// pgvector's largest `hnsw.ef_search`.
const MAX_EF_SEARCH: usize = 1000;

/// Whether pgvector `version` (`major.minor[.patch]`) has iterative index
/// scans (`hnsw.iterative_scan`, `ivfflat.iterative_scan`), added in 0.8.
fn has_iterative_scans(version: &str) -> bool {
    let mut parts = version.split('.').map(|p| p.parse::<u32>().unwrap_or(0));
    let major = parts.next().unwrap_or(0);
    let minor = parts.next().unwrap_or(0);
    (major, minor) >= (0, 8)
}

impl RagStore {
    /// Connect to the vector store
    pub async fn connect(config: RagConfig) -> RagResult<Self> {
        // Validate config first
        config.validate()?;

        let mut pg_config = Config::new();

        // Parse connection string
        let url = url::Url::parse(config.connection_string())
            .map_err(|e| RagError::ConfigError(format!("Invalid connection string: {}", e)))?;

        pg_config.host = url.host_str().map(String::from);
        pg_config.port = url.port();
        pg_config.user = if url.username().is_empty() {
            None
        } else {
            Some(url.username().to_string())
        };
        pg_config.password = url.password().map(String::from);
        pg_config.dbname = Some(url.path().trim_start_matches('/').to_string());

        // Wire pool sizing and connection timeout from the config; without
        // these the `pool_size` / `connect_timeout_secs` knobs are silently
        // ignored and deadpool falls back to its own defaults.
        pg_config.pool = Some(deadpool_postgres::PoolConfig::new(config.pool_size()));
        pg_config.connect_timeout = Some(std::time::Duration::from_secs(
            config.database.connect_timeout_secs,
        ));

        // Apply a server-side statement timeout via PostgreSQL startup
        // options so a stuck query cannot wedge a pooled connection
        // indefinitely. The value is in milliseconds; 0 disables the timeout.
        pg_config.options = Some(format!(
            "-c statement_timeout={}",
            config.statement_timeout_secs().saturating_mul(1000)
        ));

        let pg = std::sync::Arc::new(
            pg_config
                .get_pg_config()
                .map_err(|e| RagError::ConnectionFailed(format!("{}", e)))?,
        );
        let pool = pg_config
            .create_pool(Some(Runtime::Tokio1), NoTls)
            .map_err(|e| RagError::ConnectionFailed(format!("{}", e)))?;

        // Test connection
        let client = pool
            .get()
            .await
            .map_err(|e| RagError::ConnectionFailed(format!("{}", e)))?;

        // Verify pgvector extension is available
        let version: String = client
            .query_one(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'",
                &[],
            )
            .await
            .map_err(|_| {
                RagError::ConnectionFailed(
                    "pgvector extension not installed. Run: CREATE EXTENSION vector;".into(),
                )
            })?
            .get(0);

        Ok(Self {
            pool,
            config: std::sync::Arc::new(config),
            pg,
            iterative_scans: has_iterative_scans(&version),
            keyword_column: Default::default(),
            source_locks: Default::default(),
            outdated_warned: Default::default(),
        })
    }

    /// Connect using configuration loaded from file and/or environment
    pub async fn connect_with_config(config_path: Option<&str>) -> RagResult<Self> {
        let config = RagConfig::load(config_path)?;
        Self::connect(config).await
    }

    /// The `CREATE TABLE` statement for this store's table, with or without
    /// `IF NOT EXISTS`.
    fn create_table_sql(&self, if_not_exists: bool) -> String {
        let tsv_column = if self.config.search_type() == super::SearchType::Hybrid {
            format!(
                ", content_tsv tsvector GENERATED ALWAYS AS (to_tsvector('{}', content)) STORED",
                self.config.text_search_language()
            )
        } else {
            String::new()
        };
        format!(
            r#"
            CREATE TABLE {}{} (
                id BIGSERIAL PRIMARY KEY,
                content TEXT NOT NULL,
                embedding vector({}) NOT NULL,
                metadata JSONB,
                created_at TIMESTAMPTZ DEFAULT NOW(){}
            )
            "#,
            if if_not_exists { "IF NOT EXISTS " } else { "" },
            self.config.table_name(),
            self.config.embedding_dim(),
            tsv_column,
        )
    }

    /// Create the embeddings table if it doesn't exist
    ///
    /// The table schema and indexes are driven by the [`RagConfig`]:
    /// - When `search_type == Hybrid`, a generated `content_tsv` tsvector
    ///   column and a GIN index on it are added for full-text keyword search.
    /// - The vector index type (HNSW or IVFFlat) is determined by
    ///   [`IndexType`](super::IndexType) from the config.
    pub async fn create_table(&self) -> RagResult<()> {
        let client = self.client().await?;

        let create_table = self.create_table_sql(true);

        client
            .execute(&create_table, &[])
            .await
            .map_err(query_failed)?;

        // Create vector and (optionally) GIN indexes
        self.create_index_inner(&client).await?;

        Ok(())
    }

    /// Whether the relation `name` exists (`to_regclass`): a catalog
    /// lookup, no DDL, so it needs no CREATE privilege and takes no lock.
    async fn relation_exists(client: &deadpool_postgres::Object, name: &str) -> RagResult<bool> {
        let row = client
            .query_one("SELECT to_regclass($1) IS NOT NULL", &[&name])
            .await
            .map_err(query_failed)?;
        Ok(row.get(0))
    }

    /// Create this store's table only if it does not exist yet, and report
    /// whether this call created it. An existing table is left alone -- no
    /// DDL at all, so a role that may only read and write rows (a table the
    /// operator created in advance) works, and no DDL lock is taken. A table
    /// created here is marked as the store's own and gets its indexes (an
    /// IVFFlat one once it has rows) through [`Self::ensure_indexes`].
    pub async fn ensure_table(&self) -> RagResult<bool> {
        let mut client = self.client().await?;
        if Self::relation_exists(&client, self.config.table_name()).await? {
            if self.config.search_type() == super::SearchType::Hybrid
                && !has_keyword_column(&client, self.config.table_name()).await?
            {
                tracing::warn!(
                    table = self.config.table_name(),
                    "{NO_KEYWORD_COLUMN}; hybrid requests on it are refused"
                );
            }
            // An operator's table gets no DDL, so the source index a
            // re-ingest deletes by is the operator's to create: without it
            // every ingested document scans the table. Said once, here.
            let row = client
                .query_one(
                    "SELECT obj_description(to_regclass($1), 'pg_class') IS DISTINCT FROM $2, \
                            EXISTS (SELECT 1 FROM pg_index i WHERE i.indrelid = to_regclass($1) \
                                    AND pg_get_indexdef(i.indexrelid) LIKE '%(metadata ->> ''source''%' \
                                    AND pg_get_indexdef(i.indexrelid) LIKE '%text_pattern_ops%')",
                    &[&self.config.table_name(), &OWNED_TABLE_MARKER],
                )
                .await
                .map_err(query_failed)?;
            let (operators, indexed): (bool, bool) = (row.get(0), row.get(1));
            if operators && !indexed {
                tracing::warn!(
                    table = self.config.table_name(),
                    "this table has no text_pattern_ops index on (metadata->>'source'): every \
                     re-ingest and directory delete scans it (a default-opclass index cannot \
                     serve the prefix lookups); create one, e.g. CREATE INDEX ON {} \
                     ((metadata->>'source') text_pattern_ops)",
                    self.config.table_name()
                );
            }
            return Ok(false);
        }
        // A plain CREATE TABLE (not IF NOT EXISTS) and the marker that makes
        // it this store's own, committed together: when two sessions race,
        // exactly one creates (the other gets an error, finds the table and
        // reports it as not its own), and a created table is never left
        // unmarked (which would leave it without indexes for good).
        let created = async {
            let tx = client.transaction().await?;
            tx.execute(&self.create_table_sql(false), &[]).await?;
            tx.execute(
                &format!(
                    "COMMENT ON TABLE {} IS '{OWNED_TABLE_MARKER}'",
                    self.config.table_name()
                ),
                &[],
            )
            .await?;
            tx.commit().await
        }
        .await;
        if let Err(e) = created {
            if Self::relation_exists(&client, self.config.table_name()).await? {
                tracing::debug!("table created concurrently: {e}");
                return Ok(false);
            }
            return Err(RagError::QueryFailed(format!("{}", e)));
        }
        // Its indexes are not built here: a first request must never wait
        // on a build. The caller runs `ensure_indexes` (the server in the
        // background, the CLI once its command is done).
        Ok(true)
    }

    /// A pooled client.
    async fn client(&self) -> RagResult<deadpool_postgres::Object> {
        self.pool
            .get()
            .await
            .map_err(|e| RagError::ConnectionFailed(format!("{}", e)))
    }

    /// Build any missing (or invalid) index of a table this store created
    /// (one carrying its marker; see [`Self::ensure_table`]): the vector
    /// index -- an IVFFlat one only once the table holds at least
    /// [`IVFFLAT_ROWS_PER_LIST`] rows per list, so its centroids are trained
    /// on real data -- and, for hybrid search, the GIN index. Decided from
    /// the database itself (survives restarts, works across replicas), and
    /// built `CONCURRENTLY` so ingests keep inserting meanwhile; an index a
    /// failed concurrent build left invalid is dropped and rebuilt. Returns
    /// whether every index now exists; a failed build is an error (retried
    /// next time). A table without the marker -- an operator's own -- is
    /// never altered (`Ok(true)`). Catalog lookups only when nothing is
    /// missing.
    pub async fn ensure_indexes(&self) -> RagResult<IndexState> {
        self.indexes(false).await
    }

    /// [`Self::ensure_indexes`], also rebuilding every index that differs
    /// from this store's configuration (a vector index built for another
    /// distance metric, index type or parameters) -- which `ensure_indexes`
    /// only reports, so processes with different settings never rebuild it
    /// back and forth. The operator's explicit `kb-reindex`.
    pub async fn reindex(&self) -> RagResult<IndexState> {
        self.indexes(true).await
    }

    async fn indexes(&self, force: bool) -> RagResult<IndexState> {
        let client = self.client().await?;
        let table = self.config.table_name();
        let marked: Option<String> = client
            .query_one(
                "SELECT obj_description(to_regclass($1), 'pg_class')",
                &[&table],
            )
            .await
            .map_err(query_failed)?
            .get(0);
        if marked.as_deref() != Some(OWNED_TABLE_MARKER) {
            return Ok(IndexState::Unmanaged);
        }
        // What needs building, read on the pooled connection: the common
        // case (nothing) never opens a connection of its own.
        let (mut needed, state) = self.pending_indexes(&client, force).await?;
        // Indexes the configuration no longer has (the vector index after a
        // switch to `none`, the GIN index once the store is not hybrid)
        // only cost writes: reported, and dropped by `reindex`. Temporary
        // indexes a cut-off rebuild left are dropped by the next build.
        let stray = self.stray_indexes(&client, false).await?;
        if !stray.leftovers.is_empty() {
            needed = true;
        }
        if !stray.obsolete.is_empty() {
            if force {
                needed = true;
            } else if self
                .outdated_warned
                .first(&format!("obsolete: {}", stray.obsolete.join(", ")))
            {
                tracing::warn!(
                    indexes = ?stray.obsolete,
                    "indexes from an earlier configuration remain (every write still \
                     maintains them, no search uses them); drop them with \
                     `llama-rs rag kb-reindex`"
                );
            }
        }
        drop(client);
        if !needed {
            return Ok(state);
        }
        // The build runs on a connection of its own, never a pooled one: it
        // holds a session-level advisory lock and runs without the statement
        // timeout, and if the build is cancelled or fails that session
        // simply ends -- releasing the lock, dropping the setting -- instead
        // of a pooled connection going back still locked and untimed. Nor
        // can builds starve request traffic of pooled connections. It uses
        // the pool's own settings (credentials, connect timeout, options).
        let (build, connection) = self
            .pg
            .connect(NoTls)
            .await
            .map_err(|e| RagError::ConnectionFailed(format!("{}", e)))?;
        let connection = tokio::spawn(connection);
        let result = self.locked_build(&build, force).await;
        // Dropping the client lets the connection send its Terminate and
        // finish: the session ends cleanly (its lock released) rather than
        // by a cut socket.
        drop(build);
        let _ = connection.await;
        result
    }

    /// Whether any index needs building now (missing or invalid, and for
    /// IVFFlat only with rows enough), and the state if nothing does.
    async fn pending_indexes(
        &self,
        client: &tokio_postgres::Client,
        force: bool,
    ) -> RagResult<(bool, IndexState)> {
        let mut state = IndexState::Complete;
        for index in self.buildable_index_statements(client).await? {
            match self.index_action(client, &index, force).await? {
                IndexAction::Present => {}
                IndexAction::Wait => state = IndexState::Waiting,
                IndexAction::Build { .. } | IndexAction::Rebuild => {
                    return Ok((true, state));
                }
            }
        }
        Ok((false, state))
    }

    /// What `index` needs: nothing, to wait for rows (IVFFlat), or a build
    /// (`replace` when an invalid one must be dropped first).
    async fn index_action(
        &self,
        client: &tokio_postgres::Client,
        index: &IndexStatement,
        force: bool,
    ) -> RagResult<IndexAction> {
        // One round trip: `None`: missing; `Some(false)`: left invalid;
        // valid but not as configured (see `expect`): outdated.
        let row = client
            .query_one(
                "SELECT (SELECT indisvalid FROM pg_index WHERE indexrelid = to_regclass($1)), \
                        pg_get_indexdef(to_regclass($1))",
                &[&index.qualified_name],
            )
            .await
            .map_err(query_failed)?;
        let found: Option<(bool, String)> = row
            .get::<_, Option<bool>>(0)
            .zip(row.get::<_, Option<String>>(1));
        let (valid, outdated) = match &found {
            Some((true, definition)) => {
                let current = index
                    .expect
                    .iter()
                    .all(|group| group.iter().any(|text| definition.contains(text.as_str())));
                if current || !(index.auto_rebuild || force) {
                    if !current
                        && self
                            .outdated_warned
                            .first(&format!("outdated: {}", index.qualified_name))
                    {
                        tracing::warn!(
                            index = %index.qualified_name,
                            "this index was built for another configuration (distance metric, \
                             index type or parameters): searches may not use it; rebuild it \
                             with `llama-rs rag kb-reindex`"
                        );
                    }
                    return Ok(IndexAction::Present);
                }
                (Some(true), true)
            }
            Some((false, _)) => (Some(false), false),
            None => (None, false),
        };
        if let Some(lists) = index.ivfflat_lists {
            let needed = i64::from(lists) * IVFFLAT_ROWS_PER_LIST;
            let table = self.config.table_name();
            let rows: i64 = client
                .query_one(
                    &format!("SELECT count(*) FROM (SELECT 1 FROM {table} LIMIT {needed}) s"),
                    &[],
                )
                .await
                .map_err(query_failed)?
                .get(0);
            if rows < needed {
                return Ok(IndexAction::Wait);
            }
        }
        if outdated {
            return Ok(IndexAction::Rebuild);
        }
        Ok(IndexAction::Build {
            replace: valid == Some(false),
        })
    }

    /// [`Self::ensure_indexes`] on its build connection: one builder per
    /// table across every session (replicas, the CLI), a session-level
    /// advisory lock keyed by the table; whoever does not get it reports
    /// [`IndexState::Busy`] -- so an index another session is still building
    /// CONCURRENTLY (also `indisvalid = false`) is never mistaken for a
    /// failed one and dropped under it.
    async fn locked_build(
        &self,
        client: &tokio_postgres::Client,
        force: bool,
    ) -> RagResult<IndexState> {
        let lock_key = format!("llama-rs index build: {}", self.config.table_name());
        let locked: bool = client
            .query_one("SELECT pg_try_advisory_lock(hashtext($1))", &[&lock_key])
            .await
            .map_err(query_failed)?
            .get(0);
        if !locked {
            return Ok(IndexState::Busy);
        }
        // A build may take longer than any statement timeout (a large
        // table); this connection is the build's alone.
        client
            .batch_execute("SET statement_timeout = 0")
            .await
            .map_err(query_failed)?;
        self.build_missing_indexes(client, force).await
    }

    /// The body of [`Self::ensure_indexes`], under its lock: each missing
    /// index built (an IVFFlat one only with rows enough), each invalid one
    /// -- left by a failed concurrent build, since the lock rules out one in
    /// progress -- dropped and rebuilt. Each index on its own: one that
    /// keeps failing never keeps another from being built (every failure is
    /// reported, after all were tried).
    async fn build_missing_indexes(
        &self,
        client: &tokio_postgres::Client,
        force: bool,
    ) -> RagResult<IndexState> {
        let mut state = IndexState::Complete;
        let mut failures = Vec::new();
        // Leftovers of a rebuild cut off part-way (this lock rules out one
        // in progress) -- the staged copy before the swap, the retired old
        // index after it -- and, for `reindex`, indexes the configuration
        // no longer has. Only the ones that exist: no statement otherwise.
        // Under the build lock no llama-rs build of this table can be
        // running: every temporary index is a leftover, whatever other
        // build (an operator's) runs.
        let stray = self.stray_indexes(client, true).await?;
        let mut drops = stray.leftovers;
        if force {
            drops.extend(stray.obsolete);
        }
        // A temporary name that could not be dropped blocks its index's
        // rebuild (the staging build or the swap would collide with it):
        // that rebuild is skipped, reported, rather than run only to fail.
        let mut blocked = std::collections::HashSet::new();
        for name in drops {
            if let Err(e) = client
                .execute(&format!("DROP INDEX CONCURRENTLY IF EXISTS {name}"), &[])
                .await
            {
                failures.push(format!("{name}: {e}"));
                blocked.insert(name);
            }
        }
        for index in self.buildable_index_statements(client).await? {
            let action = match self.index_action(client, &index, force).await? {
                IndexAction::Present => continue,
                IndexAction::Wait => {
                    state = IndexState::Waiting;
                    continue;
                }
                action => action,
            };
            // Only a rebuild uses the temporary names (the staging build,
            // the swap); a plain build of a missing or invalid index goes
            // ahead whatever leftover could not be dropped.
            if matches!(action, IndexAction::Rebuild)
                && (blocked.contains(&index.staged.0) || blocked.contains(&index.retired.0))
            {
                failures.push(format!(
                    "{}: not rebuilt (a temporary index of an earlier rebuild could not be \
                     dropped)",
                    index.qualified_name
                ));
                continue;
            }
            let built = async {
                match action {
                    IndexAction::Rebuild => {
                        // The replacement built aside first, then the swap
                        // -- both renames in one transaction, so the name
                        // always names a valid index -- then the old one
                        // dropped. Cut off anywhere, what is left is a
                        // temporary index the next check drops.
                        client.execute(&index.rebuild_sql, &[]).await?;
                        let swapped = client
                            .batch_execute(&format!(
                                "BEGIN; ALTER INDEX {} RENAME TO {}; \
                                 ALTER INDEX {} RENAME TO {}; COMMIT",
                                index.qualified_name, index.retired.1, index.staged.0, index.name
                            ))
                            .await;
                        if let Err(e) = swapped {
                            // A failed statement leaves the transaction
                            // open and aborted: rolled back, so this
                            // connection serves the remaining indexes.
                            let _ = client.batch_execute("ROLLBACK").await;
                            return Err(e);
                        }
                        client
                            .execute(
                                &format!("DROP INDEX CONCURRENTLY IF EXISTS {}", index.retired.0),
                                &[],
                            )
                            .await?;
                    }
                    IndexAction::Build { replace } => {
                        if replace {
                            client
                                .execute(
                                    &format!(
                                        "DROP INDEX CONCURRENTLY IF EXISTS {}",
                                        index.qualified_name
                                    ),
                                    &[],
                                )
                                .await?;
                        }
                        client.execute(&index.sql, &[]).await?;
                    }
                    IndexAction::Present | IndexAction::Wait => {}
                }
                Ok::<_, tokio_postgres::Error>(())
            }
            .await;
            if let Err(e) = built {
                failures.push(format!("{}: {e}", index.qualified_name));
            }
        }
        if failures.is_empty() {
            Ok(state)
        } else {
            Err(RagError::QueryFailed(failures.join("; ")))
        }
    }

    /// The indexes on this store's table that its configuration does not
    /// call for: of every index the store ever builds (the vector, source
    /// and GIN indexes, whatever the configuration), those that exist but
    /// are not among the configured ones (`obsolete`), and every temporary
    /// index a cut-off rebuild left (`leftovers`). Outside the build lock
    /// (`under_lock` false), none while an index build runs on the table,
    /// whose temporary index it may be; under it, every temporary index is
    /// a leftover (no llama-rs build can be running). One catalog query.
    async fn stray_indexes(
        &self,
        client: &tokio_postgres::Client,
        under_lock: bool,
    ) -> RagResult<StrayIndexes> {
        let configured: std::collections::HashSet<String> = self
            .index_statements(true)
            .into_iter()
            .map(|index| index.qualified_name)
            .collect();
        let mut names = Vec::new();
        let mut kinds = Vec::new();
        for suffix in ["_embedding_idx", "_source_idx", "_content_tsv_idx"] {
            let (qualified, staged, retired) = self.index_names(suffix);
            if !configured.contains(&qualified) {
                names.push(qualified);
                kinds.push(false);
            }
            for temporary in [staged.0, retired.0] {
                names.push(temporary);
                kinds.push(true);
            }
        }
        let rows = client
            .query(
                "SELECT n.i::int4, \
                        EXISTS (SELECT 1 FROM pg_stat_progress_create_index \
                                WHERE relid = to_regclass($2)) \
                 FROM unnest($1::text[]) WITH ORDINALITY AS n(name, i) \
                 WHERE to_regclass(n.name) IS NOT NULL",
                &[&names, &self.config.table_name()],
            )
            .await
            .map_err(query_failed)?;
        let mut stray = StrayIndexes::default();
        for row in rows {
            let building: bool = row.get(1);
            let Some(at) = usize::try_from(row.get::<_, i32>(0) - 1).ok() else {
                continue;
            };
            let (Some(name), Some(&temporary)) = (names.get(at), kinds.get(at)) else {
                continue;
            };
            if temporary {
                // Outside the build lock, a temporary index while some build
                // runs may be that build's; under it, none of ours can be.
                if under_lock || !building {
                    stray.leftovers.push(name.clone());
                }
            } else {
                stray.obsolete.push(name.clone());
            }
        }
        Ok(stray)
    }

    /// An index's names for `suffix` (`_embedding_idx`, ...): qualified,
    /// then its staging and retired temporary names (qualified, bare) --
    /// short and hashed from the qualified name, so they never lengthen an
    /// identifier or collide with a knowledge base's relations.
    fn index_names(&self, suffix: &str) -> (String, (String, String), (String, String)) {
        let table = self.config.table_name();
        let (schema, bare) = match table.rsplit_once('.') {
            Some((schema, bare)) => (Some(schema), bare),
            None => (None, table),
        };
        let qualify = |name: &str| match schema {
            Some(schema) => format!("{schema}.{name}"),
            None => name.to_string(),
        };
        let qualified = qualify(&format!("{bare}{suffix}"));
        let hash = fnv1a(qualified.as_bytes());
        let staged = format!("llama_rs_n_{hash:016x}");
        let retired = format!("llama_rs_o_{hash:016x}");
        (
            qualified,
            (qualify(&staged), staged),
            (qualify(&retired), retired),
        )
    }

    /// Whether this store's table exists (a catalog lookup, no DDL).
    pub async fn table_exists(&self) -> RagResult<bool> {
        let client = self.client().await?;
        Self::relation_exists(&client, self.config.table_name()).await
    }

    /// The table's index statements -- the vector index (unless the index
    /// type is `none`) and, for hybrid search, the GIN index -- the one
    /// source for [`Self::create_index`] and [`Self::ensure_indexes`]. Index
    /// names are unqualified (Postgres puts an index in its table's schema
    /// and refuses a schema on the name); the qualified name is for lookups.
    /// [`Self::index_statements`] (concurrent) that can be built on this
    /// table: without the keyword column (a table created as semantic, see
    /// [`has_keyword_column`]) the GIN index is left out instead of failing
    /// every check; [`Self::ensure_table`] warns about it once.
    async fn buildable_index_statements(
        &self,
        client: &tokio_postgres::Client,
    ) -> RagResult<Vec<IndexStatement>> {
        let mut statements = self.index_statements(true);
        if statements.iter().any(|index| index.keyword)
            && !has_keyword_column(client, self.config.table_name()).await?
        {
            statements.retain(|index| !index.keyword);
        }
        Ok(statements)
    }

    fn index_statements(&self, concurrently: bool) -> Vec<IndexStatement> {
        let table = self.config.table_name();
        // The bare table name: an index takes its table's schema (see
        // `index_names` for the qualified names).
        let bare = table.rsplit_once('.').map_or(table, |(_, bare)| bare);
        let how = if concurrently {
            "CONCURRENTLY IF NOT EXISTS"
        } else {
            "IF NOT EXISTS"
        };
        let mut statements = Vec::new();
        // One index: its name, the definition after the name, and what the
        // rendered definition must contain to be it as configured.
        let mut add = |name: String,
                       definition: String,
                       expect: Vec<Vec<String>>,
                       (keyword, auto_rebuild): (bool, bool),
                       ivfflat_lists: Option<u16>| {
            let suffix = name.strip_prefix(bare).unwrap_or(&name).to_string();
            let (qualified_name, staged, retired) = self.index_names(&suffix);
            statements.push(IndexStatement {
                sql: format!("CREATE INDEX {how} {name} {definition}"),
                rebuild_sql: format!("CREATE INDEX CONCURRENTLY {} {definition}", staged.1),
                staged,
                retired,
                qualified_name,
                keyword,
                ivfflat_lists,
                expect,
                auto_rebuild,
                name,
            });
        };
        let index_type = self.config.index_type();
        let ops = self.config.distance_metric().index_ops();
        let (method, ops_class, with_clause) = index_type.index_sql(ops);
        if !method.is_empty() {
            // `pg_get_indexdef` omits an operator class only when it is the
            // access method's default (IVFFlat's `vector_l2_ops`; HNSW has
            // none) and quotes option values (`m='16'`): the L2 column is
            // accepted either way.
            let mut column = vec![format!("USING {method} (embedding {ops_class})")];
            if ops_class == "vector_l2_ops" {
                column.push(format!("USING {method} (embedding)"));
            }
            let mut expect = vec![column];
            let lists = match index_type {
                super::IndexType::Hnsw { m, ef_construction } => {
                    expect.push(vec![format!("m='{m}'")]);
                    expect.push(vec![format!("ef_construction='{ef_construction}'")]);
                    None
                }
                super::IndexType::IvfFlat { lists } => {
                    expect.push(vec![format!("lists='{lists}'")]);
                    Some(lists)
                }
                super::IndexType::None => None,
            };
            add(
                format!("{bare}_embedding_idx"),
                format!("ON {table} USING {method} (embedding {ops_class}) {with_clause}"),
                expect,
                // Configuration-dependent: reported, rebuilt by `reindex`.
                (false, false),
                lists,
            );
        }
        // The source key, which re-ingesting a document deletes by
        // (`replace_source`): without it every ingest scans the table.
        // `text_pattern_ops`: byte-order, so it serves the prefix range of
        // `sources_with_prefix` (whatever the database's collation) as well
        // as the equality a replacement deletes by; the default-opclass
        // index of earlier versions is rebuilt.
        add(
            format!("{bare}_source_idx"),
            format!("ON {table} ((metadata->>'source') text_pattern_ops)"),
            vec![vec!["text_pattern_ops".to_string()]],
            (false, true),
            None,
        );
        if self.config.search_type() == super::SearchType::Hybrid {
            add(
                format!("{bare}_content_tsv_idx"),
                format!("ON {table} USING gin (content_tsv)"),
                vec![vec!["USING gin (content_tsv)".to_string()]],
                (true, true),
                None,
            );
        }
        statements
    }

    /// The same database through this store's connection pool, for another
    /// table configuration (another knowledge base's table): no new pool,
    /// connection or extension probe. `config` must name the same database.
    pub fn for_table_config(&self, config: RagConfig) -> Self {
        Self {
            pool: self.pool.clone(),
            config: std::sync::Arc::new(config),
            pg: std::sync::Arc::clone(&self.pg),
            iterative_scans: self.iterative_scans,
            keyword_column: Default::default(),
            source_locks: self.source_locks.clone(),
            outdated_warned: Default::default(),
        }
    }

    /// Whether this store can run a hybrid search: a hybrid store whose
    /// table has the keyword column (one created as semantic does not, see
    /// [`has_keyword_column`]). One catalog lookup, then the answer kept.
    pub async fn supports_keyword_search(&self) -> RagResult<bool> {
        use std::sync::atomic::Ordering;
        if self.config.search_type() != super::SearchType::Hybrid {
            return Ok(false);
        }
        match self.keyword_column.load(Ordering::Relaxed) {
            KEYWORD_PRESENT => return Ok(true),
            KEYWORD_ABSENT => return Ok(false),
            _ => {}
        }
        let client = self.client().await?;
        let present = has_keyword_column(&client, self.config.table_name()).await?;
        let known = if present {
            KEYWORD_PRESENT
        } else {
            KEYWORD_ABSENT
        };
        self.keyword_column.store(known, Ordering::Relaxed);
        Ok(present)
    }

    /// Make the rest of `tx` scan exactly: index scans off, sequential
    /// scans on -- both stated, since with sequential scans also disabled
    /// (an operator's setting) the planner would still pick the disabled
    /// index scan as the cheaper of two.
    async fn exact_scan(tx: &deadpool_postgres::Transaction<'_>) -> RagResult<()> {
        tx.execute(
            "SELECT set_config('enable_indexscan', 'off', true), \
                    set_config('enable_seqscan', 'on', true)",
            &[],
        )
        .await
        .map_err(query_failed)?;
        Ok(())
    }

    /// The index-scan settings one search needs, applied to its own
    /// transaction (`set_config(.., true)`, so a pooled connection goes back
    /// unchanged). Without them an index scan yields a fixed number of
    /// candidates (HNSW's `ef_search` is 40 by default; IVFFlat probes one
    /// list) and a metadata filter runs on those alone: a limit above the
    /// candidate count, or a selective filter, silently returns fewer rows
    /// than exist. HNSW's candidate list is made at least the limit (up to
    /// its largest), and a filtered HNSW search -- or one asking for more
    /// than the largest list -- uses strict-order iterative scans (pgvector
    /// 0.8+), which continue until enough rows pass, or without them the
    /// largest candidate list. (A filtered IVFFlat search, or a store with no
    /// index, runs exactly instead.) Any search still short is rerun exactly
    /// by the caller.
    async fn apply_scan_settings(
        &self,
        tx: &deadpool_postgres::Transaction<'_>,
        limit: usize,
        filtered: bool,
    ) -> RagResult<()> {
        // Iterative scans help a metadata filter, and a limit beyond the
        // largest candidate list (a hybrid search's oversampled vector
        // leg); otherwise a candidate list of at least the limit is all a
        // scan needs (the threshold is applied after it, see
        // `search_vector_inner`).
        let iterative = (filtered || limit > MAX_EF_SEARCH) && self.iterative_scans;
        // Both methods' candidate settings are stated whatever index is
        // configured: the table's index may still be one built for another
        // configuration (reported, until `kb-reindex`), and it must not
        // fall back to pgvector's defaults (40 HNSW candidates, one IVFFlat
        // list) meanwhile. IVFFlat's probes: the usual starting point, the
        // square root of the lists (the configured ones, else 100). A
        // filtered IVFFlat search runs exactly instead (see
        // `search_vector_inner`; its only iterative mode is relaxed-order,
        // whose rows a `LIMIT` would cut).
        if matches!(self.config.index_type(), super::IndexType::None) {
            return Ok(());
        }
        let ef = if filtered && !iterative {
            MAX_EF_SEARCH
        } else {
            limit.clamp(40, MAX_EF_SEARCH)
        };
        let lists = match self.config.index_type() {
            super::IndexType::IvfFlat { lists } => usize::from(lists.max(1)),
            _ => 100,
        };
        let probes = ((lists as f64).sqrt().ceil() as usize).max(1);
        let mut settings = vec![
            ("hnsw.ef_search", ef.to_string()),
            ("ivfflat.probes", probes.to_string()),
        ];
        if iterative && matches!(self.config.index_type(), super::IndexType::Hnsw { .. }) {
            settings.push(("hnsw.iterative_scan", "strict_order".into()));
        }
        let (names, values): (Vec<&str>, Vec<String>) = settings.into_iter().unzip();
        // All of them in one round trip.
        let calls: Vec<String> = (0..names.len())
            .map(|i| format!("set_config(${}, ${}, true)", 2 * i + 1, 2 * i + 2))
            .collect();
        let sql = format!("SELECT {}", calls.join(", "));
        let mut params: Vec<&(dyn tokio_postgres::types::ToSql + Sync)> = Vec::new();
        for (name, value) in names.iter().zip(&values) {
            params.push(name);
            params.push(value);
        }
        tx.execute(sql.as_str(), &params)
            .await
            .map_err(query_failed)?;
        Ok(())
    }

    /// Recreate the vector (and optional GIN) indexes.
    ///
    /// This is useful after a large bulk insert where you want to drop
    /// and rebuild the index for optimal search performance.
    pub async fn create_index(&self) -> RagResult<()> {
        let client = self.client().await?;
        self.create_index_inner(&client).await
    }

    /// Shared helper that creates vector and GIN indexes using an
    /// already-acquired pool client.
    async fn create_index_inner(&self, client: &deadpool_postgres::Object) -> RagResult<()> {
        // Index creation may fail legitimately (e.g. IVFFlat on an empty
        // table), so don't propagate the error -- but warn so silent
        // seq-scan degradation is visible.
        for index in self.index_statements(false) {
            if let Err(e) = client.execute(&index.sql, &[]).await {
                tracing::warn!(
                    index = %index.qualified_name,
                    error = %e,
                    "failed to create an index; searches will fall back to a sequential scan"
                );
            }
        }
        Ok(())
    }

    /// Set the HNSW `ef_search` parameter for the current connection,
    /// controlling the trade-off between search quality and speed.
    ///
    /// Higher values yield more accurate results at the cost of latency.
    /// This is a session-level setting and does not persist across connections.
    pub async fn set_hnsw_ef_search(&self, ef_search: u16) -> RagResult<()> {
        let client = self.client().await?;

        let query = format!("SET hnsw.ef_search = {}", ef_search);
        client.execute(&query, &[]).await.map_err(query_failed)?;

        Ok(())
    }

    /// Insert a document with its embedding
    pub async fn insert(&self, doc: NewDocument) -> RagResult<i64> {
        if doc.embedding.len() != self.config.embedding_dim() {
            return Err(RagError::DimensionMismatch {
                expected: self.config.embedding_dim(),
                actual: doc.embedding.len(),
            });
        }

        let client = self.client().await?;

        let embedding = Vector::from(doc.embedding);

        let query = format!(
            "INSERT INTO {} (content, embedding, metadata) VALUES ($1, $2, $3) RETURNING id",
            self.config.table_name()
        );

        let row = client
            .query_one(&query, &[&doc.content, &embedding, &doc.metadata])
            .await
            .map_err(query_failed)?;

        Ok(row.get(0))
    }

    /// Insert or update a document.
    ///
    /// When `id` is `Some` and a row with that ID already exists, the
    /// content, embedding, and metadata columns are updated. When `id` is
    /// `None` a new row is inserted. In both cases the row ID is returned.
    pub async fn upsert(&self, id: Option<i64>, doc: NewDocument) -> RagResult<i64> {
        if doc.embedding.len() != self.config.embedding_dim() {
            return Err(RagError::DimensionMismatch {
                expected: self.config.embedding_dim(),
                actual: doc.embedding.len(),
            });
        }

        let client = self.client().await?;

        let embedding = Vector::from(doc.embedding);

        if let Some(id) = id {
            let query = format!(
                r#"INSERT INTO {} (id, content, embedding, metadata)
                   VALUES ($1, $2, $3, $4)
                   ON CONFLICT (id) DO UPDATE
                   SET content = EXCLUDED.content,
                       embedding = EXCLUDED.embedding,
                       metadata = EXCLUDED.metadata
                   RETURNING id"#,
                self.config.table_name()
            );
            let row = client
                .query_one(&query, &[&id, &doc.content, &embedding, &doc.metadata])
                .await
                .map_err(query_failed)?;
            Ok(row.get(0))
        } else {
            let query = format!(
                "INSERT INTO {} (content, embedding, metadata) VALUES ($1, $2, $3) RETURNING id",
                self.config.table_name()
            );
            let row = client
                .query_one(&query, &[&doc.content, &embedding, &doc.metadata])
                .await
                .map_err(query_failed)?;
            Ok(row.get(0))
        }
    }

    /// Insert multiple documents in a batch using transactions.
    ///
    /// All embedding dimensions are validated upfront before any database
    /// work begins. Documents are then processed in batches of 100 inside
    /// transactions, each batch's inserts pipelined on one connection.
    pub async fn insert_batch(&self, docs: Vec<NewDocument>) -> RagResult<Vec<i64>> {
        self.check_dimensions(&docs)?;
        const BATCH_SIZE: usize = 100;
        let mut ids = Vec::with_capacity(docs.len());
        let mut pending = docs.into_iter().peekable();
        while pending.peek().is_some() {
            let batch: Vec<NewDocument> = pending.by_ref().take(BATCH_SIZE).collect();
            let mut client = self.client().await?;
            let tx = client
                .transaction()
                .await
                .map_err(|e| RagError::QueryFailed(format!("begin transaction: {}", e)))?;
            ids.extend(self.insert_in(&tx, batch).await?);
            tx.commit()
                .await
                .map_err(|e| RagError::QueryFailed(format!("commit: {}", e)))?;
        }
        Ok(ids)
    }

    /// Replace every chunk of one source (`metadata.source`) from one
    /// `origin` (`metadata.origin`: a file, or a client's document -- two
    /// namespaces, so a client's document never replaces a file's chunks)
    /// with `docs`, in one transaction: re-ingesting a document leaves only
    /// its new chunks (never the old version beside the new, or a
    /// half-replaced mix), and an empty `docs` removes the source. A file
    /// re-ingest (the operator's) also replaces rows of its source that
    /// carry no origin at all -- loaded by another pipeline, or before
    /// origins were recorded -- which would otherwise stay beside the new
    /// copy forever; a client's document never touches those.
    ///
    /// Two replacements of one source (two clients, replicas, the CLI) run
    /// one after the other under a transaction-scoped advisory lock on the
    /// table, origin and source -- without it each would delete only what
    /// it could see and both new versions would stay. Returns the new ids.
    pub async fn replace_source(
        &self,
        source: &str,
        origin: &str,
        docs: Vec<NewDocument>,
    ) -> RagResult<Vec<i64>> {
        self.check_dimensions(&docs)?;
        Ok(self
            .locked_replace(source, origin, Scope::for_origin(origin), docs)
            .await?
            .1)
    }

    /// Remove every chunk of one source from one `origin` (a file's also
    /// takes its origin-less rows, as [`Self::replace_source`]), under the
    /// same lock as a replacement -- so a removal and a concurrent
    /// re-ingest of the source never interleave. Returns how many chunks
    /// were removed.
    pub async fn remove_source(&self, source: &str, origin: &str) -> RagResult<u64> {
        Ok(self
            .locked_replace(source, origin, Scope::for_origin(origin), Vec::new())
            .await?
            .0)
    }

    /// Remove many sources of one `origin` -- a directory's files -- in
    /// batches: one transaction per [`REMOVE_BATCH`] sources, each source
    /// still under its re-ingest lock (tried in sorted order within the
    /// transaction; a source another ingest holds is removed afterwards,
    /// alone, waiting for it as [`Self::remove_source`] does). `strict`
    /// removes only rows of exactly that origin (a prune: never another
    /// loader's origin-less rows); otherwise a file's origin-less rows go
    /// too, as in [`Self::remove_source`]. Returns how many chunks were
    /// removed; on a failure, the error says how many were already.
    pub async fn remove_sources(
        &self,
        mut sources: Vec<String>,
        origin: &str,
        strict: bool,
    ) -> RagResult<u64> {
        sources.sort_unstable();
        sources.dedup();
        let scope = if strict {
            Scope::Only
        } else {
            Scope::for_origin(origin)
        };
        let table = self.config.table_name();
        let delete = scope.delete_any(table);
        let mut removed = 0u64;
        let mut busy = Vec::new();
        let partial = |removed: u64, e: RagError| {
            RagError::QueryFailed(format!("{e} (after removing {removed} chunks)"))
        };
        for batch in sources.chunks(REMOVE_BATCH) {
            // A source an in-process re-ingest holds or is queued for is
            // left to the fair queue (removed afterwards, alone); the rest
            // are held in-process for the transaction, then tried in the
            // database.
            let mut held = Vec::new();
            let mut candidates: Vec<&String> = Vec::new();
            let mut keys: Vec<String> = Vec::new();
            for source in batch {
                let key = source_lock_key(table, origin, source);
                match self.source_locks.lock_for(&key).try_lock_owned() {
                    Ok(guard) => {
                        held.push(guard);
                        candidates.push(source);
                        keys.push(key);
                    }
                    Err(_) => busy.push(source.clone()),
                }
            }
            let outcome = async {
                let mut client = self.client().await?;
                let tx = client
                    .build_transaction()
                    .isolation_level(tokio_postgres::IsolationLevel::ReadCommitted)
                    .start()
                    .await
                    .map_err(query_failed)?;
                // The locks this transaction got, as 1-based indexes into
                // `candidates`.
                let locked: std::collections::HashSet<usize> = tx
                    .query(
                        "SELECT i::int4 FROM unnest($1::text[]) WITH ORDINALITY AS k(key, i) \
                         WHERE pg_try_advisory_xact_lock(hashtext(key))",
                        &[&keys],
                    )
                    .await
                    .map_err(query_failed)?
                    .iter()
                    .filter_map(|row| usize::try_from(row.get::<_, i32>(0)).ok())
                    .collect();
                let (taken, not_taken): (Vec<_>, Vec<_>) = candidates
                    .iter()
                    .enumerate()
                    .partition(|(at, _)| locked.contains(&(at + 1)));
                let taken: Vec<&str> = taken.iter().map(|(_, source)| source.as_str()).collect();
                let count = tx
                    .execute(&delete, &[&taken, &origin])
                    .await
                    .map_err(query_failed)?;
                tx.commit().await.map_err(query_failed)?;
                let not_taken: Vec<String> = not_taken
                    .into_iter()
                    .map(|(_, source)| (*source).clone())
                    .collect();
                Ok::<_, RagError>((count, not_taken))
            }
            .await;
            drop(held);
            match outcome {
                Ok((count, not_taken)) => {
                    removed += count;
                    busy.extend(not_taken);
                }
                Err(e) => return Err(partial(removed, e)),
            }
        }
        for source in busy {
            match self
                .locked_replace(&source, origin, scope, Vec::new())
                .await
            {
                Ok((count, _)) => removed += count,
                Err(e) => return Err(partial(removed, e)),
            }
        }
        Ok(removed)
    }

    /// The sources stored under `prefix` (a directory's files), from the
    /// file origin or none. `prefix` ends in an ASCII path separator: the
    /// lookup is the byte range `[prefix, prefix with that byte + 1)`, which
    /// the source index (`text_pattern_ops`) serves -- a `LIKE` would scan
    /// the table under any collation but C.
    pub async fn sources_with_prefix(&self, prefix: &str) -> RagResult<Vec<String>> {
        self.prefixed_sources(prefix, Scope::OrNone).await
    }

    /// As [`Self::sources_with_prefix`], file origin only (never another
    /// loader's origin-less rows).
    pub async fn file_sources_with_prefix(&self, prefix: &str) -> RagResult<Vec<String>> {
        self.prefixed_sources(prefix, Scope::Only).await
    }

    async fn prefixed_sources(&self, prefix: &str, scope: Scope) -> RagResult<Vec<String>> {
        let origin_condition = scope.origin_condition(3);
        let Some(last) = prefix.chars().last().filter(char::is_ascii) else {
            return Err(RagError::Unsupported(format!(
                "a source prefix must end in an ASCII separator: {prefix:?}"
            )));
        };
        let upper = format!(
            "{}{}",
            &prefix[..prefix.len() - 1],
            char::from(last as u8 + 1)
        );
        let client = self.client().await?;
        let rows = client
            .query(
                &format!(
                    "SELECT DISTINCT metadata->>'source' FROM {} \
                     WHERE (metadata->>'source') ~>=~ $1 AND (metadata->>'source') ~<~ $2 \
                     AND {origin_condition}",
                    self.config.table_name()
                ),
                &[&prefix, &upper, &ORIGIN_FILE],
            )
            .await
            .map_err(query_failed)?;
        Ok(rows.iter().filter_map(|row| row.get(0)).collect())
    }

    /// Delete one source's rows of `origin` and insert `docs`, in the
    /// transaction that holds the source's advisory lock: how many rows
    /// were deleted, and the new ids.
    ///
    /// Waiting for the lock: replacements in this process queue on an
    /// in-process lock per source, in arrival order (`tokio::sync::Mutex`
    /// is fair), so none is starved and none holds a pooled connection
    /// while it waits. Only the one at the head contends for the database
    /// lock, against other processes (replicas, the CLI): it tries it, and
    /// when another process holds it, ends its transaction, gives the
    /// connection back and tries again shortly (backing off to 500 ms),
    /// for up to [`REPLACE_LOCK_WAIT`].
    async fn locked_replace(
        &self,
        source: &str,
        origin: &str,
        scope: Scope,
        docs: Vec<NewDocument>,
    ) -> RagResult<(u64, Vec<i64>)> {
        let table = self.config.table_name();
        let lock_key = source_lock_key(table, origin, source);
        // One deadline for the whole wait -- the in-process queue and the
        // database lock together -- so a request queued behind others never
        // waits more than REPLACE_LOCK_WAIT in all.
        let started = std::time::Instant::now();
        let local = self.source_locks.lock_for(&lock_key);
        let Ok(_queued) = tokio::time::timeout(REPLACE_LOCK_WAIT, local.lock()).await else {
            return Err(RagError::QueryFailed(format!(
                "other ingests of source {source:?} kept it busy for over {}s",
                REPLACE_LOCK_WAIT.as_secs()
            )));
        };
        let delete = scope.delete_one(table);
        let mut pause = std::time::Duration::from_millis(20);
        let mut docs = Some(docs);
        loop {
            let mut client = self.client().await?;
            // READ COMMITTED stated, not inherited: the DELETE after the
            // lock must see a replacement committed just before, which a
            // snapshot taken earlier (REPEATABLE READ, an operator's
            // default) would not -- leaving both versions.
            let tx = client
                .build_transaction()
                .isolation_level(tokio_postgres::IsolationLevel::ReadCommitted)
                .start()
                .await
                .map_err(query_failed)?;
            let locked: bool = tx
                .query_one(
                    "SELECT pg_try_advisory_xact_lock(hashtext($1))",
                    &[&lock_key],
                )
                .await
                .map_err(query_failed)?
                .get(0);
            if locked {
                // The work runs in the transaction that holds the lock.
                let deleted = tx
                    .execute(&delete, &[&source, &origin])
                    .await
                    .map_err(query_failed)?;
                let ids = self.insert_in(&tx, docs.take().unwrap_or_default()).await?;
                tx.commit().await.map_err(query_failed)?;
                return Ok((deleted, ids));
            }
            tx.rollback().await.map_err(query_failed)?;
            drop(client);
            if started.elapsed() > REPLACE_LOCK_WAIT {
                return Err(RagError::QueryFailed(format!(
                    "another process's ingest of source {source:?} held its lock for over {}s",
                    REPLACE_LOCK_WAIT.as_secs()
                )));
            }
            tokio::time::sleep(pause).await;
            pause = (pause * 2).min(std::time::Duration::from_millis(500));
        }
    }

    /// Every document's embedding is the table's dimension.
    fn check_dimensions(&self, docs: &[NewDocument]) -> RagResult<()> {
        match docs
            .iter()
            .find(|doc| doc.embedding.len() != self.config.embedding_dim())
        {
            Some(doc) => Err(RagError::DimensionMismatch {
                expected: self.config.embedding_dim(),
                actual: doc.embedding.len(),
            }),
            None => Ok(()),
        }
    }

    /// Insert `docs` inside `tx`, the statement prepared once and every
    /// insert pipelined on the one connection (sent together, not a round
    /// trip each); their ids, in order. The documents are consumed: each
    /// embedding moves into its pgvector value, never copied. The one
    /// insert both [`Self::insert_batch`] and [`Self::replace_source`] run.
    async fn insert_in(
        &self,
        tx: &deadpool_postgres::Transaction<'_>,
        docs: Vec<NewDocument>,
    ) -> RagResult<Vec<i64>> {
        let stmt = tx
            .prepare(&format!(
                "INSERT INTO {} (content, embedding, metadata) VALUES ($1, $2, $3) RETURNING id",
                self.config.table_name()
            ))
            .await
            .map_err(|e| RagError::QueryFailed(format!("prepare: {}", e)))?;
        let rows: Vec<(String, Vector, Option<serde_json::Value>)> = docs
            .into_iter()
            .map(|doc| (doc.content, Vector::from(doc.embedding), doc.metadata))
            .collect();
        use tokio_postgres::types::ToSql;
        let params: Vec<[&(dyn ToSql + Sync); 3]> = rows
            .iter()
            .map(|(content, embedding, metadata)| {
                [
                    content as &(dyn ToSql + Sync),
                    embedding as &(dyn ToSql + Sync),
                    metadata as &(dyn ToSql + Sync),
                ]
            })
            .collect();
        let inserted = futures::future::try_join_all(
            params
                .iter()
                .map(|row_params| tx.query_one(&stmt, row_params)),
        )
        .await
        .map_err(query_failed)?;
        Ok(inserted.iter().map(|row| row.get::<_, i64>(0)).collect())
    }

    /// Search for similar documents using vector similarity
    pub async fn search(
        &self,
        query_embedding: &[f32],
        limit: Option<usize>,
    ) -> RagResult<Vec<Document>> {
        self.search_with_filter(query_embedding, limit, None).await
    }

    /// Search for similar documents with metadata filtering
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use llama_rs::rag::{RagStore, MetadataFilter};
    ///
    /// // Search with a simple filter
    /// let filter = MetadataFilter::eq("type", "documentation");
    /// let results = store.search_with_filter(&embedding, Some(10), Some(filter)).await?;
    ///
    /// // Search with multiple filters
    /// let filter = MetadataFilter::and(vec![
    ///     MetadataFilter::eq("source", "docs"),
    ///     MetadataFilter::gte("version", 2),
    /// ]);
    /// let results = store.search_with_filter(&embedding, Some(5), Some(filter)).await?;
    /// ```
    pub async fn search_with_filter(
        &self,
        query_embedding: &[f32],
        limit: Option<usize>,
        filter: Option<MetadataFilter>,
    ) -> RagResult<Vec<Document>> {
        self.search_vector_inner(query_embedding, limit, filter, self.config.min_similarity())
            .await
    }

    /// As [`Self::search_with_filter`], with the caller's similarity floor
    /// in place of the store's `search.min_similarity` -- so a retrieval's
    /// own `min_score` can widen the results as well as narrow them.
    pub async fn search_with_threshold(
        &self,
        query_embedding: &[f32],
        limit: Option<usize>,
        filter: Option<MetadataFilter>,
        min_similarity: f32,
    ) -> RagResult<Vec<Document>> {
        self.search_vector_inner(query_embedding, limit, filter, min_similarity)
            .await
    }

    /// Core vector-similarity search implementation.
    async fn search_vector_inner(
        &self,
        query_embedding: &[f32],
        limit: Option<usize>,
        filter: Option<MetadataFilter>,
        min_similarity: f32,
    ) -> RagResult<Vec<Document>> {
        if query_embedding.len() != self.config.embedding_dim() {
            return Err(RagError::DimensionMismatch {
                expected: self.config.embedding_dim(),
                actual: query_embedding.len(),
            });
        }

        let mut client = self.client().await?;

        let embedding = Vector::from(query_embedding.to_vec());
        let limit_rows = limit.unwrap_or(self.config.max_results());
        let filtered = filter.is_some();
        let limit = i64::try_from(limit_rows).unwrap_or(i64::MAX);
        let operator = self.config.distance_metric().operator();

        // For cosine distance, convert to similarity (1 - distance)
        let score_expr = match self.config.distance_metric() {
            super::DistanceMetric::Cosine => format!("1 - (embedding {} $1)", operator),
            super::DistanceMetric::L2 => format!("1 / (1 + (embedding {} $1))", operator),
            super::DistanceMetric::InnerProduct => format!("-(embedding {} $1)", operator),
        };

        // The metadata filter is the only WHERE clause. The similarity
        // threshold is applied to the nearest `limit` rows afterwards, in
        // Rust: every score falls as the distance grows, so that is the
        // same set as thresholding first -- but an index scan never runs on
        // looking for rows that pass a threshold few rows reach.
        let (filter_clause, filter_params) = if let Some(f) = filter {
            let (sql, params) = f.to_sql(2)?; // Start after $1 (embedding), $2 (limit)
            (format!("WHERE {}", sql), params)
        } else {
            (String::new(), Vec::new())
        };

        let query = format!(
            r#"
            SELECT id, content, metadata, ({})::float4 as score
            FROM {}
            {}
            ORDER BY embedding {} $1
            LIMIT $2
            "#,
            score_expr,
            self.config.table_name(),
            filter_clause,
            operator
        );

        // Build params dynamically
        use tokio_postgres::types::ToSql;
        let mut params: Vec<&(dyn ToSql + Sync)> = vec![&embedding, &limit];
        let filter_param_refs: Vec<&str> = filter_params.iter().map(|s| s.as_str()).collect();
        for p in &filter_param_refs {
            params.push(p);
        }

        // The scan settings and the query in one transaction, so the
        // settings end with it.
        //
        // Exact from the start (the index off for this query) when an index
        // pass would only be a slower full scan or could not be trusted: no
        // index configured (an operator's own may exist with options we do
        // not know), or a filtered IVFFlat search -- probing every list is
        // a full scan anyway, and the lists the table's index was built
        // with need not be the configured ones.
        let exact_first = match self.config.index_type() {
            super::IndexType::None => true,
            super::IndexType::IvfFlat { .. } => filtered,
            super::IndexType::Hnsw { .. } => false,
        };
        let tx = client.transaction().await.map_err(query_failed)?;
        let rows = if exact_first {
            Self::exact_scan(&tx).await?;
            tx.query(&query, &params).await.map_err(query_failed)?
        } else {
            self.apply_scan_settings(&tx, limit_rows, filtered).await?;
            let rows = tx.query(&query, &params).await.map_err(query_failed)?;
            // An approximate index scan can come back short: under a
            // selective metadata filter its candidates are the nearest
            // vectors and few or none may match (iterative scans narrow
            // this, but do not close it), and its candidate list (IVFFlat's
            // probed lists, HNSW's capped `ef_search`, an index built with
            // other options than configured) can hold fewer rows than a
            // large limit. Fewer rows than asked for: run again exactly, so
            // it returns every row there is, nearest first. (A table smaller
            // than the limit always takes the rerun, which on a table that
            // small is cheap.)
            if rows.len() < limit_rows {
                Self::exact_scan(&tx).await?;
                tx.query(&query, &params).await.map_err(query_failed)?
            } else {
                rows
            }
        };
        tx.commit().await.map_err(query_failed)?;

        let mut docs: Vec<Document> = rows
            .iter()
            .map(|row| Document {
                id: row.get(0),
                content: row.get(1),
                metadata: row.get(2),
                score: Some(row.get(3)),
            })
            .filter(|doc| doc.score.is_some_and(|score| score >= min_similarity))
            .collect();
        // Best first, whatever order the scan produced (an exact rerun's
        // or an index scan's). Every score expression grows as the
        // distance shrinks.
        docs.sort_by(|a, b| {
            b.score
                .unwrap_or(f32::NEG_INFINITY)
                .total_cmp(&a.score.unwrap_or(f32::NEG_INFINITY))
        });

        Ok(docs)
    }

    /// Perform a keyword-only search using PostgreSQL full-text search.
    ///
    /// Returns `(id, ts_rank_score)` pairs ordered by relevance.
    /// Requires `search_type = "hybrid"` in the config so that the
    /// `content_tsv` generated column exists.
    pub async fn search_keyword(
        &self,
        query_text: &str,
        limit: usize,
        filter: Option<MetadataFilter>,
    ) -> RagResult<Vec<(i64, f32)>> {
        let client = self.client().await?;

        let lang = self.config.text_search_language();

        let (filter_clause, filter_params) = if let Some(f) = filter {
            let (sql, params) = f.to_sql(2)?; // $1 = query_text, $2 = limit
            (format!(" AND {}", sql), params)
        } else {
            (String::new(), Vec::new())
        };

        let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);

        let query = format!(
            r#"
            SELECT id, ts_rank(content_tsv, plainto_tsquery('{lang}', $1)) as rank
            FROM {table}
            WHERE content_tsv @@ plainto_tsquery('{lang}', $1){filter}
            ORDER BY rank DESC
            LIMIT $2
            "#,
            lang = lang,
            table = self.config.table_name(),
            filter = filter_clause,
        );

        use tokio_postgres::types::ToSql;
        let mut params: Vec<&(dyn ToSql + Sync)> = vec![&query_text, &limit_i64];
        let filter_param_refs: Vec<&str> = filter_params.iter().map(|s| s.as_str()).collect();
        for p in &filter_param_refs {
            params.push(p);
        }

        let rows = client.query(&query, &params).await.map_err(|e| {
            // A table created for semantic search has no keyword column: a
            // hybrid search on it is a request this store cannot serve.
            if e.code() == Some(&tokio_postgres::error::SqlState::UNDEFINED_COLUMN) {
                RagError::Unsupported(NO_KEYWORD_COLUMN.into())
            } else {
                query_failed(e)
            }
        })?;

        let results = rows
            .iter()
            .map(|row| {
                let id: i64 = row.get(0);
                let score: f32 = row.get(1);
                (id, score)
            })
            .collect();

        Ok(results)
    }

    /// Perform a hybrid search combining vector similarity and keyword
    /// relevance via Reciprocal Rank Fusion (RRF).
    ///
    /// Both the vector and keyword searches are run, then their results
    /// are merged using [`rrf_fuse`] and the final documents are returned
    /// sorted by the fused score.
    pub async fn search_hybrid(
        &self,
        query_embedding: &[f32],
        query_text: &str,
        limit: Option<usize>,
        filter: Option<MetadataFilter>,
    ) -> RagResult<Vec<Document>> {
        self.search_hybrid_with_threshold(
            query_embedding,
            query_text,
            limit,
            filter,
            self.config.min_similarity(),
        )
        .await
    }

    /// As [`Self::search_hybrid`], with the caller's similarity floor for
    /// the vector leg in place of the store's `search.min_similarity` --
    /// so a retrieval's own `min_score` sets which vector candidates enter
    /// the fusion, as it does for a semantic search (the fused scores
    /// themselves are never thresholded).
    pub async fn search_hybrid_with_threshold(
        &self,
        query_embedding: &[f32],
        query_text: &str,
        limit: Option<usize>,
        filter: Option<MetadataFilter>,
        min_similarity: f32,
    ) -> RagResult<Vec<Document>> {
        let limit = limit.unwrap_or(self.config.max_results());
        let oversampled = limit.saturating_mul(self.config.hybrid_oversampling() as usize);

        // The vector and keyword searches (both oversampled), one after
        // the other: each holds one pooled connection at a time, so a
        // request never needs two at once (concurrent legs would double the
        // pool demand under load, queueing other requests behind them).
        let vec_docs = self
            .search_vector_inner(
                query_embedding,
                Some(oversampled),
                filter.clone(),
                min_similarity,
            )
            .await?;
        let keyword_results = self.search_keyword(query_text, oversampled, filter).await?;
        let vector_results: Vec<(i64, f32)> = vec_docs
            .iter()
            .map(|d| (d.id, d.score.unwrap_or(0.0)))
            .collect();

        // Fuse with RRF
        let fused = rrf_fuse(
            &vector_results,
            &keyword_results,
            self.config.rrf_k(),
            limit,
        );

        // Build a map of id -> Document from vector results
        let mut doc_map: std::collections::HashMap<i64, Document> =
            vec_docs.into_iter().map(|d| (d.id, d)).collect();

        // Identify keyword-only IDs that we need to fetch
        let missing_ids: Vec<i64> = fused
            .iter()
            .filter(|(id, _)| !doc_map.contains_key(id))
            .map(|(id, _)| *id)
            .collect();

        if !missing_ids.is_empty() {
            let client = self.client().await?;

            // Fetch missing docs by ID
            let placeholders: Vec<String> =
                (1..=missing_ids.len()).map(|i| format!("${}", i)).collect();
            let query = format!(
                "SELECT id, content, metadata FROM {} WHERE id IN ({})",
                self.config.table_name(),
                placeholders.join(", ")
            );

            use tokio_postgres::types::ToSql;
            let params: Vec<&(dyn ToSql + Sync)> = missing_ids
                .iter()
                .map(|id| id as &(dyn ToSql + Sync))
                .collect();

            let rows = client.query(&query, &params).await.map_err(query_failed)?;

            for row in &rows {
                let doc = Document {
                    id: row.get(0),
                    content: row.get(1),
                    metadata: row.get(2),
                    score: None,
                };
                doc_map.insert(doc.id, doc);
            }
        }

        // Assemble final results in fused order
        let results = fused
            .into_iter()
            .filter_map(|(id, score)| {
                doc_map.remove(&id).map(|mut doc| {
                    doc.score = Some(score);
                    doc
                })
            })
            .collect();

        Ok(results)
    }

    /// Count documents matching a filter
    pub async fn count_with_filter(&self, filter: Option<MetadataFilter>) -> RagResult<i64> {
        let client = self.client().await?;

        let (filter_clause, filter_params) = if let Some(f) = filter {
            let (sql, params) = f.to_sql(0)?;
            (format!(" WHERE {}", sql), params)
        } else {
            (String::new(), Vec::new())
        };

        let query = format!(
            "SELECT COUNT(*) FROM {}{}",
            self.config.table_name(),
            filter_clause
        );

        use tokio_postgres::types::ToSql;
        let filter_param_refs: Vec<&str> = filter_params.iter().map(|s| s.as_str()).collect();
        let params: Vec<&(dyn ToSql + Sync)> = filter_param_refs
            .iter()
            .map(|p| p as &(dyn ToSql + Sync))
            .collect();

        let row = client
            .query_one(&query, &params)
            .await
            .map_err(query_failed)?;

        Ok(row.get(0))
    }

    /// Delete documents matching a filter
    pub async fn delete_with_filter(&self, filter: MetadataFilter) -> RagResult<u64> {
        let client = self.client().await?;

        let (filter_sql, filter_params) = filter.to_sql(0)?;

        let query = format!(
            "DELETE FROM {} WHERE {}",
            self.config.table_name(),
            filter_sql
        );

        use tokio_postgres::types::ToSql;
        let filter_param_refs: Vec<&str> = filter_params.iter().map(|s| s.as_str()).collect();
        let params: Vec<&(dyn ToSql + Sync)> = filter_param_refs
            .iter()
            .map(|p| p as &(dyn ToSql + Sync))
            .collect();

        let affected = client
            .execute(&query, &params)
            .await
            .map_err(query_failed)?;

        Ok(affected)
    }

    /// List unique values for a metadata field
    pub async fn list_metadata_values(
        &self,
        field: &str,
        limit: Option<usize>,
    ) -> RagResult<Vec<String>> {
        let client = self.client().await?;

        let limit = limit.unwrap_or(100) as i64;

        // The same field expressions as the filters: a quoted literal (any
        // key, safely), and a dotted key is a path into nested values.
        let text = field_text(field)?;
        let json = field_json(field)?;
        let query = format!(
            "SELECT DISTINCT {text} as val FROM {} WHERE ({json}) IS NOT NULL ORDER BY val LIMIT $1",
            self.config.table_name(),
        );

        let rows = client
            .query(&query, &[&limit])
            .await
            .map_err(query_failed)?;

        let values = rows
            .iter()
            .filter_map(|row| row.get::<_, Option<String>>(0))
            .collect();

        Ok(values)
    }

    /// Get a document by ID
    pub async fn get(&self, id: i64) -> RagResult<Option<Document>> {
        let client = self.client().await?;

        let query = format!(
            "SELECT id, content, metadata FROM {} WHERE id = $1",
            self.config.table_name()
        );

        let row = client
            .query_opt(&query, &[&id])
            .await
            .map_err(query_failed)?;

        Ok(row.map(|r| Document {
            id: r.get(0),
            content: r.get(1),
            metadata: r.get(2),
            score: None,
        }))
    }

    /// Delete a document by ID
    pub async fn delete(&self, id: i64) -> RagResult<bool> {
        let client = self.client().await?;

        let query = format!("DELETE FROM {} WHERE id = $1", self.config.table_name());
        let affected = client.execute(&query, &[&id]).await.map_err(query_failed)?;

        Ok(affected > 0)
    }

    /// Count total documents
    pub async fn count(&self) -> RagResult<i64> {
        let client = self.client().await?;

        let query = format!("SELECT COUNT(*) FROM {}", self.config.table_name());
        let row = client.query_one(&query, &[]).await.map_err(query_failed)?;

        Ok(row.get(0))
    }

    /// Clear all documents from the table
    pub async fn clear(&self) -> RagResult<u64> {
        let client = self.client().await?;

        let query = format!("DELETE FROM {}", self.config.table_name());
        let affected = client.execute(&query, &[]).await.map_err(query_failed)?;

        Ok(affected)
    }

    /// Get the configuration
    pub fn config(&self) -> &RagConfig {
        &self.config
    }

    /// Verify the database connection is alive by executing `SELECT 1`.
    pub async fn health_check(&self) -> RagResult<()> {
        let client = self.client().await?;

        client
            .query_one("SELECT 1", &[])
            .await
            .map_err(|e| RagError::QueryFailed(format!("health check failed: {}", e)))?;

        Ok(())
    }
}

/// Builder for creating RAG context from search results
pub struct RagContextBuilder {
    docs: Vec<Document>,
    separator: String,
    max_tokens: Option<usize>,
    include_scores: bool,
}

impl RagContextBuilder {
    /// Create a new context builder from search results
    pub fn new(docs: Vec<Document>) -> Self {
        Self {
            docs,
            separator: "\n\n".to_string(),
            max_tokens: None,
            include_scores: false,
        }
    }

    /// Set the separator between documents
    pub fn with_separator(mut self, sep: impl Into<String>) -> Self {
        self.separator = sep.into();
        self
    }

    /// Set approximate maximum tokens (characters / 4)
    pub fn with_max_tokens(mut self, max: usize) -> Self {
        self.max_tokens = Some(max);
        self
    }

    /// Include similarity scores in output
    pub fn with_scores(mut self, include: bool) -> Self {
        self.include_scores = include;
        self
    }

    /// Build the context string
    pub fn build(self) -> String {
        let mut parts = Vec::new();
        let mut total_chars = 0;
        let max_chars = self.max_tokens.map(|t| t * 4);

        for doc in &self.docs {
            let part = if self.include_scores {
                if let Some(score) = doc.score {
                    format!("[{:.2}] {}", score, doc.content)
                } else {
                    doc.content.clone()
                }
            } else {
                doc.content.clone()
            };

            if let Some(max) = max_chars
                && total_chars + part.len() > max
            {
                break;
            }

            total_chars += part.len() + self.separator.len();
            parts.push(part);
        }

        parts.join(&self.separator)
    }

    /// Build a prompt with context and question
    pub fn build_prompt(self, question: &str) -> String {
        let context = self.build();
        format!(
            "Use the following context to answer the question.\n\n\
            Context:\n{}\n\n\
            Question: {}\n\n\
            Answer:",
            context, question
        )
    }
}

/// Reciprocal Rank Fusion - merge two ranked result lists
///
/// Each input is a list of (id, score) pairs ordered by relevance.
/// Returns fused results sorted by RRF score, limited to `limit`.
pub(crate) fn rrf_fuse(
    vector_results: &[(i64, f32)],
    keyword_results: &[(i64, f32)],
    k: u32,
    limit: usize,
) -> Vec<(i64, f32)> {
    use std::collections::HashMap;

    let mut scores: HashMap<i64, f32> = HashMap::new();

    for (rank, (id, _)) in vector_results.iter().enumerate() {
        *scores.entry(*id).or_default() += 1.0 / (k as f32 + rank as f32 + 1.0);
    }

    for (rank, (id, _)) in keyword_results.iter().enumerate() {
        *scores.entry(*id).or_default() += 1.0 / (k as f32 + rank as f32 + 1.0);
    }

    let mut fused: Vec<(i64, f32)> = scores.into_iter().collect();
    fused.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    fused.truncate(limit);
    fused
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The operator is the first one in the text: the value may hold
    /// operator characters, the field never does.
    #[test]
    fn parse_takes_the_first_operator() {
        let MetadataFilter::Contains { field, value } = MetadataFilter::parse("msg~a!=b").unwrap()
        else {
            panic!("contains expected");
        };
        assert_eq!((field.as_str(), value.as_str()), ("msg", "a!=b"));
        let MetadataFilter::Gte { field, .. } = MetadataFilter::parse("v>=3").unwrap() else {
            panic!("gte expected");
        };
        assert_eq!(field, "v");
        let MetadataFilter::Eq { value, .. } = MetadataFilter::parse("a=b?").unwrap() else {
            panic!("an equality whose value ends in ? expected");
        };
        assert_eq!(value, serde_json::json!("b?"));
        assert!(matches!(
            MetadataFilter::parse("tag?").unwrap(),
            MetadataFilter::Exists { .. }
        ));
        assert!(MetadataFilter::parse("=x").is_err());
    }

    /// Literals read the same whatever `standard_conforming_strings`; array
    /// literals quote and escape every element.
    #[test]
    fn literals_escape_quotes_and_backslashes() {
        assert_eq!(sql_literal(r"a\'b"), r"E'a\\''b'");
        assert_eq!(
            array_literal(&["x".into(), r#"q"u\o"#.into(), "a,b".into()]),
            r#"{"x","q\"u\\o","a,b"}"#
        );
    }

    #[test]
    fn decimal_literals_are_plain_numbers_only() {
        for good in [
            "3",
            "-3",
            "+0.5",
            ".5",
            "5.",
            "1e3",
            "1E-400",
            "12345678901234567890123",
        ] {
            assert!(is_decimal_literal(good), "{good}");
        }
        for bad in [
            "", ".", "e3", "1e", "1e+", "NaN", "Infinity", "1 2", "0x10", "--1", "1e200000",
            "1e-20000",
        ] {
            assert!(!is_decimal_literal(bad), "{bad}");
        }
        let (_, params) = MetadataFilter::gte("id", "12345678901234567890123")
            .to_sql(0)
            .unwrap();
        assert_eq!(params, ["12345678901234567890123"], "bound as written");
        assert!(MetadataFilter::gt("id", "abc").to_sql(0).is_err());
        assert!(matches!(
            MetadataFilter::parse("published=true").unwrap(),
            MetadataFilter::Or { .. }
        ));
        // Filter-text comparisons keep the bound as typed (exact).
        let MetadataFilter::Gt { value, .. } =
            MetadataFilter::parse("id>12345678901234567890123").unwrap()
        else {
            panic!("gt expected");
        };
        assert_eq!(value, serde_json::json!("12345678901234567890123"));
        // A decimal literal beyond f64 (`1e400` parses to infinity) still
        // means an equal JSON number or the text.
        assert!(matches!(
            MetadataFilter::parse("x=1e400").unwrap(),
            MetadataFilter::Or { .. }
        ));
        // A number beyond the exact bounds keeps only its text reading.
        assert!(matches!(
            MetadataFilter::parse("v=1e-5000").unwrap(),
            MetadataFilter::Eq { .. }
        ));
    }

    /// Each warning is given once, and one never silences another.
    #[test]
    fn warnings_are_once_per_key() {
        let warned = Warned::default();
        assert!(warned.first("outdated: a"));
        assert!(!warned.first("outdated: a"));
        assert!(warned.first("obsolete: b"), "another warning still fires");
        assert!(
            !warned.clone().first("obsolete: b"),
            "clones share the record"
        );
    }

    #[test]
    fn iterative_scans_need_pgvector_0_8() {
        assert!(has_iterative_scans("0.8.0"));
        assert!(has_iterative_scans("0.10.1"));
        assert!(has_iterative_scans("1.0"));
        assert!(!has_iterative_scans("0.7.4"));
        assert!(!has_iterative_scans("garbage"));
    }

    /// Equality values are scalars; `LIKE` text is literal; comparisons
    /// need numbers and are guarded per row.
    #[test]
    fn filter_values_are_checked_and_escaped() {
        assert!(
            MetadataFilter::eq("owner", serde_json::Value::Null)
                .to_sql(0)
                .is_err()
        );
        assert!(
            MetadataFilter::in_values("tag", vec![serde_json::json!({"x": 1})])
                .to_sql(0)
                .is_err()
        );
        let (sql, params) = MetadataFilter::eq("flag", true).to_sql(0).unwrap();
        // A positive condition is bare (an index can serve it).
        assert_eq!(sql, "(metadata->E'flag' = $1::text::jsonb)");
        assert_eq!(params, ["true"]);
        // Any key, quoted: a hyphen or a quote is just part of the name.
        let (sql, _) = MetadataFilter::eq("doc-type", "a").to_sql(0).unwrap();
        assert!(sql.contains("metadata->>E'doc-type'"), "{sql}");
        let (sql, _) = MetadataFilter::eq("it's", "a").to_sql(0).unwrap();
        assert!(sql.contains("metadata->>E'it''s'"), "{sql}");
        assert!(MetadataFilter::eq("bad\0key", "a").to_sql(0).is_err());
        // Negations count a missing key as "not equal".
        let (sql, _) = MetadataFilter::ne("t", "a").to_sql(0).unwrap();
        assert!(sql.starts_with("NOT COALESCE("), "{sql}");
        let (sql, _) = MetadataFilter::not(MetadataFilter::eq("t", "a"))
            .to_sql(0)
            .unwrap();
        assert!(sql.starts_with("NOT COALESCE("), "{sql}");
        let (sql, params) = MetadataFilter::starts_with("t", "a_%").to_sql(2).unwrap();
        assert!(sql.contains("ESCAPE"), "{sql}");
        assert!(
            sql.contains("= 'string'"),
            "text operators test strings: {sql}"
        );
        assert_eq!(params, ["a\\_\\%%"]);
        let (sql, _) = MetadataFilter::in_array("tags", "x").to_sql(0).unwrap();
        assert!(
            sql.contains("= 'array'"),
            "listContains tests arrays: {sql}"
        );
        let (sql, _) = MetadataFilter::gt("org.year", 3).to_sql(0).unwrap();
        assert!(
            sql.starts_with(
                "CASE WHEN jsonb_typeof(metadata#>ARRAY[E'org', E'year']::text[]) = 'number'"
            ),
            "{sql}"
        );
        // Filter text whose number form would change it means either
        // reading: the number, or the exact text as written.
        let MetadataFilter::Or { filters } = MetadataFilter::parse("zip=02134").unwrap() else {
            panic!("either reading expected");
        };
        assert!(
            matches!(&filters[0], MetadataFilter::And { filters } if filters.len() == 2),
            "the numeric reading is a numbers-only range: {filters:?}"
        );
        assert!(
            matches!(&filters[1], MetadataFilter::Eq { value, .. } if *value == serde_json::json!("02134")),
            "the text reading is the text as written: {filters:?}"
        );
        let MetadataFilter::Eq { value, .. } = MetadataFilter::parse("v=3").unwrap() else {
            panic!("eq expected");
        };
        assert_eq!(value, serde_json::json!(3));
        assert!(MetadataFilter::gt("year", "abc").to_sql(0).is_err());
        assert!(MetadataFilter::eq("a..b", 1).to_sql(0).is_err());
    }

    /// A schema-qualified table gets unqualified index names in its CREATE
    /// INDEX (Postgres refuses a schema there) and qualified ones for
    /// lookups.
    #[tokio::test]
    async fn index_names_are_unqualified_for_a_schema_qualified_table() {
        let mut config = RagConfig::new("postgres://u:p@localhost:1/db");
        config.embeddings.table_name = "rag.embeddings_hr".to_string();
        config.search.search_type = super::super::SearchType::Hybrid;
        // A pool that is never connected (pools connect lazily): only the
        // statement building is under test.
        let mut pg = deadpool_postgres::Config::new();
        pg.dbname = Some("db".to_string());
        pg.host = Some("localhost".to_string());
        let pg_config = std::sync::Arc::new(pg.get_pg_config().unwrap());
        let pool = pg.create_pool(Some(Runtime::Tokio1), NoTls).unwrap();
        let store = RagStore {
            pool,
            config: std::sync::Arc::new(config),
            pg: pg_config,
            iterative_scans: true,
            keyword_column: Default::default(),
            source_locks: Default::default(),
            outdated_warned: Default::default(),
        };
        let statements = store.index_statements(true);
        assert_eq!(statements.len(), 3);
        assert!(statements[0]
            .sql
            .starts_with("CREATE INDEX CONCURRENTLY IF NOT EXISTS embeddings_hr_embedding_idx ON rag.embeddings_hr"));
        assert_eq!(
            statements[0].qualified_name,
            "rag.embeddings_hr_embedding_idx"
        );
        assert_eq!(statements[1].qualified_name, "rag.embeddings_hr_source_idx");
        assert_eq!(
            statements[2].qualified_name,
            "rag.embeddings_hr_content_tsv_idx"
        );
    }

    #[test]
    fn test_validate_field_name_valid() {
        assert!(validate_field_name("source").is_ok());
        assert!(validate_field_name("my_field").is_ok());
        assert!(validate_field_name("field123").is_ok());
        assert!(validate_field_name("a.b").is_ok());
    }

    /// Only names SQL could never hold are refused: an injection-shaped
    /// key is accepted, because it reaches the SQL only as a quoted literal
    /// (see `test_metadata_filter_to_sql_validates_fields`).
    #[test]
    fn test_validate_field_name_refuses_only_unusable_names() {
        assert!(validate_field_name("").is_err());
        assert!(validate_field_name("bad\0key").is_err());
        assert!(validate_field_name(&"k".repeat(129)).is_err());
        assert!(validate_field_name("'; DROP TABLE --").is_ok());
        assert!(validate_field_name("a\"b").is_ok());
    }

    #[test]
    fn test_rrf_fusion_basic() {
        let vector_results = vec![(1i64, 0.95f32), (2, 0.85), (3, 0.75)];
        let keyword_results = vec![(2i64, 0.9f32), (3, 0.8), (4, 0.7)];
        let fused = rrf_fuse(&vector_results, &keyword_results, 60, 3);
        // ID 2 appears in both, should rank highest
        assert_eq!(fused[0].0, 2);
        assert!(fused.iter().all(|(_, score)| *score > 0.0));
        assert!(fused.len() <= 3);
    }

    #[test]
    fn test_rrf_fusion_disjoint() {
        let vector_results = vec![(1i64, 0.9f32)];
        let keyword_results = vec![(2i64, 0.9f32)];
        let fused = rrf_fuse(&vector_results, &keyword_results, 60, 10);
        assert_eq!(fused.len(), 2);
    }

    #[test]
    fn test_rrf_fusion_empty() {
        let fused = rrf_fuse(&[], &[], 60, 5);
        assert!(fused.is_empty());
    }

    #[test]
    fn test_metadata_filter_to_sql_validates_fields() {
        let filter = MetadataFilter::eq("valid_field", "value");
        assert!(filter.to_sql(0).is_ok());

        // A key shaped like an injection is only ever a quoted literal:
        // its quote doubled, the statement intact.
        let (sql, params) = MetadataFilter::eq("'; DROP TABLE", "value")
            .to_sql(0)
            .unwrap();
        assert!(sql.contains("metadata->>E'''; DROP TABLE'"), "{sql}");
        assert_eq!(params, ["value"]);
        assert!(MetadataFilter::eq("", "value").to_sql(0).is_err());
    }
}
