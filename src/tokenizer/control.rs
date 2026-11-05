//! Control/added-token strings and the byte trie that finds them in text.
//!
//! Splitting a prompt around control tokens (`<|im_start|>`, `<tool_call>`)
//! needs the longest control string starting at each position. A list scan
//! costs every string at every marker byte, and on a vocabulary with
//! hundreds of `<|...|>` tokens that is hundreds of comparisons per `<`. The
//! trie built once at load walks only as far as the text matches, so a
//! whole split is linear in the text times the longest control string.

/// One trie node: children sorted by byte, and the id of a control string
/// ending here (if any).
#[derive(Debug, Clone, Default)]
struct Node {
    children: Vec<(u8, u32)>,
    id: Option<u32>,
}

/// The control-token strings of a vocabulary, indexed for longest-match
/// lookup.
#[derive(Debug, Clone)]
pub(crate) struct ControlTokens {
    nodes: Vec<Node>,
    len: usize,
}

impl Default for ControlTokens {
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

impl ControlTokens {
    /// Index `(string, id)` pairs. Empty strings are skipped; a string
    /// listed twice keeps its first id.
    pub(crate) fn new(strings: Vec<(String, u32)>) -> Self {
        let mut nodes = vec![Node::default()];
        let mut len = 0;
        for (s, id) in strings {
            if s.is_empty() {
                continue;
            }
            let mut at = 0usize;
            for &b in s.as_bytes() {
                at = match nodes[at].children.binary_search_by_key(&b, |c| c.0) {
                    Ok(i) => nodes[at].children[i].1 as usize,
                    Err(i) => {
                        let next = nodes.len();
                        nodes.push(Node::default());
                        nodes[at].children.insert(i, (b, next as u32));
                        next
                    }
                };
            }
            if nodes[at].id.is_none() {
                nodes[at].id = Some(id);
                len += 1;
            }
        }
        Self { nodes, len }
    }

    /// Whether no control string is indexed.
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The longest control string that `bytes` starts with, as its byte
    /// length and id.
    pub(crate) fn longest_prefix(&self, bytes: &[u8]) -> Option<(usize, u32)> {
        let mut at = 0usize;
        let mut best = None;
        for (depth, &b) in bytes.iter().enumerate() {
            let node = &self.nodes[at];
            match node.children.binary_search_by_key(&b, |c| c.0) {
                Ok(i) => at = node.children[i].1 as usize,
                Err(_) => break,
            }
            if let Some(id) = self.nodes[at].id {
                best = Some((depth + 1, id));
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longest_prefix_prefers_the_longer_string() {
        let ct = ControlTokens::new(vec![
            ("<|im".to_string(), 8),
            ("<|im_start|>".to_string(), 7),
            ("".to_string(), 9),
            ("<|im".to_string(), 10),
        ]);
        assert!(!ct.is_empty());
        assert_eq!(ct.longest_prefix(b"<|im_start|>x"), Some((12, 7)));
        assert_eq!(ct.longest_prefix(b"<|im_sta"), Some((4, 8)));
        assert_eq!(ct.longest_prefix(b"<|i"), None);
        assert_eq!(ct.longest_prefix(b"x"), None);
        assert!(ControlTokens::default().is_empty());
    }
}
