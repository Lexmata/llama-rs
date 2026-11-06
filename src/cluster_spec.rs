//! The vocabulary of a `--distributed` cluster spec (`mdns[:...][,option...]`)
//! and how one is shown in errors and logs. Kept apart from both the engine
//! (which names the spec in its errors, with or without the `distributed`
//! feature) and the spec parser (`distributed::config`), which share it.

/// `spec` (a `--distributed` value: a TOML path or an `mdns...` spec) as it
/// may appear in an error or a log: a literal `secret=` value is hidden
/// (`env:` and `file:` sources are not secrets and stay).
pub(crate) fn redact_cluster_spec(spec: &str) -> String {
    // A TOML path (anything not an `mdns` spec) holds no secret: shown as
    // given, so an error names the file that failed.
    if !is_mdns_spec(spec) {
        return spec.to_string();
    }
    redact_parts(spec)
}

/// Whether an `mdns` spec's head (before the first ',') is `mdns`,
/// `mdns:NAME` or `mdns:NAME:N` with a cluster name of the allowed alphabet
/// and a count of digits.
fn well_formed_head(head: &str) -> bool {
    let Some(rest) = head.strip_prefix("mdns") else {
        return false;
    };
    let Some(rest) = rest.strip_prefix(':') else {
        return rest.is_empty();
    };
    let mut fields = rest.split(':');
    let name_ok = fields.next().is_some_and(|n| {
        n.len() <= 32
            && n.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    });
    let count_ok = fields
        .next()
        .is_none_or(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()));
    name_ok && count_ok && fields.next().is_none()
}

/// Whether `spec` is an `mdns` cluster spec (`mdns`, `mdns:...` or
/// `mdns,...`) rather than a TOML path (`mdnsfoo.toml`): the ONE rule, for
/// the parser and the redactor alike -- a form one accepted and the other
/// did not would print a spec's secret.
pub(crate) fn is_mdns_spec(spec: &str) -> bool {
    spec.strip_prefix("mdns")
        .is_some_and(|rest| rest.is_empty() || rest.starts_with(':') || rest.starts_with(','))
}

/// The `,`-separated parts of a spec (or one option), any literal secret
/// and everything after it hidden, and unknown options' values hidden.
fn redact_parts(spec: &str) -> String {
    // A literal secret may itself contain ',': everything after it is hidden
    // (a fragment of it may look like an option).
    let mut in_secret = false;
    let mut parts = Vec::new();
    for (i, part) in spec.split(',').enumerate() {
        // The spec's head (`mdns[:cluster[:n]]`) is no option: shown when it
        // is well formed, hidden past `mdns` when not (a secret typed after
        // ':' instead of ',').
        if i == 0 && is_mdns_spec(part) {
            parts.push(if well_formed_head(part) {
                part.to_string()
            } else {
                "mdns:<redacted>".to_string()
            });
            continue;
        }
        match part.split_once('=') {
            // `secret` in any case (`Secret=` is refused as unknown, and must
            // not print its value either).
            Some((key, value))
                if key.trim().eq_ignore_ascii_case("secret")
                    && !value.trim().starts_with("env:")
                    && !value.trim().starts_with("file:") =>
            {
                in_secret = true;
                parts.push(format!("{key}=<redacted>"));
            }
            // Once a literal secret is seen, everything after it is hidden:
            // a fragment of the secret may look exactly like an option.
            _ if in_secret => {}
            // An option this spec does not know (`secrt=...`, a typo): its
            // name is shown, its value never -- it may be a secret too.
            Some((key, _)) if !KNOWN_OPTIONS.contains(&key.trim()) => {
                parts.push(format!("{key}=<redacted>"));
            }
            // A bare word that is no option (a secret pasted without its
            // `secret=`, say): never echoed.
            None if !part.trim().is_empty() && !KNOWN_OPTIONS.contains(&part.trim()) => {
                parts.push("<redacted>".to_string());
            }
            _ => parts.push(part.to_string()),
        }
    }
    parts.join(",")
}

/// The option keys of an `mdns` cluster spec (see
/// `ClusterConfig::from_spec`).
#[cfg(feature = "distributed")]
pub(crate) const CLUSTER_SPEC_OPTIONS: &[&str] = KNOWN_OPTIONS;

/// [`CLUSTER_SPEC_OPTIONS`], for the redactor in every build.
const KNOWN_OPTIONS: &[&str] = &[
    "local_load",
    "no_mdns",
    "model_path",
    "wire_dtype",
    "secret",
    "join_port",
    "bind",
];

/// `option` of `spec` as it may appear in an error: hidden when `spec`
/// carries a literal secret (any option may be a fragment of that secret
/// after a ',').
#[cfg(feature = "distributed")]
pub(crate) fn redact_cluster_option(spec: &str, option: &str) -> String {
    // A spec carrying a literal secret: no option of it is echoed (one may
    // be a fragment of that secret after a ',').
    if redact_cluster_spec(spec) != spec {
        "<redacted>".to_string()
    } else {
        redact_parts(option)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A literal secret, a typo'd option's value and a bare word that is no
    /// option (a secret pasted without `secret=`) are never shown.
    #[test]
    fn nothing_secret_shaped_is_echoed() {
        assert_eq!(
            redact_cluster_spec("mdns:lab,secret=hunter2,local_load"),
            "mdns:lab,secret=<redacted>"
        );
        assert_eq!(
            redact_cluster_spec("mdns:lab,secrt=hunter2"),
            "mdns:lab,secrt=<redacted>"
        );
        assert_eq!(
            redact_cluster_spec("mdns,local_load,Zx9longpastedsecret"),
            "mdns,local_load,<redacted>"
        );
        assert_eq!(
            redact_cluster_spec("mdns:lab,secret=env:SECRET"),
            "mdns:lab,secret=env:SECRET"
        );
        // A secret typed in the head (after ':') is hidden too.
        assert_eq!(
            redact_cluster_spec("mdns:lab:secret=hunter2"),
            "mdns:<redacted>"
        );
        assert_eq!(
            redact_cluster_spec("mdns:secret=hunter2,local_load"),
            "mdns:<redacted>,local_load"
        );
        assert_eq!(
            redact_cluster_spec("mdns:lab:3,no_mdns"),
            "mdns:lab:3,no_mdns"
        );
        // A TOML path is shown as given.
        assert_eq!(redact_cluster_spec("mdnsfoo.toml"), "mdnsfoo.toml");
        assert!(is_mdns_spec("mdns") && is_mdns_spec("mdns:a:2") && is_mdns_spec("mdns,no_mdns"));
        assert!(!is_mdns_spec("mdnsfoo.toml"));
    }
}
