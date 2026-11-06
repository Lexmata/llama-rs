//! A cluster's shared secret and the HMAC primitives both clusters build
//! their handshakes from: the gateway/worker router (`crate::cluster::auth`)
//! and pipeline discovery (shard joins, [`super::discovery`]).
//!
//! The secret never crosses the wire. Peers prove they hold it with
//! HMAC-SHA256 tags; every field is length-prefixed before it is MACed and
//! each message kind has its own domain label, so no two inputs encode the
//! same byte string. Tags are compared in constant time.
//!
//! This is authentication, not confidentiality: the links are plaintext
//! gRPC. A host that can read the traffic sees what is sent and could replay
//! what it captured. Run clusters on a trusted interconnect.

use std::fmt;

use hmac::{Hmac, KeyInit, Mac};
use sha2::Sha256;
use subtle::ConstantTimeEq;

/// The env var a binary consults to allow a literal secret for local
/// development. A literal is refused by default so a published config value
/// cannot be an offline guessing oracle.
pub const ALLOW_LITERAL_SECRET_ENV: &str = "LLAMA_CLUSTER_ALLOW_LITERAL_SECRET";

/// The floor for a shared secret from `env:` or `file:`: 32 random bytes.
/// `from_bytes` (an in-process caller) bypasses it.
pub const MIN_SECRET_BYTES: usize = 32;

/// The one message every `env:` / `file:` resolution failure reports, so the
/// error text cannot be used to probe whether a secret source exists.
pub(crate) const SECRET_RESOLUTION_FAILED: &str =
    "secret could not be resolved from the configured source";

/// Bytes in every nonce the handshakes exchange.
pub const NONCE_LEN: usize = 32;

/// Bytes in an HMAC-SHA256 tag.
pub const TAG_LEN: usize = 32;

/// A shared cluster secret, resolved from `env:VAR` or `file:path`.
///
/// The bytes are never formatted by `Debug`, so a `tracing` call that logs a
/// config value cannot leak the secret.
#[derive(Clone)]
pub struct Secret {
    bytes: Vec<u8>,
}

impl Secret {
    /// A secret from bytes the caller already holds (an embedder, a test).
    /// Skips the spec parsing and the length floor.
    pub fn from_bytes(bytes: impl Into<Vec<u8>>) -> Self {
        Self {
            bytes: bytes.into(),
        }
    }

    /// Resolve a secret spec: `env:VAR`, `file:path`, or a literal that is
    /// accepted only when `allow_literal` is set.
    ///
    /// `env:` and `file:` are held to [`MIN_SECRET_BYTES`]; a trailing newline
    /// is stripped so a secret written with `echo` matches one read from the
    /// environment. Every failure (an unset variable, an unreadable file, a
    /// value below the floor) reports the same message, so a caller cannot
    /// use the error text to distinguish "the secret exists but is wrong"
    /// from "the source is absent".
    pub fn parse_spec(spec: &str, allow_literal: bool) -> Result<Self, String> {
        let failed = || SECRET_RESOLUTION_FAILED.to_string();
        if let Some(var) = spec.strip_prefix("env:") {
            if var.is_empty() {
                return Err(failed());
            }
            let value = std::env::var(var).map_err(|_| failed())?;
            return Self::from_entropy(value.into_bytes());
        }
        if let Some(path) = spec.strip_prefix("file:") {
            if path.is_empty() {
                return Err(failed());
            }
            let bytes = std::fs::read(path).map_err(|_| failed())?;
            return Self::from_entropy(bytes);
        }
        if spec.is_empty() {
            return Err(failed());
        }
        if allow_literal {
            // The dev flag allows a literal of any length, as the released
            // gateway/worker did (a short dev secret keeps working after an
            // upgrade) -- but says so: the HMACs rest on it.
            if spec.len() < MIN_SECRET_BYTES {
                tracing::warn!(
                    "the literal cluster secret is shorter than {MIN_SECRET_BYTES} bytes: fine \
                     for a dev cluster, guessable anywhere else (use env:VAR or file:/path)"
                );
            }
            return Ok(Self {
                bytes: spec.as_bytes().to_vec(),
            });
        }
        Err("a literal secret is refused outside the dev flag; use env:VAR or file:/path".into())
    }

    /// Whether [`ALLOW_LITERAL_SECRET_ENV`] turns on literal secrets. Only
    /// an explicit truthy value does, so a stray `=0` cannot weaken the
    /// policy.
    pub fn literal_allowed_by_env() -> bool {
        std::env::var(ALLOW_LITERAL_SECRET_ENV)
            .map(|v| matches!(v.to_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false)
    }

    /// The resolved bytes, the HMAC key.
    pub(crate) fn expose(&self) -> &[u8] {
        &self.bytes
    }

    fn from_entropy(mut bytes: Vec<u8>) -> Result<Self, String> {
        // Every trailing line ending is dropped (`echo` writes one, an editor
        // may leave a blank line), text or binary alike -- as the released
        // gateway/worker secret did, so an upgraded node keys exactly as an
        // older one, and a file and an `env:` value of the same text agree.
        // (Deterministic: every node strips the same bytes from the same key.)
        let body_len = bytes
            .iter()
            .rposition(|b| !matches!(b, b'\n' | b'\r'))
            .map_or(0, |i| i + 1);
        let stripped = bytes.len() - body_len;
        bytes.truncate(body_len);
        if bytes.len() < MIN_SECRET_BYTES {
            // Long enough only WITH its line-ending bytes (a random binary key
            // that happens to end in 0x0a/0x0d): said, not lumped in with a
            // missing source.
            if stripped > 0 && bytes.len() + stripped >= MIN_SECRET_BYTES {
                return Err(format!(
                    "the cluster secret ends in line-ending bytes (0x0a/0x0d), which are \
                     dropped; what remains is {} bytes, below the {MIN_SECRET_BYTES}-byte \
                     minimum -- use a longer key (or a text one)",
                    bytes.len()
                ));
            }
            return Err(SECRET_RESOLUTION_FAILED.to_string());
        }
        Ok(Self { bytes })
    }
}

impl fmt::Debug for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Secret")
            .field("bytes", &format!("<{} bytes redacted>", self.bytes.len()))
            .finish()
    }
}

/// A fresh random nonce.
pub fn nonce() -> [u8; NONCE_LEN] {
    rand::random()
}

/// HMAC-SHA256 under `secret` over a domain `label` and length-prefixed
/// `fields`.
pub(crate) fn tag(secret: &Secret, label: &str, fields: &[&[u8]]) -> [u8; TAG_LEN] {
    let mut mac = <Hmac<Sha256> as KeyInit>::new_from_slice(secret.expose())
        .expect("HMAC accepts a key of any length");
    mac.update(b"llama-rs cluster v1\0");
    mac.update(label.as_bytes());
    mac.update(b"\0");
    for field in fields {
        mac.update(&(field.len() as u64).to_le_bytes());
        mac.update(field);
    }
    mac.finalize().into_bytes().into()
}

/// Constant-time comparison of a received tag with the expected one. A tag
/// of the wrong length never matches.
pub fn tags_match(expected: &[u8; TAG_LEN], received: &[u8]) -> bool {
    received.len() == TAG_LEN && bool::from(expected.ct_eq(received))
}

/// Lowercase hex of `bytes` (the form tokens travel in).
pub(crate) fn to_hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(DIGITS[usize::from(b >> 4)] as char);
        out.push(DIGITS[usize::from(b & 0x0f)] as char);
    }
    out
}

/// The value of one hex digit (either case).
fn hex_nibble(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

/// Exactly `N` bytes of hex `text` (either case), decoded on the stack;
/// `None` when it is not `2 * N` hex digits. For per-call checks that must
/// not allocate.
pub(crate) fn hex_to_array<const N: usize>(text: &str) -> Option<[u8; N]> {
    let bytes = text.as_bytes();
    if bytes.len() != 2 * N {
        return None;
    }
    let mut out = [0u8; N];
    for (o, pair) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
        *o = (hex_nibble(pair[0])? << 4) | hex_nibble(pair[1])?;
    }
    Some(out)
}

/// How far a join claim's `issued_at_ms` may lie from the receiver's clock.
/// Nodes' clocks must agree this closely (NTP is plenty).
pub(crate) const CLAIM_MAX_SKEW: std::time::Duration = std::time::Duration::from_secs(300);

/// Claims remembered at most; past it (only claims that verified enter, so
/// only genuine load gets here) a new claim is refused until one expires.
const MAX_REMEMBERED_CLAIMS: usize = 65_536;

/// Session tokens (shard calls, gateway calls) name the minute they were
/// minted in, and are accepted only while the START of that minute lies
/// within [`TOKEN_MAX_AGE`] of the receiver's clock: a token captured off a
/// plaintext link stops working at most 5 minutes after it was minted,
/// instead of lasting until a process restarts, and the nodes' clocks must
/// agree within [`TOKEN_CLOCK_AGREEMENT`] (the 5 minutes less the minute a
/// token may already be into its window). The sender mints a fresh one
/// each window.
pub(crate) const TOKEN_WINDOW_MS: u64 = 60_000;

/// The token window `now_ms` falls in.
pub(crate) fn token_window(now_ms: u64) -> u64 {
    now_ms / TOKEN_WINDOW_MS
}

/// Whether a token minted in `window` may be accepted at `now_window`.
pub(crate) fn window_is_fresh(window: u64, now_ms: u64) -> bool {
    let start = window.saturating_mul(TOKEN_WINDOW_MS);
    now_ms.abs_diff(start) <= TOKEN_MAX_AGE.as_millis() as u64
}

/// How a session token (shard or gateway: one judgement for both) stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenVerdict {
    Valid,
    /// Genuine, but minted in a window this clock no longer (or not yet)
    /// accepts: the clocks drifted (or a captured token came late).
    Stale,
    /// Not minted for this receiver under this secret.
    Invalid,
}

/// Judge a token minted in `window` carrying `received`, against the tag
/// `expected` for it: the tag first (a forged window must not read as mere
/// clock drift), then the window on this clock.
pub(crate) fn judge_token(window: u64, expected: &[u8; TAG_LEN], received: &[u8]) -> TokenVerdict {
    if !tags_match(expected, received) {
        TokenVerdict::Invalid
    } else if window_is_fresh(window, now_ms()) {
        TokenVerdict::Valid
    } else {
        TokenVerdict::Stale
    }
}

/// How far a token's window start may lie from the receiver's clock.
pub(crate) const TOKEN_MAX_AGE: std::time::Duration = CLAIM_MAX_SKEW;

/// How closely the nodes' clocks must agree for every token to be accepted:
/// [`TOKEN_MAX_AGE`] less one window.
pub(crate) const TOKEN_CLOCK_AGREEMENT: std::time::Duration =
    std::time::Duration::from_millis(CLAIM_MAX_SKEW.as_millis() as u64 - TOKEN_WINDOW_MS);

/// Values recomputed at most once per token window, one slot per key: the
/// one window-rollover cache behind every session token and tag (the
/// gateway's token, a shard token per gRPC method, a shard's expected tag
/// per method). Slots are few and fixed (one per method at most), so it
/// never grows past them.
///
/// Read-locked on a hit (every guarded call), write-locked only to mint (once
/// a window per slot): concurrent calls do not serialize on it.
pub(crate) struct WindowedCache<K, V>(std::sync::RwLock<Vec<(K, u64, V)>>);

impl<K, V> Default for WindowedCache<K, V> {
    fn default() -> Self {
        Self(std::sync::RwLock::new(Vec::new()))
    }
}

impl<K, V: Clone> WindowedCache<K, V> {
    /// The value for the slot `slot` picks, in `window`: the cached one when
    /// it is for `window` and `fresh` accepts its key, else what `mint`
    /// makes (stored in that slot; a `None` from `mint` is returned and
    /// never cached, so the next call mints afresh).
    pub(crate) fn get(
        &self,
        window: u64,
        slot: impl Fn(&K) -> bool,
        fresh: impl Fn(&K) -> bool,
        mint: impl FnOnce() -> Option<(K, V)>,
    ) -> Option<V> {
        let hit = |slots: &[(K, u64, V)]| {
            slots
                .iter()
                .find(|(k, w, _)| slot(k) && *w == window && fresh(k))
                .map(|(.., value)| value.clone())
        };
        if let Some(value) = hit(&super::read_lock(&self.0)) {
            return Some(value);
        }
        let mut slots = super::write_lock(&self.0);
        // Another caller may have minted it meanwhile.
        if let Some(value) = hit(&slots) {
            return Some(value);
        }
        let at = slots.iter().position(|(k, ..)| slot(k));
        let (key, value) = mint()?;
        let entry = (key, window, value.clone());
        match at {
            Some(i) => {
                slots[i] = entry;
            }
            None => {
                slots.push(entry);
            }
        }
        Some(value)
    }
}

impl<K> WindowedCache<K, tonic::metadata::AsciiMetadataValue> {
    /// The session token (as metadata) for the slot `slot` picks in the
    /// current window, minted by `mint` (given the window) when the cached
    /// one is for an earlier window and stored under `key()`: the one
    /// token-minting path for shard and gateway sessions alike. A token that
    /// is not valid metadata goes out empty (and is refused), never cached.
    pub(crate) fn token(
        &self,
        slot: impl Fn(&K) -> bool,
        key: impl FnOnce() -> K,
        mint: impl FnOnce(u64) -> String,
    ) -> tonic::metadata::AsciiMetadataValue {
        let window = token_window(now_ms());
        self.get(
            window,
            slot,
            |_| true,
            || token_metadata(&mint(window)).map(|v| (key(), v)),
        )
        .unwrap_or_else(|| tonic::metadata::AsciiMetadataValue::from_static(""))
    }
}

/// A hex session token as the gRPC metadata value it travels as. Hex is
/// always valid ASCII metadata; should that ever change, the call goes out
/// without a usable token (and is refused) -- said every time, never cached.
pub(crate) fn token_metadata(token: &str) -> Option<tonic::metadata::AsciiMetadataValue> {
    let parsed = token.parse::<tonic::metadata::AsciiMetadataValue>().ok();
    if parsed.is_none() {
        tracing::error!("session token is not valid gRPC metadata");
    }
    parsed
}

/// Milliseconds since the Unix epoch on this host's clock.
pub(crate) fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// Whether a verified claim may be acted on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Freshness {
    Fresh,
    /// Issued more than [`CLAIM_MAX_SKEW`] away from this clock; the signed
    /// offset in milliseconds (positive: from the future).
    Skewed(i64),
    /// This claim (its nonce) was already used: a replay.
    Replayed,
    /// Too many claims within the window; retry shortly.
    Busy,
}

/// Remembers the nonces of verified claims for as long as their timestamps
/// are acceptable, so each claim is used once: a claim captured off the wire
/// (or collected by a fake peer) cannot be replayed, now or later.
#[derive(Debug, Default)]
pub(crate) struct ReplayGuard {
    seen: std::sync::Mutex<ReplayState>,
}

#[derive(Debug, Default)]
struct ReplayState {
    /// The nonces remembered (fixed-size keys: no allocation per claim).
    nonces: std::collections::HashSet<[u8; NONCE_LEN]>,
    /// (forget at, issued at, nonce), in insertion order. `forget at` is on
    /// the MONOTONIC clock, so the queue stays ordered even if the wall
    /// clock steps; a nonce is forgotten only once BOTH clocks agree its
    /// claim can no longer be accepted (see `check_at`).
    order: std::collections::VecDeque<(std::time::Instant, u64, [u8; NONCE_LEN])>,
    /// Nonces of claims refused as SKEWED (most recent [`MAX_SKEWED_CLAIMS`]):
    /// such a claim is answered once -- a replay of it is a replay, not a
    /// fresh proven refusal. Bounded by count, not time: a skewed claim may
    /// stay out of range indefinitely.
    skewed: std::collections::HashSet<[u8; NONCE_LEN]>,
    skewed_order: std::collections::VecDeque<[u8; NONCE_LEN]>,
    /// Claims refused as issued in the FUTURE, until (monotonic) no clock
    /// could accept them any more.
    future: std::collections::HashMap<[u8; NONCE_LEN], std::time::Instant>,
}

/// How many refused-as-skewed claims are remembered (see `skewed`).
const MAX_SKEWED_CLAIMS: usize = 1024;

impl ReplayGuard {
    /// Check, and on [`Freshness::Fresh`] remember, the claim with `nonce`
    /// issued at `issued_at_ms`. Call only for a claim whose tag verified.
    pub(crate) fn check(&self, nonce: &[u8], issued_at_ms: u64) -> Freshness {
        self.check_at(nonce, issued_at_ms, now_ms(), std::time::Instant::now())
    }

    /// [`Self::check`] at wall-clock `now` (for the skew test) and monotonic
    /// `mono` (for how long the nonce is remembered).
    fn check_at(
        &self,
        nonce: &[u8],
        issued_at_ms: u64,
        now: u64,
        mono: std::time::Instant,
    ) -> Freshness {
        let skew_ms = u64::try_from(CLAIM_MAX_SKEW.as_millis()).unwrap_or(u64::MAX);
        let offset = i128::from(issued_at_ms) - i128::from(now);
        // Callers check the nonce length before the tag; anything else can
        // never have been a fresh claim.
        let Ok(nonce) = <[u8; NONCE_LEN]>::try_from(nonce) else {
            return Freshness::Replayed;
        };
        let mut state = super::lock(&self.seen);
        // Forgotten only once `until` has PASSED on the monotonic clock
        // (up to and including it, a claim seen at `until - 2 * skew` with
        // the largest future skew is still inside the window) AND the
        // claim's own timestamp is out of range on the wall clock -- so a
        // wall clock stepping BACK cannot make an evicted claim fresh again.
        // Out of range in EITHER direction: a wall clock stepped back makes
        // old claims look issued in the future -- refused as skewed all the
        // same, so they may go.
        let out_of_range = |issued: u64| {
            (i128::from(now) - i128::from(issued)).unsigned_abs() > u128::from(skew_ms)
        };
        while let Some((until, issued, _)) = state.order.front() {
            if *until >= mono || !out_of_range(*issued) {
                break;
            }
            if let Some((_, _, old)) = state.order.pop_front() {
                state.nonces.remove(&old);
            }
        }
        // A claim still remembered -- used, or already answered as skewed --
        // is a replay whatever its timestamp says now: checked BEFORE the
        // skew test, so no claim earns a second answer (nor a skewed one,
        // replayed once the clocks bring it in range, a first acceptance).
        if state.nonces.contains(&nonce)
            || state.skewed.contains(&nonce)
            || state.future.contains_key(&nonce)
        {
            return Freshness::Replayed;
        }
        if offset > 0 && offset.unsigned_abs() > u128::from(skew_ms) {
            // Issued in the FUTURE: as the clocks move it comes into range,
            // so it is remembered (not just among the latest few) until no
            // clock could accept it -- its own timestamp plus the window.
            // (A replay of one was refused above.)
            state.future.retain(|_, until| *until >= mono);
            if state.future.len() >= MAX_REMEMBERED_CLAIMS {
                return Freshness::Busy;
            }
            let ahead = std::time::Duration::from_millis(u64::try_from(offset).unwrap_or(u64::MAX));
            state
                .future
                .insert(nonce, mono + ahead + CLAIM_MAX_SKEW * 2);
            return Freshness::Skewed(i64::try_from(offset).unwrap_or(i64::MAX));
        }
        if offset.unsigned_abs() > u128::from(skew_ms) {
            // Issued in the PAST, beyond the window: answered once (with the
            // offset); a replay gets nothing more. (Time only moves on, so it
            // can never come into range: the latest few suffice. A replay
            // of one was refused above.)
            state.skewed.insert(nonce);
            state.skewed_order.push_back(nonce);
            if state.skewed_order.len() > MAX_SKEWED_CLAIMS
                && let Some(old) = state.skewed_order.pop_front()
            {
                state.skewed.remove(&old);
            }
            return Freshness::Skewed(i64::try_from(offset).unwrap_or(i64::MAX));
        }
        if state.nonces.len() >= MAX_REMEMBERED_CLAIMS {
            // Full: look past a head that cannot go yet (one claim still in
            // range must not pin every expired one behind it).
            let ReplayState { nonces, order, .. } = &mut *state;
            order.retain(|(until, issued, old)| {
                let keep = *until >= mono || !out_of_range(*issued);
                if !keep {
                    nonces.remove(old);
                }
                keep
            });
            if nonces.len() >= MAX_REMEMBERED_CLAIMS {
                return Freshness::Busy;
            }
        }
        // Kept until no clock could accept the claim any more.
        let until = mono + CLAIM_MAX_SKEW * 2;
        state.nonces.insert(nonce);
        state.order.push_back((until, issued_at_ms, nonce));
        Freshness::Fresh
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A test nonce padded to [`NONCE_LEN`].
    fn n(tag: &[u8]) -> [u8; NONCE_LEN] {
        let mut out = [0u8; NONCE_LEN];
        out[..tag.len()].copy_from_slice(tag);
        out
    }

    /// `check_at` with the monotonic clock advanced in step with `now`.
    fn at(
        g: &ReplayGuard,
        base: std::time::Instant,
        tag: &[u8],
        issued: u64,
        now: u64,
    ) -> Freshness {
        g.check_at(
            &n(tag),
            issued,
            now,
            base + std::time::Duration::from_millis(now),
        )
    }

    #[test]
    fn a_claim_is_used_once_and_only_while_fresh() {
        let g = ReplayGuard::default();
        let base = std::time::Instant::now();
        let now = 10_000_000;
        assert_eq!(at(&g, base, b"n1", now, now), Freshness::Fresh);
        assert_eq!(at(&g, base, b"n1", now, now + 1), Freshness::Replayed);
        assert_eq!(at(&g, base, b"n2", now - 1_000, now), Freshness::Fresh);
        let skew = u64::try_from(CLAIM_MAX_SKEW.as_millis()).unwrap();
        assert!(matches!(
            at(&g, base, b"n3", now - skew - 1, now),
            Freshness::Skewed(o) if o < 0
        ));
        assert!(matches!(
            at(&g, base, b"n4", now + skew + 1, now),
            Freshness::Skewed(o) if o > 0
        ));
        // A skewed claim is answered once; its replay is a replay.
        assert_eq!(
            at(&g, base, b"n4", now + skew + 1, now),
            Freshness::Replayed
        );
        // ...even once the clocks have moved so its timestamp is in range.
        assert_eq!(
            at(&g, base, b"n4", now + skew + 1, now + 10),
            Freshness::Replayed
        );
        // ...and however many other skewed claims came in between.
        for i in 0..(MAX_SKEWED_CLAIMS + 8) {
            let tag = format!("p{i}");
            let _ = at(&g, base, tag.as_bytes(), now - skew - 1, now);
        }
        assert_eq!(
            at(&g, base, b"n4", now + skew + 1, now + 20),
            Freshness::Replayed
        );
        // Long after, n1 is forgotten -- but its timestamp is too old anyway.
        let later = now + 3 * skew;
        assert!(matches!(
            at(&g, base, b"n1", now, later),
            Freshness::Skewed(_)
        ));
        // Answered as skewed, n1 is never accepted again (a nonce is never
        // reused by a real joiner); a new claim then is.
        assert_eq!(at(&g, base, b"n1", later, later), Freshness::Replayed);
        assert_eq!(at(&g, base, b"n5", later, later), Freshness::Fresh);
        assert_eq!(g.seen.lock().unwrap().nonces.len(), 1);
        // A wall clock stepped far BACK: remembered claims now look issued in
        // the future -- out of range, so they are forgotten (and refused as
        // skewed), rather than pinning the guard full.
        // (The monotonic clock moves on regardless.)
        let back = later - 10 * skew;
        let mono = base + std::time::Duration::from_millis(later + 3 * skew);
        assert_eq!(g.check_at(&n(b"n9"), back, back, mono), Freshness::Fresh);
        let remembered = &g.seen.lock().unwrap().nonces;
        assert!(remembered.contains(&n(b"n9")) && !remembered.contains(&n(b"n1")));
        // A nonce of the wrong length never counts as fresh.
        assert_eq!(
            g.check_at(b"short", later, later, base),
            Freshness::Replayed
        );
    }

    /// A wall clock stepping BACK cannot revive a used claim: its nonce is
    /// kept while its timestamp is still acceptable on the wall clock, and
    /// forgotten once both clocks agree it has expired.
    #[test]
    fn a_wall_clock_step_back_cannot_revive_a_claim() {
        let g = ReplayGuard::default();
        let base = std::time::Instant::now();
        let w = 90_000_000;
        assert_eq!(g.check_at(&n(b"old"), w, w, base), Freshness::Fresh);
        // Much later on the monotonic clock, the wall clock stepped back to
        // where the old claim looks fresh: it is still remembered.
        let later = base + CLAIM_MAX_SKEW * 3;
        assert_eq!(g.check_at(&n(b"old"), w, w, later), Freshness::Replayed);
        // Once the wall clock moves on too, it is forgotten.
        let skew = u64::try_from(CLAIM_MAX_SKEW.as_millis()).unwrap();
        let w3 = w + 2 * skew;
        assert_eq!(g.check_at(&n(b"new"), w3, w3, later), Freshness::Fresh);
        assert_eq!(
            g.seen.lock().unwrap().nonces.len(),
            1,
            "the old nonce was evicted"
        );
    }

    /// The dev flag allows a literal secret of any length (as released;
    /// a short one is warned about), and nothing allows one without it.
    #[test]
    fn a_literal_secret_is_dev_only() {
        assert!(Secret::parse_spec("short", true).is_ok());
        assert!(Secret::parse_spec("short", false).is_err());
        assert!(Secret::parse_spec(&"x".repeat(MIN_SECRET_BYTES), true).is_ok());
        assert!(Secret::parse_spec(&"x".repeat(MIN_SECRET_BYTES), false).is_err());
    }

    /// Every trailing line ending goes, text or binary (as the released
    /// gateway/worker secret did: an upgraded node keys like an older one).
    #[test]
    fn a_secret_loses_its_trailing_line_endings() {
        let text = Secret::from_entropy(b"0123456789abcdef0123456789abcdef\n".to_vec()).unwrap();
        assert_eq!(text.expose().len(), 32);
        let blank_line =
            Secret::from_entropy(b"0123456789abcdef0123456789abcdef\n\n".to_vec()).unwrap();
        assert_eq!(
            blank_line.expose().len(),
            32,
            "every trailing line ending goes"
        );
        let crlf = Secret::from_entropy(b"0123456789abcdef0123456789abcdef\r\n".to_vec()).unwrap();
        assert_eq!(crlf.expose().len(), 32);
        let tabbed =
            Secret::from_entropy(b"0123456789abcdef\t0123456789abcdef\n".to_vec()).unwrap();
        assert_eq!(tabbed.expose().len(), 33, "a tab is still text");
        // A stray control character inside does not stop it being text: a
        // file and an `env:` value of the same text give the same key.
        let escaped =
            Secret::from_entropy(b"0123456789abcdef\x1b0123456789abcdef\n".to_vec()).unwrap();
        assert_eq!(escaped.expose().len(), 33);
        let mut binary = vec![0xffu8; 32];
        binary.push(b'\n');
        assert_eq!(Secret::from_entropy(binary).unwrap().expose().len(), 32);
        // ...and a key that is only long enough WITH its line ending is not.
        let mut short = vec![0xffu8; 31];
        short.push(b'\n');
        assert!(Secret::from_entropy(short).is_err());
    }

    /// At the very edge of the window -- seen with the largest future skew,
    /// replayed with the largest past skew -- the claim is still remembered.
    #[test]
    fn a_claim_at_the_window_edge_is_still_a_replay() {
        let g = ReplayGuard::default();
        let base = std::time::Instant::now();
        let skew = u64::try_from(CLAIM_MAX_SKEW.as_millis()).unwrap();
        let t0 = 50_000_000;
        assert_eq!(at(&g, base, b"edge", t0 + skew, t0), Freshness::Fresh);
        assert_eq!(
            at(&g, base, b"edge", t0 + skew, t0 + 2 * skew),
            Freshness::Replayed
        );
        // One millisecond later the claim's own timestamp is out of range.
        assert!(matches!(
            at(&g, base, b"edge", t0 + skew, t0 + 2 * skew + 1),
            Freshness::Skewed(_)
        ));
    }

    #[test]
    fn tags_depend_on_secret_label_and_field_boundaries() {
        let a = Secret::from_bytes(b"alpha".to_vec());
        let b = Secret::from_bytes(b"beta".to_vec());
        let t = tag(&a, "x", &[b"ab", b"c"]);
        assert!(tags_match(&t, &tag(&a, "x", &[b"ab", b"c"])));
        assert!(!tags_match(&t, &tag(&b, "x", &[b"ab", b"c"])));
        assert!(!tags_match(&t, &tag(&a, "y", &[b"ab", b"c"])));
        assert!(!tags_match(&t, &tag(&a, "x", &[b"a", b"bc"])));
        assert!(!tags_match(&t, &t[..31]));
    }
}
