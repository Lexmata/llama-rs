#!/usr/bin/env bash
#
# Run CI's own checks before pushing, against the remote build host.
#
# This exists because a hand-maintained list of cargo commands drifts from
# ci.yml, and every time it did the drift cost a failed CI round-trip on code
# that was otherwise correct:
#
#   * `cargo test --features cuda` without --release, so diagnostics-gated
#     tests compiled in anyway and the no-diagnostics arm was never exercised.
#   * The build host pinned at an older rustc than CI's `@stable`, hiding 17
#     clippy findings that only CI could see.
#   * Checking features ADDED but never features REMOVED, which is what half
#     of the feature matrix does.
#   * A stale binary left in target/ making two CLI tests pass against a
#     binary the feature set under test had never built.
#
# So the matrix is READ FROM ci.yml, not restated here. Add an entry to the
# workflow and this picks it up; that is the whole point.
#
# Usage:
#   scripts/ci-local.sh [--host HOST] [--dir DIR] [--quick] [--clean]
#
#   --quick   fmt + clippy only, skipping tests (a fast pre-commit sweep)
#   --clean   wipe the remote target/ first; slow, but the only way a check
#             that validates BINARIES means anything

set -uo pipefail

HOST="${CI_LOCAL_HOST:-spark2}"
REMOTE_DIR="${CI_LOCAL_DIR:-~/llama-rs-cilocal}"
QUICK=0
CLEAN=0
while [ $# -gt 0 ]; do
    case "$1" in
        --host) HOST="$2"; shift 2 ;;
        --dir) REMOTE_DIR="$2"; shift 2 ;;
        --quick) QUICK=1; shift ;;
        --clean) CLEAN=1; shift ;;
        -h|--help) sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

WORKFLOW=".github/workflows/ci.yml"
[ -f "$WORKFLOW" ] || { echo "no $WORKFLOW — run from the repo root" >&2; exit 2; }

remote() {
    # shellcheck disable=SC2029  # deliberate client-side expansion
    # -n is load-bearing: without it ssh consumes the caller's stdin, and
    # every `while read` loop below silently runs one iteration and stops.
    # That is not hypothetical -- the first version of this script reported
    # PASS after checking one of nine matrix entries.
    ssh -n "$HOST" "export PATH=/usr/local/cuda/bin:\$PATH; . ~/.cargo/env 2>/dev/null; cd $REMOTE_DIR && $1"
}

# ------------------------------------------------------------------- sync
echo "==> sync -> $HOST:$REMOTE_DIR"
rsync -az --exclude 'target/' --exclude '.git/' --exclude '.worktrees/' ./ "$HOST:$REMOTE_DIR/" || exit 1
if [ "$CLEAN" = 1 ]; then
    echo "    wiping remote target/ (binaries must be rebuilt to be trusted)"
    remote 'cargo clean' >/dev/null 2>&1
fi

# ---------------------------------------------------------------- toolchain
# CI uses dtolnay/rust-toolchain@stable, which is whatever stable is TODAY.
# A host behind that reports clean while CI reports lints it has never heard
# of, so this is checked first and loudly. Runs after the sync because the
# remote directory has to exist.
echo "==> toolchain"
if ! grep -q "dtolnay/rust-toolchain@stable" "$WORKFLOW"; then
    echo "    note: ci.yml no longer pins @stable; check this script's assumption"
fi
echo "    build host: $(remote 'rustc --version' 2>/dev/null || echo unreachable)"
if remote 'rustup check 2>/dev/null' | grep -q "Update available"; then
    echo "    STALE: run 'rustup update stable' on $HOST -- CI tracks @stable"
    FAILED_TOOLCHAIN=1
fi

FAILED=()
RAN=0
run_check() {
    local label="$1" cmd="$2"
    printf '    %-46s ' "$label"
    local out
    RAN=$((RAN + 1))
    out=$(remote "$cmd" 2>&1)
    if grep -qE '^error|test result: FAILED|^Diff in ' <<<"$out"; then
        echo "FAIL"
        FAILED+=("$label")
        grep -E '^error|test result: FAILED|^Diff in ' <<<"$out" | head -3 | sed 's/^/        /'
    else
        echo "ok"
    fi
}

# ------------------------------------------------------------- check job
echo "==> check job (fmt + clippy)"
run_check "cargo fmt --check" "cargo fmt --check"
run_check "cargo clippy -- -D warnings" "cargo clippy --all-targets -- -D warnings"

# --------------------------------------------------------- feature matrix
# Parsed straight out of the workflow so a new entry cannot be missed.
echo "==> feature matrix (from $WORKFLOW)"
MATRIX=$(grep -oE 'cargo_args: .*' "$WORKFLOW" | sed 's/cargo_args: //' | sed 's/[[:space:]]*$//')
[ -n "$MATRIX" ] || { echo "    could not parse cargo_args from $WORKFLOW" >&2; exit 2; }
while IFS= read -r args; do
    [ -z "$args" ] && continue
    run_check "clippy $args" "cargo clippy $args --all-targets -- -D warnings"
    [ "$QUICK" = 1 ] || run_check "test   $args" "cargo test $args --tests --lib --bins"
done <<< "$MATRIX"

# --------------------------------------------------------- gpu/compile jobs
# These have their own CI jobs; they compile here even without the hardware.
echo "==> backend compile checks"
for f in cuda hailo; do
    run_check "clippy --features $f" "cargo clippy --features $f --all-targets -- -D warnings"
done

# ------------------------------------------------------------- default tests
if [ "$QUICK" = 0 ]; then
    echo "==> default test job"
    run_check "cargo test --tests --lib --bins" "cargo test --tests --lib --bins"
    run_check "cargo test --doc" "cargo test --doc"
    run_check "cargo build --examples" "cargo build --examples"
fi

echo
EXPECTED=$(( $(wc -l <<< "$MATRIX") * (QUICK == 1 ? 1 : 2) + 4 + (QUICK == 1 ? 0 : 3) ))
if [ "$RAN" -lt "$EXPECTED" ]; then
    echo "FAIL — ran $RAN checks, expected about $EXPECTED."
    echo "  The run was truncated; do not treat this as a pass."
    exit 1
fi
if [ "${FAILED_TOOLCHAIN:-0}" = 1 ]; then
    echo "FAIL — build host toolchain is behind CI's @stable; results are not comparable."
    exit 1
fi
if [ ${#FAILED[@]} -eq 0 ]; then
    echo "PASS — $RAN checks, everything CI covers on this platform."
    [ "$CLEAN" = 0 ] && echo "note: run with --clean before trusting any check that runs a binary."
    exit 0
fi
echo "FAIL — ${#FAILED[@]} check(s):"
printf '  %s\n' "${FAILED[@]}"
exit 1
