#!/usr/bin/env bash
#
# mayhem/test.sh — RUN this repo's OWN functional test suite (already built by mayhem/build.sh).
# exit 0 = pass. EDIT per repo. PATCH-grade oracle: after an agent patches the source, the grader
# rebuilds (build.sh) then runs this. DELETE this file if the repo has no meaningful tests.
#
# IMPORTANT:
#  * Must assert BEHAVIOR/OUTPUT, not just exit status. The oracle has to check asserted values /
#    golden-output diffs / known-answer results — so a PATCH that "fixes" a bug by making the program
#    exit(0) (or any no-op) FAILS here. Running inputs and checking only "exit 0 / didn't crash" is
#    NOT a functional test (it's trivially reward-hackable) — use the project's real assertion suite.
#  * Do NOT build here — mayhem/build.sh already compiled the test suite (with the project's normal
#    flags). This script only RUNS the pre-built tests and reports counts. If the test runner is
#    missing, that's a build.sh bug — fail loudly rather than silently rebuilding.
#  * REQUIRED OUTPUT — a CTRF (https://ctrf.io) summary so Mayhem/the PATCH grader reads the counts:
#      - writes a CTRF JSON report to ${CTRF_REPORT:-$SRC/ctrf-report.json}, and
#      - prints a one-line `CTRF {...}` marker to stdout (same JSON, compact).
#    Only `results.summary` (with tests/passed/failed/pending/skipped/other) is required.
#    Use the emit_ctrf helper below; it computes tests = passed+failed+skipped and sets the exit
#    code (0 iff failed==0). Map your framework's output to passed/failed/skipped.
set -uo pipefail
[ -n "${SOURCE_DATE_EPOCH:-}" ] || unset SOURCE_DATE_EPOCH
: "${MAYHEM_JOBS:=$(nproc)}"   # build parallelism; env-overridable, falls back to nproc (use -j"$MAYHEM_JOBS")
cd "$SRC"

# emit_ctrf <tool> <passed> <failed> [skipped] [pending] [other]
# Writes a CTRF report (file + stdout `CTRF {...}` marker) and returns non-zero iff failed>0.
emit_ctrf() {
  local tool="$1" passed="$2" failed="$3" skipped="${4:-0}" pending="${5:-0}" other="${6:-0}"
  local tests=$(( passed + failed + skipped + pending + other ))
  cat > "${CTRF_REPORT:-$SRC/ctrf-report.json}" <<JSON
{
  "results": {
    "tool": { "name": "$tool" },
    "summary": {
      "tests": $tests,
      "passed": $passed,
      "failed": $failed,
      "pending": $pending,
      "skipped": $skipped,
      "other": $other
    }
  }
}
JSON
  printf 'CTRF {"results":{"tool":{"name":"%s"},"summary":{"tests":%d,"passed":%d,"failed":%d,"pending":%d,"skipped":%d,"other":%d}}}\n' \
    "$tool" "$tests" "$passed" "$failed" "$pending" "$skipped" "$other"
  [ "$failed" -eq 0 ]
}

# Runs ggml's own test programs (built by build.sh into build-tests/bin with normal flags). Each
# upstream test checks its computed tensors against expected values and exits non-zero on a
# mismatch; the ones that print a report must print it (an empty report means it did not run). simple-ctx is a
# known-answer check: its 4x2 * (3x2)^T matrix product must print the exact expected values.
BIN="$SRC/build-tests/bin"
[ -x "$BIN/simple-ctx" ] || { echo "missing $BIN/simple-ctx — build.sh did not build the suite" >&2; exit 2; }
passed=0; failed=0
# Upstream registers 21 tests (tests/CMakeLists.txt); 18 run here. Left out on purpose:
#  - test-quantize-perf: a benchmark; it times kernels and asserts nothing.
#  - test-opt: upstream CI skips it in debug and low-perf release runs (ci/run.sh:164,195).
#  - test-backend-ops: with no arguments it prints "Skipping CPU backend", so on this CPU-only build it tests nothing.
# These print their report; the silent ones (test-cont test-pool test-rel-pos test-conv-transpose
# test-customop) only signal through their exit status.
LOUD="test-arange test-dup test-roll test-pad-reflect-1d test-conv1d test-conv2d test-conv-transpose-1d
      test-timestep_embedding test-quantize-fns test-interpolate test-conv2d-dw"
SILENT="test-cont test-pool test-rel-pos test-conv-transpose test-customop"
# test-conv1d-dw-c1/-c2 always return 0 (tests/test-conv1d-dw-c*.cpp), so their verdict is the
# printed PASSED/FAILED: they pass only when the output says PASSED and never FAILED.
VERDICT="test-conv1d-dw-c1 test-conv1d-dw-c2"
for t in $LOUD $SILENT $VERDICT; do
  case " $SILENT " in *" $t "*) loud=0 ;; *) loud=1 ;; esac
  [ -x "$BIN/$t" ] || { echo "missing $BIN/$t" >&2; failed=$((failed+1)); continue; }
  out=$( "$BIN/$t" 2>&1 ); rc=$?
  verdict_ok=1
  case " $VERDICT " in *" $t "*)
    { printf '%s' "$out" | grep -q PASSED && ! printf '%s' "$out" | grep -q FAILED; } || verdict_ok=0 ;;
  esac
  if [ $rc -eq 0 ] && [ $verdict_ok -eq 1 ] && { [ $loud -eq 0 ] || [ -n "$out" ]; }; then passed=$((passed+1)); echo "PASS $t"
  else failed=$((failed+1)); echo "FAIL $t (rc=$rc)"; printf '%s\n' "$out" | tail -20; fi
done
out=$( "$BIN/simple-ctx" 2>/dev/null ); rc=$?
if [ $rc -eq 0 ] && printf '%s\n' "$out" | grep -q 'mul mat (4 x 3)' \
   && printf '%s\n' "$out" | grep -q ' 60.00 55.00 50.00 110.00' \
   && printf '%s\n' "$out" | grep -q ' 90.00 54.00 54.00 126.00' \
   && printf '%s\n' "$out" | grep -q ' 42.00 29.00 28.00 64.00 \]'; then
  passed=$((passed+1)); echo "PASS simple-ctx"
else failed=$((failed+1)); echo "FAIL simple-ctx (rc=$rc)"; printf '%s\n' "$out"; fi

emit_ctrf "ggml-tests" "$passed" "$failed" 0
