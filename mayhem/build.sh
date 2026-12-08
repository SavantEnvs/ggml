#!/usr/bin/env bash
# mayhem/build.sh — build ggml's fuzz harnesses (sanitized) and the functional suite (normal flags).
set -euo pipefail
[ -n "${SOURCE_DATE_EPOCH:-}" ] || unset SOURCE_DATE_EPOCH

: "${SANITIZER_FLAGS=-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer}"
: "${DEBUG_FLAGS:=-g -gdwarf-3}"
: "${CC:=clang}" ; : "${CXX:=clang++}" ; : "${LIB_FUZZING_ENGINE:=-fsanitize=fuzzer}"
: "${MAYHEM_JOBS:=$(nproc)}"
: "${COVERAGE_FLAGS=}"
export SANITIZER_FLAGS DEBUG_FLAGS CC CXX LIB_FUZZING_ENGINE MAYHEM_JOBS COVERAGE_FLAGS

cd "$SRC"

# UBSan's -fsanitize=function is relaxed (only that check): ggml-cpu dispatches every vec_dot
# kernel through one generic function-pointer type (ggml_vec_dot_t, src/ggml-cpu/ggml-cpu.c), so the
# check fires on the first mul_mat of any input. ASan and the rest of UBSan stay on and halting.
SAN="$SANITIZER_FLAGS${SANITIZER_FLAGS:+ -fno-sanitize=function}"

# Common CPU-only, static, portable configuration (no ccache, no OpenMP, no -march=native).
COMMON=(-DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_CCACHE=OFF
        -DGGML_BACKEND_DL=OFF -DGGML_CPU_ALL_VARIANTS=OFF)

# 1) ggml itself, instrumented (ASan+UBSan halting, SanCov for libFuzzer), DWARF 3.
#    The per-config flags are pinned so CMake's Release defaults (-O3 -DNDEBUG) don't apply.
FUZZ_FLAGS="$SAN $DEBUG_FLAGS -fsanitize=fuzzer-no-link"
cmake -S . -B build-fuzz "${COMMON[@]}" -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_FLAGS="$FUZZ_FLAGS" -DCMAKE_CXX_FLAGS="$FUZZ_FLAGS" \
      -DCMAKE_C_FLAGS_RELEASE="-O1" -DCMAKE_CXX_FLAGS_RELEASE="-O1" \
      -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DGGML_RPC=ON
cmake --build build-fuzz -j"$MAYHEM_JOBS" --target ggml ggml-base ggml-cpu ggml-rpc

LIBS=(build-fuzz/src/libggml.a build-fuzz/src/ggml-rpc/libggml-rpc.a build-fuzz/src/libggml-cpu.a build-fuzz/src/libggml-base.a -lpthread -lm)

# 2) Harnesses: libFuzzer binary + standalone run-once reproducer each, both with lsan_off.
mkdir -p build-fuzz/mayhem
$CXX $SAN $DEBUG_FLAGS -c mayhem/lsan_off.cc -o build-fuzz/mayhem/lsan_off.o
$CC $SAN $DEBUG_FLAGS -c "$STANDALONE_FUZZ_MAIN" -o build-fuzz/mayhem/standalone_main.o
for h in fuzz_gguf fuzz_gguf_roundtrip fuzz_cpu_ops fuzz_rpc_server; do
  $CXX -std=c++17 $SAN $DEBUG_FLAGS -Iinclude -c "mayhem/harnesses/$h.cpp" -o "build-fuzz/mayhem/$h.o"
  $CXX $SAN $DEBUG_FLAGS $LIB_FUZZING_ENGINE "build-fuzz/mayhem/$h.o" build-fuzz/mayhem/lsan_off.o \
       "${LIBS[@]}" -o "/mayhem/$h"
  $CXX $SAN $DEBUG_FLAGS build-fuzz/mayhem/standalone_main.o "build-fuzz/mayhem/$h.o" \
       build-fuzz/mayhem/lsan_off.o "${LIBS[@]}" -o "/mayhem/$h-standalone"
done

# The example programs' vocabulary loader/tokenizer (examples/common.cpp), instrumented the same way.
$CXX -std=c++17 $SAN $DEBUG_FLAGS -fsanitize=fuzzer-no-link -Iinclude -Iexamples -c examples/common.cpp \
     -o build-fuzz/mayhem/examples_common.o
$CXX -std=c++17 $SAN $DEBUG_FLAGS -Iinclude -Iexamples -c mayhem/harnesses/fuzz_gpt_vocab.cpp \
     -o build-fuzz/mayhem/fuzz_gpt_vocab.o
$CXX $SAN $DEBUG_FLAGS $LIB_FUZZING_ENGINE build-fuzz/mayhem/fuzz_gpt_vocab.o build-fuzz/mayhem/examples_common.o \
     build-fuzz/mayhem/lsan_off.o "${LIBS[@]}" -o /mayhem/fuzz_gpt_vocab
$CXX $SAN $DEBUG_FLAGS build-fuzz/mayhem/standalone_main.o build-fuzz/mayhem/fuzz_gpt_vocab.o \
     build-fuzz/mayhem/examples_common.o build-fuzz/mayhem/lsan_off.o "${LIBS[@]}" -o /mayhem/fuzz_gpt_vocab-standalone

# The example programs' legacy tensor-stream quantizer (examples/common-ggml.cpp), instrumented the same way.
$CXX -std=c++17 $SAN $DEBUG_FLAGS -fsanitize=fuzzer-no-link -Iinclude -Iexamples -c examples/common-ggml.cpp \
     -o build-fuzz/mayhem/examples_common_ggml.o
$CXX -std=c++17 $SAN $DEBUG_FLAGS -Iinclude -Iexamples -c mayhem/harnesses/fuzz_legacy_quantize.cpp \
     -o build-fuzz/mayhem/fuzz_legacy_quantize.o
$CXX $SAN $DEBUG_FLAGS $LIB_FUZZING_ENGINE build-fuzz/mayhem/fuzz_legacy_quantize.o build-fuzz/mayhem/examples_common_ggml.o \
     build-fuzz/mayhem/lsan_off.o "${LIBS[@]}" -o /mayhem/fuzz_legacy_quantize
$CXX $SAN $DEBUG_FLAGS build-fuzz/mayhem/standalone_main.o build-fuzz/mayhem/fuzz_legacy_quantize.o \
     build-fuzz/mayhem/examples_common_ggml.o build-fuzz/mayhem/lsan_off.o "${LIBS[@]}" -o /mayhem/fuzz_legacy_quantize-standalone

# 3) Functional suite with the project's NORMAL flags: upstream's tests + the simple-ctx example
#    (its matrix product is the known-answer check in test.sh).
cmake -S . -B build-tests "${COMMON[@]}" -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_FLAGS="$COVERAGE_FLAGS" -DCMAKE_CXX_FLAGS="$COVERAGE_FLAGS" \
      -DGGML_BUILD_TESTS=ON -DGGML_BUILD_EXAMPLES=ON
cmake --build build-tests -j"$MAYHEM_JOBS" --target simple-ctx \
      test-arange test-dup test-cont test-pool test-rel-pos test-roll test-pad-reflect-1d \
      test-conv1d test-conv2d test-conv-transpose test-conv-transpose-1d test-timestep_embedding \
      test-customop test-quantize-fns test-interpolate test-conv2d-dw test-conv1d-dw-c1 test-conv1d-dw-c2
