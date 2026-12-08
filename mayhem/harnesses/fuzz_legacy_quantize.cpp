// Fuzz the example programs' legacy "ggml" tensor-stream quantizer (examples/common-ggml.cpp,
// ggml_common_quantize_0), the code gpt-2-quantize / gpt-j-quantize / the other *-quantize tools run
// on the tensor section of an untrusted model file: per record n_dims, name length, ttype, ne[],
// name, data; 2-D F32/F16 tensors whose name matches gpt-2-quantize's regexes are quantized with
// ggml_quantize_chunk (src/ggml-quants.c), everything else is copied through.
// Input: <1 byte: target quantization type> <tensor stream>. The type byte picks one of the ftypes
// ggml_common_quantize_0 accepts (the tool's command-line argument). The stream is written to a
// private temp file (mkstemp under $TMPDIR, unlinked at once, read through /proc/self/fd/<fd>)
// because the function reads a std::ifstream; the output goes to /dev/null.
#include "ggml.h"
#include "common-ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

static int g_fd = -1;
static std::string g_path;

static void noop_log(enum ggml_log_level, const char *, void *) {}

extern "C" int LLVMFuzzerInitialize(int *, char ***) {
    ggml_log_set(noop_log, nullptr);  // set once, never changed by an input
    const char * tmp = getenv("TMPDIR");
    std::string tmpl = std::string(tmp && *tmp ? tmp : "/tmp") + "/fuzz_legacy_quantize.XXXXXX";
    g_fd = mkstemp(&tmpl[0]);
    if (g_fd < 0) { perror("mkstemp"); abort(); }
    unlink(tmpl.c_str());
    g_path = "/proc/self/fd/" + std::to_string(g_fd);
    return 0;
}

// ggml_common_quantize_0 sizes its buffers from the record header before reading the data:
// std::string name(length) and data_u8/data_f32/work.resize(nelements[*bpe]). A declared size the
// stream cannot hold only makes the following read fail, but under ASan the oversized allocation
// aborts first (allocation-size-too-big) instead of throwing std::bad_alloc. So the stream is
// accepted only when every record's declared name length and element count fit in the input. The
// walk stops (accepting the input) at a record with n_dims > 4 so the function's own handling of
// that record (ne[4]) is fuzzed unchanged.
// The walk mirrors the function's reads, including short reads at the end of the stream (an
// std::istream::read that hits EOF keeps the bytes it got, and the record is still sized from them).
static bool sizes_fit(const uint8_t * p, size_t n) {
    size_t pos = 0;
    bool eof = false;
    auto rd = [&](void * dst, size_t k) {
        const size_t got = k < n - pos ? k : n - pos;
        memcpy(dst, p + pos, got);
        pos += got;
        if (got < k) eof = true;
    };
    while (true) {
        int32_t n_dims = 0, length = 0, ttype = 0;
        rd(&n_dims, 4); rd(&length, 4); rd(&ttype, 4);
        if (eof) return true;
        if (n_dims > 4) return true;
        int64_t nelements = 1;
        int32_t ne[4] = { 1, 1, 1, 1 };
        for (int i = 0; i < n_dims; ++i) {
            rd(&ne[i], 4);
            nelements *= ne[i];
            if (nelements > (int64_t) n || nelements < -(int64_t) n) return false;
        }
        if (length < 0 || (size_t) length > n) return false;
        if (nelements < 0 || (size_t) nelements * sizeof(float) > n) return false;
        const size_t skip_name = (size_t) length < n - pos ? (size_t) length : n - pos;
        pos += skip_name;
        if (skip_name < (size_t) length) return true;  // EOF: the next header read ends the loop
        const size_t data = (size_t) nelements * (ttype == 0 ? sizeof(float) : sizeof(uint16_t));
        if (data > n - pos) return true;
        pos += data;
    }
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t * data, size_t size) {
    static const ggml_ftype kTypes[] = {
        GGML_FTYPE_MOSTLY_Q4_0, GGML_FTYPE_MOSTLY_Q4_1, GGML_FTYPE_MOSTLY_Q5_0, GGML_FTYPE_MOSTLY_Q5_1,
        GGML_FTYPE_MOSTLY_Q8_0, GGML_FTYPE_MOSTLY_Q2_K, GGML_FTYPE_MOSTLY_Q3_K, GGML_FTYPE_MOSTLY_Q4_K,
        GGML_FTYPE_MOSTLY_Q5_K, GGML_FTYPE_MOSTLY_Q6_K,
    };
    if (size < 1) return -1;
    const ggml_ftype ftype = kTypes[data[0] % (sizeof(kTypes) / sizeof(kTypes[0]))];
    data++; size--;
    if (!sizes_fit(data, size)) return -1;

    if (ftruncate(g_fd, 0) != 0) { perror("ftruncate"); abort(); }
    for (size_t off = 0; off < size;) {
        const ssize_t n = pwrite(g_fd, data + off, size - off, (off_t) off);
        if (n <= 0) { perror("pwrite"); abort(); }
        off += (size_t) n;
    }

    // gpt-2-quantize's tensor-name regexes (examples/gpt-2/quantize.cpp).
    static const std::vector<std::string> to_quant = {
        "model/wte",
        "model/lm_head",
        "model/h.*/attn/c_attn/w",
        "model/h.*/attn/c_proj/w",
        "model/h.*/mlp/c_fc/w",
        "model/h.*/mlp/c_proj/w",
    };
    std::ifstream finp(g_path, std::ios::binary);
    std::ofstream fout("/dev/null", std::ios::binary);
    if (!finp || !fout) { perror("open"); abort(); }
    ggml_common_quantize_0(finp, fout, ftype, to_quant, {});
    return 0;
}
