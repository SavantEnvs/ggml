// Fuzz the example programs' shared vocabulary loader and tokenizer (examples/common.cpp):
// gpt_vocab_init() reads an encoder.json-style vocabulary with the hand-written json_parse()
// (string escapes, \u sequences, integer values), then gpt_tokenize() splits and greedily
// tokenizes a prompt against that vocabulary (the gpt-2 / gpt-j examples' input path).
// Input: <vocab json> [0x00 <prompt text>]. gpt_vocab_init only takes a path, so the vocabulary is
// written to a private temp file: mkstemp under $TMPDIR (fallback /tmp), unlinked at once so nothing
// is left behind even if the process crashes, and read back through /proc/self/fd/<fd>. The file is
// truncated and rewritten for every input, so it holds only that input's vocabulary.
#include "common.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>

static int g_fd = -1;
static std::string g_path;

extern "C" int LLVMFuzzerInitialize(int *, char ***) {
    const char * tmp = getenv("TMPDIR");
    std::string tmpl = std::string(tmp && *tmp ? tmp : "/tmp") + "/fuzz_gpt_vocab.XXXXXX";
    g_fd = mkstemp(&tmpl[0]);
    if (g_fd < 0) { perror("mkstemp"); abort(); }
    unlink(tmpl.c_str());
    g_path = "/proc/self/fd/" + std::to_string(g_fd);
    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t * data, size_t size) {
    const uint8_t * nul = (const uint8_t *) memchr(data, 0, size);
    const size_t json_len = nul ? (size_t) (nul - data) : size;
    if (ftruncate(g_fd, 0) != 0) { perror("ftruncate"); abort(); }
    for (size_t off = 0; off < json_len;) {
        const ssize_t n = pwrite(g_fd, data + off, json_len - off, (off_t) off);
        if (n <= 0) { perror("pwrite"); abort(); }
        off += (size_t) n;
    }

    gpt_vocab vocab;
    if (!gpt_vocab_init(g_path, vocab)) return 0;
    std::string text;
    if (nul) text.assign((const char *) nul + 1, size - json_len - 1);
    std::vector<gpt_vocab::id> ids = gpt_tokenize(vocab, text);
    return ids.size() > text.size() ? 0 : 0;
}
