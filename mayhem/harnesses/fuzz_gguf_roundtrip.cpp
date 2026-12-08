// GGUF read -> write -> read round trip (src/gguf.cpp writer + setters).
// Parse the input with gguf_init_from_buffer (tensor data loaded); if it is a valid GGUF,
// copy every KV pair into a fresh context with gguf_set_kv and every tensor with
// gguf_add_tensor, serialize it with gguf_write_to_file_ptr (meta + data), parse that output
// again and require the round trip to preserve keys, value types, tensor names, shapes,
// types and data. A mismatch is a writer/reader bug and traps.
#include "ggml.h"
#include "gguf.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void noop_log(enum ggml_log_level, const char *, void *) {}

extern "C" int LLVMFuzzerInitialize(int *, char ***) {
    ggml_log_set(noop_log, nullptr);  // set once, never changed by an input
    return 0;
}

// gguf_init_from_reader sizes the tensor-data ggml_context from the sizes the header declares and
// allocates it BEFORE reading the blob (src/gguf.cpp, "load the tensor data only if requested"); a
// header declaring more data than the input holds then fails reading the blob anyway. ggml_init
// reports a failed allocation by returning NULL, which the reader handles, but under ASan an
// oversized request aborts instead of returning NULL. So the no_alloc=false load runs only when
// the data section the header declares (as reported by the metadata-only parse) fits in the input.
static bool data_fits(const struct gguf_context * g, size_t size) {
    const size_t align = gguf_get_alignment(g);
    size_t need = gguf_get_data_offset(g);
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const size_t n = gguf_get_tensor_size(g, i);
        if (n > size || need > size) return false;
        need += (n + align - 1) / align * align;
    }
    return need <= size;
}

// Known upstream behaviour, not re-reported here: gguf_set_kv / gguf_set_val_u32 of
// "general.alignment" only validates the value (gguf_check_reserved_keys, src/gguf.cpp); it never
// updates ctx->alignment, and gguf.h has no setter for it. A context from gguf_init_empty() therefore
// lays out (gguf_add_tensor) and writes tensor data with GGUF_DEFAULT_ALIGNMENT while its KV says
// otherwise, and the output does not parse again. Only the reader sets ctx->alignment from the KV,
// so for a non-default alignment the destination is created the way the reader would: by parsing a
// tensor-less GGUF v3 header whose one KV is general.alignment. The round trip then checks that the
// writer reproduces what it was given, at the input's own alignment.
static struct gguf_context * make_dst(size_t align) {
    if (align == GGUF_DEFAULT_ALIGNMENT) return gguf_init_empty();
    static const char key[] = GGUF_KEY_GENERAL_ALIGNMENT;
    uint8_t hdr[4 + 4 + 8 + 8 + 8 + sizeof(key) - 1 + 4 + 4];
    uint8_t * p = hdr;
    auto put = [&p](const void * v, size_t n) { memcpy(p, v, n); p += n; };
    const uint32_t version = 3, type = GGUF_TYPE_UINT32, val = (uint32_t) align;
    const int64_t n_tensors = 0, n_kv = 1;
    const uint64_t key_len = sizeof(key) - 1;
    put(GGUF_MAGIC, 4); put(&version, 4); put(&n_tensors, 8); put(&n_kv, 8);
    put(&key_len, 8); put(key, key_len); put(&type, 4); put(&val, 4);
    struct gguf_init_params pd = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
    return gguf_init_from_buffer(hdr, (size_t) (p - hdr), pd);
}

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "roundtrip mismatch: %s (line %d)\n", #c, __LINE__); abort(); } } while (0)

extern "C" int LLVMFuzzerTestOneInput(const uint8_t * data, size_t size) {
    {
        struct gguf_init_params pm = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
        struct gguf_context * meta = gguf_init_from_buffer(data, size, pm);
        if (meta == nullptr) return 0;
        const bool fits = data_fits(meta, size);
        gguf_free(meta);
        if (!fits) return 0;
    }
    struct ggml_context * ctx = nullptr;
    struct gguf_init_params p = { /*no_alloc =*/ false, /*ctx =*/ &ctx };
    struct gguf_context * src = gguf_init_from_buffer(data, size, p);
    if (src == nullptr) {
        if (ctx) ggml_free(ctx);
        return 0;
    }

    struct gguf_context * dst = make_dst(gguf_get_alignment(src));
    CHECK(dst != nullptr);
    gguf_set_kv(dst, src);
    CHECK(gguf_get_alignment(dst) == gguf_get_alignment(src));
    const int64_t n_t = gguf_get_n_tensors(src);
    for (int64_t i = 0; i < n_t; ++i) {
        struct ggml_tensor * t = ggml_get_tensor(ctx, gguf_get_tensor_name(src, i));
        CHECK(t != nullptr);
        gguf_add_tensor(dst, t);
    }

    char * out = nullptr;
    size_t out_size = 0;
    FILE * f = open_memstream(&out, &out_size);
    CHECK(f != nullptr);
    const bool ok = gguf_write_to_file_ptr(dst, f, /*only_meta =*/ false);
    fclose(f);
    CHECK(ok);
    CHECK(gguf_get_meta_size(dst) <= out_size);

    struct ggml_context * ctx2 = nullptr;
    struct gguf_init_params p2 = { /*no_alloc =*/ false, /*ctx =*/ &ctx2 };
    struct gguf_context * back = gguf_init_from_buffer(out, out_size, p2);
    CHECK(back != nullptr);

    CHECK(gguf_get_n_kv(back) == gguf_get_n_kv(src));
    CHECK(gguf_get_n_tensors(back) == n_t);
    for (int64_t i = 0; i < gguf_get_n_kv(src); ++i) {
        const int64_t j = gguf_find_key(back, gguf_get_key(src, i));
        CHECK(j >= 0);
        const enum gguf_type t = gguf_get_kv_type(src, i);
        CHECK(gguf_get_kv_type(back, j) == t);
        if (t == GGUF_TYPE_STRING) {
            CHECK(strcmp(gguf_get_val_str(src, i), gguf_get_val_str(back, j)) == 0);
        } else if (t == GGUF_TYPE_ARRAY) {
            const enum gguf_type at = gguf_get_arr_type(src, i);
            CHECK(gguf_get_arr_type(back, j) == at);
            const size_t n = gguf_get_arr_n(src, i);
            CHECK(gguf_get_arr_n(back, j) == n);
            if (at == GGUF_TYPE_STRING) {
                for (size_t k = 0; k < n; ++k) CHECK(strcmp(gguf_get_arr_str(src, i, k), gguf_get_arr_str(back, j, k)) == 0);
            }
        }
    }
    for (int64_t i = 0; i < n_t; ++i) {
        const char * name = gguf_get_tensor_name(src, i);
        const int64_t j = gguf_find_tensor(back, name);
        CHECK(j >= 0);
        CHECK(gguf_get_tensor_type(back, j) == gguf_get_tensor_type(src, i));
        CHECK(memcmp(gguf_get_tensor_ne(back, j), gguf_get_tensor_ne(src, i), GGML_MAX_DIMS * sizeof(int64_t)) == 0);
        struct ggml_tensor * a = ggml_get_tensor(ctx, name);
        struct ggml_tensor * b = ggml_get_tensor(ctx2, name);
        CHECK(b != nullptr && ggml_nbytes(a) == ggml_nbytes(b));
        if (ggml_nbytes(a) > 0) CHECK(memcmp(a->data, b->data, ggml_nbytes(a)) == 0);
    }

    gguf_free(back);
    ggml_free(ctx2);
    free(out);
    gguf_free(dst);
    gguf_free(src);
    ggml_free(ctx);
    return 0;
}
