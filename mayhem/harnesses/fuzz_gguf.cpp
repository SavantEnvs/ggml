// Fuzz the GGUF model-file parser (src/gguf.cpp) through its public entry point
// gguf_init_from_buffer, the same reader gguf_init_from_file/_file_ptr/_callback use.
// Both modes are exercised: no_alloc=true (metadata only) and no_alloc=false (tensor data
// is loaded into a ggml_context). Every accessor of the parsed context is then walked.
#include "ggml.h"
#include "gguf.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

static void noop_log(enum ggml_log_level, const char *, void *) {}

extern "C" int LLVMFuzzerInitialize(int *, char ***) {
    // Read-only after this point: the parser logs every rejected input to stderr.
    ggml_log_set(noop_log, nullptr);
    return 0;
}

static volatile size_t sink;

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

static void walk(const struct gguf_context * g) {
    sink += gguf_get_version(g) + gguf_get_alignment(g) + gguf_get_data_offset(g);
    const int64_t n_kv = gguf_get_n_kv(g);
    for (int64_t i = 0; i < n_kv; ++i) {
        const char * key = gguf_get_key(g, i);
        sink += strlen(key);
        if (gguf_find_key(g, key) != i) __builtin_trap();
        const enum gguf_type t = gguf_get_kv_type(g, i);
        switch (t) {
            case GGUF_TYPE_UINT8:   sink += gguf_get_val_u8(g, i); break;
            case GGUF_TYPE_INT8:    sink += gguf_get_val_i8(g, i); break;
            case GGUF_TYPE_UINT16:  sink += gguf_get_val_u16(g, i); break;
            case GGUF_TYPE_INT16:   sink += gguf_get_val_i16(g, i); break;
            case GGUF_TYPE_UINT32:  sink += gguf_get_val_u32(g, i); break;
            case GGUF_TYPE_INT32:   sink += gguf_get_val_i32(g, i); break;
            case GGUF_TYPE_FLOAT32: sink += gguf_get_val_f32(g, i) != 0; break;
            case GGUF_TYPE_UINT64:  sink += gguf_get_val_u64(g, i); break;
            case GGUF_TYPE_INT64:   sink += gguf_get_val_i64(g, i); break;
            case GGUF_TYPE_FLOAT64: sink += gguf_get_val_f64(g, i) != 0; break;
            case GGUF_TYPE_BOOL:    sink += gguf_get_val_bool(g, i); break;
            case GGUF_TYPE_STRING:  sink += strlen(gguf_get_val_str(g, i)); break;
            case GGUF_TYPE_ARRAY: {
                const enum gguf_type at = gguf_get_arr_type(g, i);
                const size_t n = gguf_get_arr_n(g, i);
                if (at == GGUF_TYPE_STRING) {
                    for (size_t j = 0; j < n; ++j) sink += strlen(gguf_get_arr_str(g, i, j));
                } else if (n > 0) {
                    const uint8_t * d = (const uint8_t *) gguf_get_arr_data(g, i);
                    sink += d[0];
                }
                sink += strlen(gguf_type_name(at));
                break;
            }
            default: break;
        }
        if (t != GGUF_TYPE_ARRAY && t != GGUF_TYPE_STRING) sink += (size_t) gguf_get_val_data(g, i);
    }
    const int64_t n_t = gguf_get_n_tensors(g);
    for (int64_t i = 0; i < n_t; ++i) {
        const char * name = gguf_get_tensor_name(g, i);
        if (gguf_find_tensor(g, name) != i) __builtin_trap();
        const int64_t * ne = gguf_get_tensor_ne(g, i);
        sink += gguf_get_tensor_offset(g, i) + gguf_get_tensor_size(g, i) + (size_t) ne[0] +
                (size_t) gguf_get_tensor_type(g, i);
    }
    const size_t meta = gguf_get_meta_size(g);
    uint8_t * buf = new uint8_t[meta];
    gguf_get_meta_data(g, buf);
    sink += buf[0];
    delete[] buf;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t * data, size_t size) {
    bool fits = false;
    for (int no_alloc = 1; no_alloc >= 0; --no_alloc) {
        if (!no_alloc && !fits) break;
        struct ggml_context * ctx = nullptr;
        struct gguf_init_params params = { /*no_alloc =*/ (bool) no_alloc, /*ctx =*/ &ctx };
        struct gguf_context * g = gguf_init_from_buffer(data, size, params);
        if (g == nullptr) {
            if (ctx) ggml_free(ctx);
            return 0;
        }
        walk(g);
        if (no_alloc) fits = data_fits(g, size);
        if (ctx) {
            for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
                sink += ggml_nbytes(t);
                if (!no_alloc && t->data && ggml_nbytes(t) > 0) sink += ((const uint8_t *) t->data)[ggml_nbytes(t) - 1];
            }
            ggml_free(ctx);
        }
        gguf_free(g);
    }
    return 0;
}
