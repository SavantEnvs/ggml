// Fuzz the CPU backend's op kernels through the public graph API (ggml.h + ggml-cpu.h):
// the input picks tensor shapes/types, row indices and values, plus a short program of ops
// that is built into a graph and run with ggml_graph_compute_with_ctx on one thread.
// Always included: ggml_get_rows and ggml_get_rows_back (src/ggml-cpu/ops.cpp).
//
// Input layout:
//   [0] flags: bit0 = source tensor F16 (else F32)
//   [1] ne0-1 (mod 16), [2] ne1-1 (mod 16), [3] ne2-1 (mod 4), [4] n_idx-1 (mod 16)
//   then n_idx little-endian int32 row indices, then the op program (one byte per op),
//   any remaining bytes seed the tensor values.
// Precondition (library contract): get_rows / get_rows_back abort via
// GGML_ASSERT(i01 >= 0 && i01 < ne01) / GGML_ASSERT(r >= 0 && r < dst->ne[1])
// (src/ggml-cpu/ops.cpp) on an out-of-range row, so such inputs are rejected with -1.
// Every other op is only built when ggml.h's own shape predicates allow it
// (ggml_can_repeat, ggml_is_transposed).
// Arena contract: with no_alloc=false every tensor's data comes from the context's fixed memory
// pool, and ggml_new_object aborts (src/ggml.c, "not enough space in the context's memory pool")
// when the caller made it too small. Sizing it is the caller's job, so before each op the harness
// bounds the bytes that step can allocate (clamp + op output + an F16->F32 copy) and stops adding
// ops when they would not fit in ggml_get_mem_size - ggml_used_mem. The compute work buffer is
// allocated outside the arena (ggml_graph_plan + ggml_graph_compute, ggml-cpu.h).
#include "ggml.h"
#include "ggml-cpu.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>

static void noop_log(enum ggml_log_level, const char *, void *) {}

extern "C" int LLVMFuzzerInitialize(int *, char ***) {
    ggml_log_set(noop_log, nullptr);
    ggml_cpu_init();
    return 0;
}

static void fill(struct ggml_tensor * t, const uint8_t * vals, size_t nvals, size_t & pos) {
    const int64_t n = ggml_nelements(t);
    for (int64_t i = 0; i < n; ++i) {
        const float v = nvals ? (float) (int8_t) vals[(pos++) % nvals] / 16.0f : (float) (i % 7) - 3.0f;
        if (t->type == GGML_TYPE_F16) {
            ((ggml_fp16_t *) t->data)[i] = ggml_fp32_to_fp16(v);
        } else {
            ((float *) t->data)[i] = v;
        }
    }
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t * data, size_t size) {
    if (size < 5) return -1;
    const bool f16 = data[0] & 1;
    const int64_t ne0 = 1 + data[1] % 16, ne1 = 1 + data[2] % 16, ne2 = 1 + data[3] % 4;
    const int64_t n_idx = 1 + data[4] % 16;
    size_t off = 5;
    if (size < off + 4 * (size_t) n_idx) return -1;
    std::vector<int32_t> idx(n_idx);
    memcpy(idx.data(), data + off, 4 * n_idx);
    off += 4 * n_idx;
    for (int32_t r : idx) {
        if (r < 0 || r >= ne1) return -1;  // see precondition above
    }
    const size_t n_prog = off < size ? (data[off++] % 17) : 0;
    const uint8_t * prog = data + off;
    const size_t prog_len = (size - off) < n_prog ? (size - off) : n_prog;
    off += prog_len;
    const uint8_t * vals = data + off;
    const size_t nvals = size - off;

    struct ggml_init_params ip = { /*mem_size =*/ 32 * 1024 * 1024, /*mem_buffer =*/ nullptr, /*no_alloc =*/ false };
    struct ggml_context * ctx = ggml_init(ip);
    if (!ctx) return 0;

    size_t vpos = 0;
    struct ggml_tensor * a = ggml_new_tensor_3d(ctx, f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, ne0, ne1, ne2);
    fill(a, vals, nvals, vpos);
    struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_idx, ne2);
    for (int64_t j = 0; j < ne2; ++j)
        for (int64_t i = 0; i < n_idx; ++i) ((int32_t *) ids->data)[j * n_idx + i] = idx[i];
    struct ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    fill(b, vals, nvals, vpos);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);

    // get_rows: [ne0, ne1, ne2] x I32[n_idx, ne2] -> F32 [ne0, n_idx, ne2]
    struct ggml_tensor * cur = ggml_get_rows(ctx, a, ids);
    // get_rows_back on a 2D slice: grad [ne0, n_idx] scattered into rows of a [ne0, ne1] matrix
    struct ggml_tensor * ids1 = ggml_view_1d(ctx, ids, n_idx, 0);
    struct ggml_tensor * grad = ggml_new_tensor_2d(ctx, f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, ne0, n_idx);
    fill(grad, vals, nvals, vpos);
    struct ggml_tensor * back = ggml_get_rows_back(ctx, grad, ids1, b);
    ggml_build_forward_expand(gf, back);

    for (size_t k = 0; k < prog_len; ++k) {
        if (ggml_nelements(cur) > 4096) break;  // keep every graph small (and fast)
        {
            // Upper bound on the output elements of whichever op this byte selects.
            const int64_t n = ggml_nelements(cur);
            int64_t m = n;
            switch (prog[k] % 20) {
                case 11: m = cur->ne[1] * cur->ne[1] * cur->ne[2] * cur->ne[3]; break;   // mul_mat(cur, cur)
                case 13: m = 2 * n; break;                                               // concat
                case 14: m = (cur->ne[0] + 2) * (cur->ne[1] + 1) * cur->ne[2] * cur->ne[3]; break;  // pad
            }
            m = std::max(m, n);
            // clamp (n) + op output (m) + F16 dst/F32 copy (m + m), as F32, plus object/tensor headers
            const size_t need = (size_t) (n + 3 * m) * sizeof(float) + 8 * ggml_tensor_overhead() + 4096;
            if (need > ggml_get_mem_size(ctx) - ggml_used_mem(ctx)) break;  // see arena contract above
        }
        // The CPU kernels assert(!isinf(x) / !isnan(x)) on their inputs (src/ggml-cpu/ops.cpp, vec.h):
        // finite inputs are part of their contract. Clamping every op's input to [-16, 16] keeps
        // repeated mul/sqr/mul_mat chains finite (also in F16) without constraining shapes.
        cur = ggml_clamp(ctx, cur, -16.0f, 16.0f);
        struct ggml_tensor * nxt = nullptr;
        switch (prog[k] % 20) {
            case 0:  nxt = ggml_add(ctx, cur, cur); break;
            case 1:  nxt = ggml_mul(ctx, cur, cur); break;
            case 2:  nxt = ggml_scale(ctx, cur, 0.5f); break;
            case 3:  nxt = ggml_soft_max(ctx, cur); break;
            case 4:  nxt = ggml_norm(ctx, cur, 1e-5f); break;
            case 5:  nxt = ggml_rms_norm(ctx, cur, 1e-5f); break;
            case 6:  nxt = ggml_sqr(ctx, cur); break;
            case 7:  nxt = ggml_gelu(ctx, cur); break;
            case 8:  nxt = ggml_silu(ctx, cur); break;
            case 9:  nxt = ggml_cont(ctx, ggml_transpose(ctx, cur)); break;
            case 10: nxt = ggml_sum_rows(ctx, cur); break;
            // ggml_mul_mat asserts ggml_can_mul_mat (same ne0, broadcastable ne2/ne3) and !ggml_is_transposed(a);
            // both hold for cur x cur unless cur is a transposed view
            case 11: if (!ggml_is_transposed(cur)) nxt = ggml_mul_mat(ctx, cur, cur); break;
            case 12: nxt = ggml_cpy(ctx, cur, ggml_new_tensor(ctx, GGML_TYPE_F16, GGML_MAX_DIMS, cur->ne)); break;
            case 13: nxt = ggml_concat(ctx, cur, cur, prog[k] % 4); break;
            case 14: nxt = ggml_pad(ctx, cur, prog[k] % 3, prog[k] % 2, 0, 0); break;
            case 15: if (ggml_can_repeat(cur, b)) nxt = ggml_repeat(ctx, cur, b); break;
            case 16: nxt = ggml_argsort(ctx, cur, GGML_SORT_ORDER_ASC); break;
            case 17: nxt = ggml_mean(ctx, cur); break;
            case 18: nxt = ggml_cumsum(ctx, cur); break;
            case 19:
                if (cur->type == GGML_TYPE_F32 && ggml_n_dims(cur) <= 2) {
                    // gather rows of the current tensor with the input's indices when in range
                    bool ok = true;
                    for (int32_t r : idx) ok &= r < cur->ne[1];
                    if (ok) nxt = ggml_get_rows(ctx, cur, ids1);
                }
                break;
        }
        if (nxt == nullptr) continue;
        if (nxt->type != GGML_TYPE_F32 && nxt->type != GGML_TYPE_F16) {
            ggml_build_forward_expand(gf, nxt);  // e.g. argsort's I32 result: compute, don't chain
            continue;
        }
        if (nxt->type == GGML_TYPE_F16) {
            ggml_build_forward_expand(gf, nxt);
            nxt = ggml_cpy(ctx, nxt, ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, nxt->ne));
        }
        cur = nxt;
    }
    ggml_build_forward_expand(gf, cur);
    struct ggml_cplan cplan = ggml_graph_plan(gf, 1, nullptr);
    std::vector<uint8_t> work(cplan.work_size + 1);
    cplan.work_data = work.data();
    ggml_graph_compute(gf, &cplan);

    ggml_free(ctx);
    return 0;
}
