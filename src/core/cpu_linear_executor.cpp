#include "linear_executor.hpp"

#include <immintrin.h>

#include <cstring>
#include <vector>

namespace raon {
namespace {

inline __m512 load_bf16_16_as_f32(const bf16_t* p) noexcept {
    const __m256i v16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m512i v32 = _mm512_cvtepu16_epi32(v16);
    return _mm512_castsi512_ps(_mm512_slli_epi32(v32, 16));
}

inline __m512 load_u8_16_as_f32(const uint8_t* p) noexcept {
    const __m128i v8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m512i v32 = _mm512_cvtepu8_epi32(v8);
    return _mm512_cvtepi32_ps(v32);
}

inline __m512 load_i8_16_as_f32(const int8_t* p) noexcept {
    const __m128i v8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m512i v32 = _mm512_cvtepi8_epi32(v8);
    return _mm512_cvtepi32_ps(v32);
}

inline float hsum_f32(__m512 v) noexcept {
    return _mm512_reduce_add_ps(v);
}

void compute_q4k_pblock_range(
    const float* x_f32,
    size_t m_tokens,
    size_t k_dim,
    const Q4KView& w,
    bf16_t* y,
    size_t p_begin,
    size_t p_end) noexcept {
    const size_t q_blocks = w.q_blocks;
    const __m512i mask_lo = _mm512_set1_epi32(0x0F);

    for (size_t tok = 0; tok < m_tokens; ++tok) {
        const float* x_row = x_f32 + tok * k_dim;
        bf16_t* y_row = y + tok * w.rows;

        for (size_t p = p_begin; p < p_end; ++p) {
            __m512 acc_even = _mm512_setzero_ps();
            __m512 acc_odd = _mm512_setzero_ps();

            // De-interleave S/M scales into even (rows 0,2,...,30) and odd (rows 1,3,...,31)
            // matching the nibble layout inside each 32x256 block.
            for (size_t q = 0; q < q_blocks; ++q) {
                const uint8_t* blk = reinterpret_cast<const uint8_t*>(
                    w.data + (p * q_blocks + q) * kQ4kBlockBytes);
                const uint8_t* s8_ptr = blk;
                const uint8_t* m8_ptr = blk + 256;
                const uint8_t* qb_ptr = blk + 512;
                const bf16_t* S_ptr = reinterpret_cast<const bf16_t*>(blk + 4608);
                const bf16_t* Mneg_ptr = reinterpret_cast<const bf16_t*>(blk + 4672);

                alignas(64) float s_even[16], s_odd[16], m_even[16], m_odd[16];
                for (size_t r2 = 0; r2 < 16; ++r2) {
                    s_even[r2] = bf16_to_f32(S_ptr[2 * r2]);
                    s_odd[r2] = bf16_to_f32(S_ptr[2 * r2 + 1]);
                    m_even[r2] = bf16_to_f32(Mneg_ptr[2 * r2]);
                    m_odd[r2] = bf16_to_f32(Mneg_ptr[2 * r2 + 1]);
                }
                const __m512 vS_even = _mm512_load_ps(s_even);
                const __m512 vS_odd = _mm512_load_ps(s_odd);
                const __m512 vM_even = _mm512_load_ps(m_even);
                const __m512 vM_odd = _mm512_load_ps(m_odd);

                const float* x_sb = x_row + q * kQ4nxCols;
                for (size_t g = 0; g < kQ4nxGroupsPerBlock; ++g) {
                    const float* x_grp = x_sb + g * kQ4nxGroup;
                    const uint8_t* qb_grp = qb_ptr + g * kQ4nxGroup * 16;

                    __m512 grp_even = _mm512_setzero_ps();
                    __m512 grp_odd = _mm512_setzero_ps();
                    float sum_x = 0.0f;

                    for (size_t i = 0; i < kQ4nxGroup; ++i) {
                        const float xv = x_grp[i];
                        sum_x += xv;
                        const __m512 vx = _mm512_set1_ps(xv);
                        const __m128i raw_bytes = _mm_loadu_si128(
                            reinterpret_cast<const __m128i*>(qb_grp + i * 16));
                        const __m512i b32 = _mm512_cvtepu8_epi32(raw_bytes);
                        const __m512 q_even = _mm512_cvtepi32_ps(_mm512_and_si512(b32, mask_lo));
                        const __m512 q_odd = _mm512_cvtepi32_ps(_mm512_srli_epi32(b32, 4));
                        grp_even = _mm512_fmadd_ps(vx, q_even, grp_even);
                        grp_odd = _mm512_fmadd_ps(vx, q_odd, grp_odd);
                    }

                    const uint8_t* sg = s8_ptr + g * 32;
                    const uint8_t* mg = m8_ptr + g * 32;
                    alignas(64) float sg_e[16], sg_o[16], mg_e[16], mg_o[16];
                    for (size_t r2 = 0; r2 < 16; ++r2) {
                        sg_e[r2] = static_cast<float>(sg[2 * r2]);
                        sg_o[r2] = static_cast<float>(sg[2 * r2 + 1]);
                        mg_e[r2] = static_cast<float>(mg[2 * r2]);
                        mg_o[r2] = static_cast<float>(mg[2 * r2 + 1]);
                    }
                    const __m512 eff_s_even = _mm512_mul_ps(vS_even, _mm512_load_ps(sg_e));
                    const __m512 eff_s_odd = _mm512_mul_ps(vS_odd, _mm512_load_ps(sg_o));
                    const __m512 eff_m_even = _mm512_mul_ps(vM_even, _mm512_load_ps(mg_e));
                    const __m512 eff_m_odd = _mm512_mul_ps(vM_odd, _mm512_load_ps(mg_o));

                    const __m512 vsum_x = _mm512_set1_ps(sum_x);
                    acc_even = _mm512_fmadd_ps(eff_s_even, grp_even, acc_even);
                    acc_even = _mm512_fmadd_ps(eff_m_even, vsum_x, acc_even);
                    acc_odd = _mm512_fmadd_ps(eff_s_odd, grp_odd, acc_odd);
                    acc_odd = _mm512_fmadd_ps(eff_m_odd, vsum_x, acc_odd);
                }
            }

            alignas(64) float out_e[16], out_o[16];
            _mm512_store_ps(out_e, acc_even);
            _mm512_store_ps(out_o, acc_odd);
            bf16_t* dst = y_row + p * kQ4nxRows;
            for (size_t r2 = 0; r2 < 16; ++r2) {
                dst[2 * r2] = f32_to_bf16_rne(out_e[r2]);
                dst[2 * r2 + 1] = f32_to_bf16_rne(out_o[r2]);
            }
        }
    }
}

void compute_q8_npu_pblock_range(
    const float* x_f32,
    size_t m_tokens,
    size_t k_dim,
    const Q8NpuView& w,
    bf16_t* y,
    size_t p_begin,
    size_t p_end) noexcept {
    const size_t q_blocks = w.q_blocks;

    for (size_t tok = 0; tok < m_tokens; ++tok) {
        const float* x_row = x_f32 + tok * k_dim;
        bf16_t* y_row = y + tok * w.rows;

        for (size_t p = p_begin; p < p_end; ++p) {
            __m512 acc_lo = _mm512_setzero_ps();
            __m512 acc_hi = _mm512_setzero_ps();

            for (size_t q = 0; q < q_blocks; ++q) {
                const uint8_t* blk = reinterpret_cast<const uint8_t*>(
                    w.data + (p * q_blocks + q) * kQ8NpuBlockBytes);
                const bf16_t* d_ptr = reinterpret_cast<const bf16_t*>(blk);
                const int8_t* q_ptr = reinterpret_cast<const int8_t*>(blk + 512);
                const float* x_sb = x_row + q * kQ4nxCols;

                for (size_t g = 0; g < kQ4nxGroupsPerBlock; ++g) {
                    const float* x_grp = x_sb + g * kQ4nxGroup;
                    const int8_t* q_grp = q_ptr + g * kQ4nxGroup * 32;

                    __m512 grp_lo = _mm512_setzero_ps();
                    __m512 grp_hi = _mm512_setzero_ps();
                    for (size_t i = 0; i < kQ4nxGroup; ++i) {
                        const __m512 vx = _mm512_set1_ps(x_grp[i]);
                        const int8_t* col = q_grp + i * 32;
                        grp_lo = _mm512_fmadd_ps(vx, load_i8_16_as_f32(col), grp_lo);
                        grp_hi = _mm512_fmadd_ps(vx, load_i8_16_as_f32(col + 16), grp_hi);
                    }
                    const bf16_t* dg = d_ptr + g * 32;
                    acc_lo = _mm512_fmadd_ps(load_bf16_16_as_f32(dg), grp_lo, acc_lo);
                    acc_hi = _mm512_fmadd_ps(load_bf16_16_as_f32(dg + 16), grp_hi, acc_hi);
                }
            }

            alignas(64) float out_lo[16], out_hi[16];
            _mm512_store_ps(out_lo, acc_lo);
            _mm512_store_ps(out_hi, acc_hi);
            bf16_t* dst = y_row + p * kQ4nxRows;
            for (size_t r = 0; r < 16; ++r) {
                dst[r] = f32_to_bf16_rne(out_lo[r]);
                dst[r + 16] = f32_to_bf16_rne(out_hi[r]);
            }
        }
    }
}

}  // namespace

void CpuAvx512LinearExecutor::linear_q4k(
    const bf16_t* x, const Q4KView& w, bf16_t* y, size_t m_tokens) {
    std::vector<float> x_f32(m_tokens * w.cols);
    for (size_t i = 0; i < x_f32.size(); ++i) {
        x_f32[i] = bf16_to_f32(x[i]);
    }
    if (m_tokens >= 8 && w.p_blocks < pool_.num_threads()) {
        const size_t t_grain = std::max<size_t>(1, m_tokens / (pool_.num_threads() * 2));
        pool_.parallel_for(m_tokens, t_grain, [&](size_t tb, size_t te) {
            compute_q4k_pblock_range(
                x_f32.data() + tb * w.cols,
                te - tb,
                w.cols,
                w,
                y + tb * w.rows,
                0,
                w.p_blocks);
        });
        return;
    }
    const size_t grain = std::max<size_t>(1, w.p_blocks / (pool_.num_threads() * 2));
    pool_.parallel_for(w.p_blocks, grain, [&](size_t pb, size_t pe) {
        compute_q4k_pblock_range(x_f32.data(), m_tokens, w.cols, w, y, pb, pe);
    });
}

void ILinearExecutor::linear_q4k_swiglu(
    const bf16_t* x, const Q4KView& w, bf16_t* y, size_t m_tokens) {
    const size_t half = w.rows / 2;
    std::vector<bf16_t> gu(m_tokens * w.rows);
    linear_q4k(x, w, gu.data(), m_tokens);
    for (size_t t = 0; t < m_tokens; ++t) {
        const bf16_t* gt = gu.data() + t * w.rows;
        bf16_t* yt = y + t * half;
        for (size_t i = 0; i < half; ++i) {
            const float g = silu_f32(bf16_to_f32(gt[i]));
            const float u = bf16_to_f32(gt[half + i]);
            yt[i] = f32_to_bf16_rne(g * u);
        }
    }
}

void ILinearExecutor::linear_q4k_decode_mlp(
    const bf16_t* x, const Q4KView& gate_up, const Q4KView& down, bf16_t* y) {
    const size_t half = gate_up.rows / 2;
    std::vector<bf16_t> act(half);
    linear_q4k_swiglu(x, gate_up, act.data(), 1);
    linear_q4k(act.data(), down, y, 1);
}

void CpuAvx512LinearExecutor::linear_q8_npu(
    const bf16_t* x, const Q8NpuView& w, bf16_t* y, size_t m_tokens) {
    std::vector<float> x_f32(m_tokens * w.cols);
    for (size_t i = 0; i < x_f32.size(); ++i) {
        x_f32[i] = bf16_to_f32(x[i]);
    }
    if (m_tokens >= 8 && w.p_blocks < pool_.num_threads()) {
        const size_t t_grain = std::max<size_t>(1, m_tokens / (pool_.num_threads() * 2));
        pool_.parallel_for(m_tokens, t_grain, [&](size_t tb, size_t te) {
            compute_q8_npu_pblock_range(
                x_f32.data() + tb * w.cols,
                te - tb,
                w.cols,
                w,
                y + tb * w.rows,
                0,
                w.p_blocks);
        });
        return;
    }
    const size_t grain = std::max<size_t>(4, w.p_blocks / (pool_.num_threads() * 4));
    pool_.parallel_for(w.p_blocks, grain, [&](size_t pb, size_t pe) {
        compute_q8_npu_pblock_range(x_f32.data(), m_tokens, w.cols, w, y, pb, pe);
    });
}

void CpuAvx512LinearExecutor::linear_q8_rowmajor_f32(
    const float* x, const Q8RowMajorView& w, float* y, size_t m_tokens) {
    const size_t groups = w.cols / kQ4nxGroup;
    if (m_tokens >= 8 && w.rows < 64) {
        const size_t t_grain = std::max<size_t>(1, m_tokens / (pool_.num_threads() * 2));
        pool_.parallel_for(m_tokens, t_grain, [&](size_t tb, size_t te) {
            for (size_t tok = tb; tok < te; ++tok) {
                const float* xr = x + tok * w.cols;
                float* yr = y + tok * w.rows;
                for (size_t r = 0; r < w.rows; ++r) {
                    const int8_t* qr = w.q + r * w.cols;
                    const float* sr = w.scale + r * groups;
                    float sum = 0.0f;
                    for (size_t g = 0; g < groups; ++g) {
                        const int8_t* qg = qr + g * kQ4nxGroup;
                        const float* xg = xr + g * kQ4nxGroup;
                        const __m512 d0 = _mm512_mul_ps(load_i8_16_as_f32(qg), _mm512_loadu_ps(xg));
                        const __m512 d1 = _mm512_mul_ps(load_i8_16_as_f32(qg + 16), _mm512_loadu_ps(xg + 16));
                        sum += sr[g] * hsum_f32(_mm512_add_ps(d0, d1));
                    }
                    yr[r] = sum;
                }
            }
        });
        return;
    }

    const size_t grain = w.rows >= 64 ? std::max<size_t>(8, w.rows / (pool_.num_threads() * 2)) : w.rows;

    pool_.parallel_for(w.rows, grain, [&](size_t r_begin, size_t r_end) {
        for (size_t tok = 0; tok < m_tokens; ++tok) {
            const float* xr = x + tok * w.cols;
            float* yr = y + tok * w.rows;
            for (size_t r = r_begin; r < r_end; ++r) {
                const int8_t* qr = w.q + r * w.cols;
                const float* sr = w.scale + r * groups;
                float sum = 0.0f;
                for (size_t g = 0; g < groups; ++g) {
                    const int8_t* qg = qr + g * kQ4nxGroup;
                    const float* xg = xr + g * kQ4nxGroup;
                    const __m512 d0 = _mm512_mul_ps(load_i8_16_as_f32(qg), _mm512_loadu_ps(xg));
                    const __m512 d1 = _mm512_mul_ps(load_i8_16_as_f32(qg + 16), _mm512_loadu_ps(xg + 16));
                    sum += sr[g] * hsum_f32(_mm512_add_ps(d0, d1));
                }
                yr[r] = sum;
            }
        }
    });
}

void CpuAvx512LinearExecutor::linear_bf16_f32(
    const bf16_t* x, const BF16View& w, float* y, size_t m_tokens) {
    const size_t cols = w.cols;
    const size_t rows = w.rows;
    if (m_tokens >= 8 && rows < 64) {
        const size_t t_grain = std::max<size_t>(1, m_tokens / (pool_.num_threads() * 2));
        pool_.parallel_for(m_tokens, t_grain, [&](size_t tb, size_t te) {
            for (size_t tok = tb; tok < te; ++tok) {
                const bf16_t* xr = x + tok * cols;
                float* yr = y + tok * rows;
                for (size_t r = 0; r < rows; ++r) {
                    const bf16_t* wr = w.data + r * cols;
                    __m512 acc = _mm512_setzero_ps();
                    size_t c = 0;
                    for (; c + 16 <= cols; c += 16) {
                        acc = _mm512_fmadd_ps(load_bf16_16_as_f32(xr + c), load_bf16_16_as_f32(wr + c), acc);
                    }
                    float sum = hsum_f32(acc);
                    for (; c < cols; ++c) {
                        sum += bf16_to_f32(xr[c]) * bf16_to_f32(wr[c]);
                    }
                    yr[r] = sum;
                }
            }
        });
        return;
    }

    const size_t grain = rows >= 64 ? std::max<size_t>(8, rows / (pool_.num_threads() * 2)) : rows;

    pool_.parallel_for(rows, grain, [&](size_t r_begin, size_t r_end) {
        for (size_t tok = 0; tok < m_tokens; ++tok) {
            const bf16_t* xr = x + tok * cols;
            float* yr = y + tok * rows;
            for (size_t r = r_begin; r < r_end; ++r) {
                const bf16_t* wr = w.data + r * cols;
                __m512 acc = _mm512_setzero_ps();
                size_t c = 0;
                for (; c + 16 <= cols; c += 16) {
                    acc = _mm512_fmadd_ps(load_bf16_16_as_f32(xr + c), load_bf16_16_as_f32(wr + c), acc);
                }
                float sum = hsum_f32(acc);
                for (; c < cols; ++c) {
                    sum += bf16_to_f32(xr[c]) * bf16_to_f32(wr[c]);
                }
                yr[r] = sum;
            }
        }
    });
}

}  // namespace raon
