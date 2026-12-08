#include "linear_executor.hpp"
#include "avx512_math.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstring>
#include <vector>

namespace raon {
namespace {

inline __m512 load_bf16_16_as_f32(const bf16_t* p) noexcept {
    return load_bf16_16_as_f32_v(p);
}

inline __m512 load_u8_16_as_f32(const uint8_t* p) noexcept {
    const __m128i v8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m512i v32 = _mm512_cvtepu8_epi32(v8);
    return _mm512_cvtepi32_ps(v32);
}

inline __m512 load_i8_16_as_f32(const int8_t* p) noexcept {
    return load_i8_16_as_f32_v(p);
}

inline float hsum_f32(__m512 v) noexcept {
    return hsum_f32_v(v);
}

inline float hmax_f32(__m512 v) noexcept {
    const __m256 lo = _mm512_castps512_ps256(v);
    const __m256 hi = _mm512_extractf32x8_ps(v, 1);
    const __m256 m256 = _mm256_max_ps(lo, hi);
    const __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m256), _mm256_extractf128_ps(m256, 1));
    const __m128 shuf = _mm_movehdup_ps(m128);
    const __m128 maxs = _mm_max_ps(m128, shuf);
    const __m128 hi64 = _mm_movehl_ps(maxs, maxs);
    return _mm_cvtss_f32(_mm_max_ss(maxs, hi64));
}

inline void quantize_f32_to_u8_offset128(
    const float* x,
    uint8_t* xq_u8,
    float* x_scales,
    size_t cols) noexcept {
    const size_t groups = cols / kQ4nxGroup;
    const __m512 sign_clear = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512i min_q = _mm512_set1_epi32(-127);
    const __m512i max_q = _mm512_set1_epi32(127);
    const __m512i off_128 = _mm512_set1_epi32(128);
    for (size_t g = 0; g < groups; ++g) {
        const size_t c = g * kQ4nxGroup;
        const __m512 v0 = _mm512_loadu_ps(x + c);
        const __m512 v1 = _mm512_loadu_ps(x + c + 16);
        const __m512 abs_v = _mm512_max_ps(
            _mm512_and_ps(v0, sign_clear),
            _mm512_and_ps(v1, sign_clear));
        const float max_abs = hmax_f32(abs_v);
        const float scale = (max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f;
        const float inv_scale = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;
        x_scales[g] = scale;

        const __m512 vinv = _mm512_set1_ps(inv_scale);
        const __m512i q0 = _mm512_add_epi32(
            _mm512_max_epi32(min_q, _mm512_min_epi32(max_q, _mm512_cvtps_epi32(_mm512_mul_ps(v0, vinv)))),
            off_128);
        const __m512i q1 = _mm512_add_epi32(
            _mm512_max_epi32(min_q, _mm512_min_epi32(max_q, _mm512_cvtps_epi32(_mm512_mul_ps(v1, vinv)))),
            off_128);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(xq_u8 + c), _mm512_cvtepi32_epi8(q0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(xq_u8 + c + 16), _mm512_cvtepi32_epi8(q1));
    }
}

size_t compute_q8_rowmajor_block_vnni(
    const float* x,
    const Q8RowMajorView& w,
    float* y,
    size_t m_tokens,
    size_t r_begin,
    size_t r_end) noexcept {
    const size_t cols = w.cols;
    const size_t rows = w.rows;
    const size_t groups = cols / kQ4nxGroup;
    const size_t group_pairs = groups / 2;

    alignas(64) uint8_t xq_stack[8 * 6144];
    alignas(64) float xs_stack[8 * 192];
    std::vector<uint8_t> xq_heap;
    std::vector<float> xs_heap;
    uint8_t* xq_base = xq_stack;
    float* xs_base = xs_stack;
    if (cols > 6144) {
        xq_heap.resize(8 * cols);
        xs_heap.resize(8 * groups);
        xq_base = xq_heap.data();
        xs_base = xs_heap.data();
    }

    const __m512i ones_u8 = _mm512_set1_epi8(1);
    const __m512i zero_i = _mm512_setzero_si512();

    size_t t = 0;
    for (; t + 8 <= m_tokens; t += 8) {
        for (size_t k = 0; k < 8; ++k) {
            quantize_f32_to_u8_offset128(
                x + (t + k) * cols,
                xq_base + k * cols,
                xs_base + k * groups,
                cols);
        }
        for (size_t r = r_begin; r < r_end; ++r) {
            const int8_t* qr = w.q + r * cols;
            const float* sr = w.scale + r * groups;
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
            __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps();
            __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();
            for (size_t gp = 0; gp < group_pairs; ++gp) {
                const size_t c = gp * 64;
                const size_t g0 = gp * 2;
                const __m512i w64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qr + c));
                const __m512i w_sum128 = _mm512_slli_epi32(_mm512_dpbusd_epi32(zero_i, ones_u8, w64), 7);
                const __m512 sr_pair = _mm512_insertf32x8(
                    _mm512_castps256_ps512(_mm256_set1_ps(sr[g0])),
                    _mm256_set1_ps(sr[g0 + 1]),
                    1);

                auto mac_tok = [&](size_t k, __m512& acc) noexcept {
                    const __m512i d = _mm512_dpbusd_epi32(
                        zero_i,
                        _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq_base + k * cols + c)),
                        w64);
                    const float* xsk = xs_base + k * groups;
                    const __m512 xs_pair = _mm512_insertf32x8(
                        _mm512_castps256_ps512(_mm256_set1_ps(xsk[g0])),
                        _mm256_set1_ps(xsk[g0 + 1]),
                        1);
                    acc = _mm512_fmadd_ps(
                        _mm512_cvtepi32_ps(_mm512_sub_epi32(d, w_sum128)),
                        _mm512_mul_ps(sr_pair, xs_pair),
                        acc);
                };
                mac_tok(0, acc0);
                mac_tok(1, acc1);
                mac_tok(2, acc2);
                mac_tok(3, acc3);
                mac_tok(4, acc4);
                mac_tok(5, acc5);
                mac_tok(6, acc6);
                mac_tok(7, acc7);
            }
            y[(t + 0) * rows + r] = hsum_f32_v(acc0);
            y[(t + 1) * rows + r] = hsum_f32_v(acc1);
            y[(t + 2) * rows + r] = hsum_f32_v(acc2);
            y[(t + 3) * rows + r] = hsum_f32_v(acc3);
            y[(t + 4) * rows + r] = hsum_f32_v(acc4);
            y[(t + 5) * rows + r] = hsum_f32_v(acc5);
            y[(t + 6) * rows + r] = hsum_f32_v(acc6);
            y[(t + 7) * rows + r] = hsum_f32_v(acc7);
        }
    }
    return t;
}

void compute_q8_rowmajor_block(
    const float* x,
    const Q8RowMajorView& w,
    float* y,
    size_t m_tokens,
    size_t r_begin,
    size_t r_end) noexcept {
    const size_t cols = w.cols;
    const size_t rows = w.rows;
    const size_t groups = cols / kQ4nxGroup;

    size_t t = 0;
    if (zen5_cpu_features().avx512_vnni && m_tokens >= 8 && (cols % 64) == 0) {
        t = compute_q8_rowmajor_block_vnni(x, w, y, m_tokens, r_begin, r_end);
    }
    for (; t + 8 <= m_tokens; t += 8) {
        const float* x0 = x + (t + 0) * cols;
        const float* x1 = x + (t + 1) * cols;
        const float* x2 = x + (t + 2) * cols;
        const float* x3 = x + (t + 3) * cols;
        const float* x4 = x + (t + 4) * cols;
        const float* x5 = x + (t + 5) * cols;
        const float* x6 = x + (t + 6) * cols;
        const float* x7 = x + (t + 7) * cols;
        for (size_t r = r_begin; r < r_end; ++r) {
            const int8_t* qr = w.q + r * cols;
            const float* sr = w.scale + r * groups;
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
            __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps();
            __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();
            for (size_t g = 0; g < groups; ++g) {
                const size_t c = g * kQ4nxGroup;
                const __m512 vs = _mm512_set1_ps(sr[g]);
                const __m512 w_lo = _mm512_mul_ps(load_i8_16_as_f32_v(qr + c), vs);
                acc0 = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(x0 + c), acc0);
                acc1 = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(x1 + c), acc1);
                acc2 = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(x2 + c), acc2);
                acc3 = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(x3 + c), acc3);
                acc4 = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(x4 + c), acc4);
                acc5 = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(x5 + c), acc5);
                acc6 = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(x6 + c), acc6);
                acc7 = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(x7 + c), acc7);

                const __m512 w_hi = _mm512_mul_ps(load_i8_16_as_f32_v(qr + c + 16), vs);
                acc0 = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(x0 + c + 16), acc0);
                acc1 = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(x1 + c + 16), acc1);
                acc2 = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(x2 + c + 16), acc2);
                acc3 = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(x3 + c + 16), acc3);
                acc4 = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(x4 + c + 16), acc4);
                acc5 = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(x5 + c + 16), acc5);
                acc6 = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(x6 + c + 16), acc6);
                acc7 = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(x7 + c + 16), acc7);
            }
            y[(t + 0) * rows + r] = hsum_f32_v(acc0);
            y[(t + 1) * rows + r] = hsum_f32_v(acc1);
            y[(t + 2) * rows + r] = hsum_f32_v(acc2);
            y[(t + 3) * rows + r] = hsum_f32_v(acc3);
            y[(t + 4) * rows + r] = hsum_f32_v(acc4);
            y[(t + 5) * rows + r] = hsum_f32_v(acc5);
            y[(t + 6) * rows + r] = hsum_f32_v(acc6);
            y[(t + 7) * rows + r] = hsum_f32_v(acc7);
        }
    }
    if (t + 4 <= m_tokens) {
        const float* x0 = x + (t + 0) * cols;
        const float* x1 = x + (t + 1) * cols;
        const float* x2 = x + (t + 2) * cols;
        const float* x3 = x + (t + 3) * cols;
        for (size_t r = r_begin; r < r_end; ++r) {
            const int8_t* qr = w.q + r * cols;
            const float* sr = w.scale + r * groups;
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
            for (size_t g = 0; g < groups; ++g) {
                const size_t c = g * kQ4nxGroup;
                const __m512 vs = _mm512_set1_ps(sr[g]);
                const __m512 w_lo = _mm512_mul_ps(load_i8_16_as_f32_v(qr + c), vs);
                acc0 = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(x0 + c), acc0);
                acc1 = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(x1 + c), acc1);
                acc2 = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(x2 + c), acc2);
                acc3 = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(x3 + c), acc3);

                const __m512 w_hi = _mm512_mul_ps(load_i8_16_as_f32_v(qr + c + 16), vs);
                acc0 = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(x0 + c + 16), acc0);
                acc1 = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(x1 + c + 16), acc1);
                acc2 = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(x2 + c + 16), acc2);
                acc3 = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(x3 + c + 16), acc3);
            }
            y[(t + 0) * rows + r] = hsum_f32_v(acc0);
            y[(t + 1) * rows + r] = hsum_f32_v(acc1);
            y[(t + 2) * rows + r] = hsum_f32_v(acc2);
            y[(t + 3) * rows + r] = hsum_f32_v(acc3);
        }
        t += 4;
    }
    if (t + 2 <= m_tokens) {
        const float* x0 = x + (t + 0) * cols;
        const float* x1 = x + (t + 1) * cols;
        for (size_t r = r_begin; r < r_end; ++r) {
            const int8_t* qr = w.q + r * cols;
            const float* sr = w.scale + r * groups;
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
            for (size_t g = 0; g < groups; ++g) {
                const size_t c = g * kQ4nxGroup;
                const __m512 vs = _mm512_set1_ps(sr[g]);
                const __m512 w_lo = _mm512_mul_ps(load_i8_16_as_f32_v(qr + c), vs);
                acc0 = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(x0 + c), acc0);
                acc1 = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(x1 + c), acc1);

                const __m512 w_hi = _mm512_mul_ps(load_i8_16_as_f32_v(qr + c + 16), vs);
                acc0 = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(x0 + c + 16), acc0);
                acc1 = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(x1 + c + 16), acc1);
            }
            y[(t + 0) * rows + r] = hsum_f32_v(acc0);
            y[(t + 1) * rows + r] = hsum_f32_v(acc1);
        }
        t += 2;
    }
    for (; t < m_tokens; ++t) {
        const float* xr = x + t * cols;
        float* yr = y + t * rows;
        for (size_t r = r_begin; r < r_end; ++r) {
            const int8_t* qr = w.q + r * cols;
            const float* sr = w.scale + r * groups;
            __m512 acc = _mm512_setzero_ps();
            for (size_t g = 0; g < groups; ++g) {
                const size_t c = g * kQ4nxGroup;
                const __m512 vs = _mm512_set1_ps(sr[g]);
                const __m512 w_lo = _mm512_mul_ps(load_i8_16_as_f32_v(qr + c), vs);
                const __m512 w_hi = _mm512_mul_ps(load_i8_16_as_f32_v(qr + c + 16), vs);
                acc = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(xr + c), acc);
                acc = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(xr + c + 16), acc);
            }
            yr[r] = hsum_f32_v(acc);
        }
    }
}

void compute_bf16_f32_block(
    const bf16_t* x,
    const BF16View& w,
    float* y,
    size_t m_tokens,
    size_t r_begin,
    size_t r_end) noexcept {
    const size_t cols = w.cols;
    const size_t rows = w.rows;

#if defined(_MSC_VER) || defined(__AVX512BF16__)
    if (zen5_cpu_features().avx512_bf16 && (cols % 32) == 0) {
        size_t t = 0;
        for (; t + 8 <= m_tokens; t += 8) {
            const bf16_t* x0 = x + (t + 0) * cols;
            const bf16_t* x1 = x + (t + 1) * cols;
            const bf16_t* x2 = x + (t + 2) * cols;
            const bf16_t* x3 = x + (t + 3) * cols;
            const bf16_t* x4 = x + (t + 4) * cols;
            const bf16_t* x5 = x + (t + 5) * cols;
            const bf16_t* x6 = x + (t + 6) * cols;
            const bf16_t* x7 = x + (t + 7) * cols;
            for (size_t r = r_begin; r < r_end; ++r) {
                const bf16_t* wr = w.data + r * cols;
                __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
                __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
                __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps();
                __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();
                for (size_t c = 0; c < cols; c += 32) {
                    const __m512i wv = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(wr + c));
                    acc0 = dpbf16_32_v(acc0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x0 + c)), wv);
                    acc1 = dpbf16_32_v(acc1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x1 + c)), wv);
                    acc2 = dpbf16_32_v(acc2, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x2 + c)), wv);
                    acc3 = dpbf16_32_v(acc3, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x3 + c)), wv);
                    acc4 = dpbf16_32_v(acc4, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x4 + c)), wv);
                    acc5 = dpbf16_32_v(acc5, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x5 + c)), wv);
                    acc6 = dpbf16_32_v(acc6, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x6 + c)), wv);
                    acc7 = dpbf16_32_v(acc7, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x7 + c)), wv);
                }
                y[(t + 0) * rows + r] = hsum_f32_v(acc0);
                y[(t + 1) * rows + r] = hsum_f32_v(acc1);
                y[(t + 2) * rows + r] = hsum_f32_v(acc2);
                y[(t + 3) * rows + r] = hsum_f32_v(acc3);
                y[(t + 4) * rows + r] = hsum_f32_v(acc4);
                y[(t + 5) * rows + r] = hsum_f32_v(acc5);
                y[(t + 6) * rows + r] = hsum_f32_v(acc6);
                y[(t + 7) * rows + r] = hsum_f32_v(acc7);
            }
        }
        if (t + 2 <= m_tokens) {
            const bf16_t* x0 = x + (t + 0) * cols;
            const bf16_t* x1 = x + (t + 1) * cols;
            for (size_t r = r_begin; r < r_end; ++r) {
                const bf16_t* wr = w.data + r * cols;
                __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
                for (size_t c = 0; c < cols; c += 32) {
                    const __m512i wv = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(wr + c));
                    acc0 = dpbf16_32_v(acc0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x0 + c)), wv);
                    acc1 = dpbf16_32_v(acc1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x1 + c)), wv);
                }
                y[(t + 0) * rows + r] = hsum_f32_v(acc0);
                y[(t + 1) * rows + r] = hsum_f32_v(acc1);
            }
            t += 2;
        }
        for (; t < m_tokens; ++t) {
            const bf16_t* xr = x + t * cols;
            float* yr = y + t * rows;
            for (size_t r = r_begin; r < r_end; ++r) {
                const bf16_t* wr = w.data + r * cols;
                __m512 acc = _mm512_setzero_ps();
                for (size_t c = 0; c < cols; c += 32) {
                    acc = dpbf16_32_v(acc, xr + c, wr + c);
                }
                yr[r] = hsum_f32_v(acc);
            }
        }
        return;
    }
#endif

    size_t t = 0;
    for (; t + 8 <= m_tokens; t += 8) {
        const bf16_t* x0 = x + (t + 0) * cols;
        const bf16_t* x1 = x + (t + 1) * cols;
        const bf16_t* x2 = x + (t + 2) * cols;
        const bf16_t* x3 = x + (t + 3) * cols;
        const bf16_t* x4 = x + (t + 4) * cols;
        const bf16_t* x5 = x + (t + 5) * cols;
        const bf16_t* x6 = x + (t + 6) * cols;
        const bf16_t* x7 = x + (t + 7) * cols;
        for (size_t r = r_begin; r < r_end; ++r) {
            const bf16_t* wr = w.data + r * cols;
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
            __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps();
            __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();
            size_t c = 0;
            for (; c + 16 <= cols; c += 16) {
                const __m512 wv = load_bf16_16_as_f32_v(wr + c);
                acc0 = _mm512_fmadd_ps(wv, load_bf16_16_as_f32_v(x0 + c), acc0);
                acc1 = _mm512_fmadd_ps(wv, load_bf16_16_as_f32_v(x1 + c), acc1);
                acc2 = _mm512_fmadd_ps(wv, load_bf16_16_as_f32_v(x2 + c), acc2);
                acc3 = _mm512_fmadd_ps(wv, load_bf16_16_as_f32_v(x3 + c), acc3);
                acc4 = _mm512_fmadd_ps(wv, load_bf16_16_as_f32_v(x4 + c), acc4);
                acc5 = _mm512_fmadd_ps(wv, load_bf16_16_as_f32_v(x5 + c), acc5);
                acc6 = _mm512_fmadd_ps(wv, load_bf16_16_as_f32_v(x6 + c), acc6);
                acc7 = _mm512_fmadd_ps(wv, load_bf16_16_as_f32_v(x7 + c), acc7);
            }
            float s0 = hsum_f32_v(acc0), s1 = hsum_f32_v(acc1), s2 = hsum_f32_v(acc2), s3 = hsum_f32_v(acc3);
            float s4 = hsum_f32_v(acc4), s5 = hsum_f32_v(acc5), s6 = hsum_f32_v(acc6), s7 = hsum_f32_v(acc7);
            for (; c < cols; ++c) {
                const float wv = bf16_to_f32(wr[c]);
                s0 += bf16_to_f32(x0[c]) * wv;
                s1 += bf16_to_f32(x1[c]) * wv;
                s2 += bf16_to_f32(x2[c]) * wv;
                s3 += bf16_to_f32(x3[c]) * wv;
                s4 += bf16_to_f32(x4[c]) * wv;
                s5 += bf16_to_f32(x5[c]) * wv;
                s6 += bf16_to_f32(x6[c]) * wv;
                s7 += bf16_to_f32(x7[c]) * wv;
            }
            y[(t + 0) * rows + r] = s0;
            y[(t + 1) * rows + r] = s1;
            y[(t + 2) * rows + r] = s2;
            y[(t + 3) * rows + r] = s3;
            y[(t + 4) * rows + r] = s4;
            y[(t + 5) * rows + r] = s5;
            y[(t + 6) * rows + r] = s6;
            y[(t + 7) * rows + r] = s7;
        }
    }
    if (t + 2 <= m_tokens) {
        const bf16_t* x0 = x + (t + 0) * cols;
        const bf16_t* x1 = x + (t + 1) * cols;
        for (size_t r = r_begin; r < r_end; ++r) {
            const bf16_t* wr = w.data + r * cols;
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
            size_t c = 0;
            for (; c + 16 <= cols; c += 16) {
                const __m512 wv = load_bf16_16_as_f32_v(wr + c);
                acc0 = _mm512_fmadd_ps(load_bf16_16_as_f32_v(x0 + c), wv, acc0);
                acc1 = _mm512_fmadd_ps(load_bf16_16_as_f32_v(x1 + c), wv, acc1);
            }
            float s0 = hsum_f32_v(acc0), s1 = hsum_f32_v(acc1);
            for (; c < cols; ++c) {
                const float wv = bf16_to_f32(wr[c]);
                s0 += bf16_to_f32(x0[c]) * wv;
                s1 += bf16_to_f32(x1[c]) * wv;
            }
            y[(t + 0) * rows + r] = s0;
            y[(t + 1) * rows + r] = s1;
        }
        t += 2;
    }
    for (; t < m_tokens; ++t) {
        const bf16_t* xr = x + t * cols;
        float* yr = y + t * rows;
        for (size_t r = r_begin; r < r_end; ++r) {
            const bf16_t* wr = w.data + r * cols;
            __m512 acc = _mm512_setzero_ps();
            size_t c = 0;
            for (; c + 16 <= cols; c += 16) {
                acc = _mm512_fmadd_ps(load_bf16_16_as_f32_v(xr + c), load_bf16_16_as_f32_v(wr + c), acc);
            }
            float sum = hsum_f32_v(acc);
            for (; c < cols; ++c) {
                sum += bf16_to_f32(xr[c]) * bf16_to_f32(wr[c]);
            }
            yr[r] = sum;
        }
    }
}

inline void convert_bf16_to_f32_avx512(const bf16_t* src, float* dst, size_t n) noexcept {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, load_bf16_16_as_f32_v(src + i));
    }
    for (; i < n; ++i) {
        dst[i] = bf16_to_f32(src[i]);
    }
}

inline void store_interleaved_bf16_32(bf16_t* dst, __m512 even_v, __m512 odd_v) noexcept {
    const __m512i e32 = _mm512_cvtepu16_epi32(pack_f32_16_to_bf16_rne_v(even_v));
    const __m512i o32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(pack_f32_16_to_bf16_rne_v(odd_v)), 16);
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst), _mm512_or_si512(e32, o32));
}

void compute_q4k_pblock_range_2tok(
    const float* x0,
    const float* x1,
    size_t k_dim,
    const Q4KView& w,
    bf16_t* y0,
    bf16_t* y1,
    size_t p_begin,
    size_t p_end) noexcept {
    (void)k_dim;
    const size_t q_blocks = w.q_blocks;
    const __m512i mask_lo = _mm512_set1_epi32(0x0F);
    const __m512i mask_u8 = _mm512_set1_epi32(0xFF);
    const __m512i mask_hi16 = _mm512_set1_epi32(static_cast<int>(0xFFFF0000u));

    for (size_t p = p_begin; p < p_end; ++p) {
        __m512 acc_e0 = _mm512_setzero_ps();
        __m512 acc_o0 = _mm512_setzero_ps();
        __m512 acc_e1 = _mm512_setzero_ps();
        __m512 acc_o1 = _mm512_setzero_ps();

        for (size_t q = 0; q < q_blocks; ++q) {
            const uint8_t* blk = reinterpret_cast<const uint8_t*>(
                w.data + (p * q_blocks + q) * kQ4kBlockBytes);
            const uint8_t* s8_ptr = blk;
            const uint8_t* m8_ptr = blk + 256;
            const uint8_t* qb_ptr = blk + 512;
            const bf16_t* S_ptr = reinterpret_cast<const bf16_t*>(blk + 4608);
            const bf16_t* Mneg_ptr = reinterpret_cast<const bf16_t*>(blk + 4672);

            const __m512i raw_S = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(S_ptr));
            const __m512 vS_even = _mm512_castsi512_ps(_mm512_slli_epi32(raw_S, 16));
            const __m512 vS_odd = _mm512_castsi512_ps(_mm512_and_si512(raw_S, mask_hi16));
            const __m512i raw_M = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(Mneg_ptr));
            const __m512 vM_even = _mm512_castsi512_ps(_mm512_slli_epi32(raw_M, 16));
            const __m512 vM_odd = _mm512_castsi512_ps(_mm512_and_si512(raw_M, mask_hi16));

            const float* x_sb0 = x0 + q * kQ4nxCols;
            const float* x_sb1 = x1 + q * kQ4nxCols;
            for (size_t g = 0; g < kQ4nxGroupsPerBlock; ++g) {
                const float* x_grp0 = x_sb0 + g * kQ4nxGroup;
                const float* x_grp1 = x_sb1 + g * kQ4nxGroup;
                const uint8_t* qb_grp = qb_ptr + g * kQ4nxGroup * 16;

                __m512 grp_e0 = _mm512_setzero_ps();
                __m512 grp_o0 = _mm512_setzero_ps();
                __m512 grp_e1 = _mm512_setzero_ps();
                __m512 grp_o1 = _mm512_setzero_ps();
                float sum_x0 = 0.0f;
                float sum_x1 = 0.0f;

                for (size_t i = 0; i < kQ4nxGroup; ++i) {
                    const float xv0 = x_grp0[i];
                    const float xv1 = x_grp1[i];
                    sum_x0 += xv0;
                    sum_x1 += xv1;
                    const __m512 vx0 = _mm512_set1_ps(xv0);
                    const __m512 vx1 = _mm512_set1_ps(xv1);
                    const __m128i raw_bytes = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(qb_grp + i * 16));
                    const __m512i b32 = _mm512_cvtepu8_epi32(raw_bytes);
                    const __m512 q_even = _mm512_cvtepi32_ps(_mm512_and_si512(b32, mask_lo));
                    const __m512 q_odd = _mm512_cvtepi32_ps(_mm512_srli_epi32(b32, 4));
                    grp_e0 = _mm512_fmadd_ps(vx0, q_even, grp_e0);
                    grp_o0 = _mm512_fmadd_ps(vx0, q_odd, grp_o0);
                    grp_e1 = _mm512_fmadd_ps(vx1, q_even, grp_e1);
                    grp_o1 = _mm512_fmadd_ps(vx1, q_odd, grp_o1);
                }

                const uint8_t* sg = s8_ptr + g * 32;
                const uint8_t* mg = m8_ptr + g * 32;
                const __m512i sg32 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sg)));
                const __m512 eff_s_even = _mm512_mul_ps(vS_even, _mm512_cvtepi32_ps(_mm512_and_si512(sg32, mask_u8)));
                const __m512 eff_s_odd = _mm512_mul_ps(vS_odd, _mm512_cvtepi32_ps(_mm512_srli_epi32(sg32, 8)));
                const __m512i mg32 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mg)));
                const __m512 eff_m_even = _mm512_mul_ps(vM_even, _mm512_cvtepi32_ps(_mm512_and_si512(mg32, mask_u8)));
                const __m512 eff_m_odd = _mm512_mul_ps(vM_odd, _mm512_cvtepi32_ps(_mm512_srli_epi32(mg32, 8)));

                const __m512 vsum_x0 = _mm512_set1_ps(sum_x0);
                acc_e0 = _mm512_fmadd_ps(eff_s_even, grp_e0, acc_e0);
                acc_e0 = _mm512_fmadd_ps(eff_m_even, vsum_x0, acc_e0);
                acc_o0 = _mm512_fmadd_ps(eff_s_odd, grp_o0, acc_o0);
                acc_o0 = _mm512_fmadd_ps(eff_m_odd, vsum_x0, acc_o0);

                const __m512 vsum_x1 = _mm512_set1_ps(sum_x1);
                acc_e1 = _mm512_fmadd_ps(eff_s_even, grp_e1, acc_e1);
                acc_e1 = _mm512_fmadd_ps(eff_m_even, vsum_x1, acc_e1);
                acc_o1 = _mm512_fmadd_ps(eff_s_odd, grp_o1, acc_o1);
                acc_o1 = _mm512_fmadd_ps(eff_m_odd, vsum_x1, acc_o1);
            }
        }

        store_interleaved_bf16_32(y0 + p * kQ4nxRows, acc_e0, acc_o0);
        store_interleaved_bf16_32(y1 + p * kQ4nxRows, acc_e1, acc_o1);
    }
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
    const __m512i mask_u8 = _mm512_set1_epi32(0xFF);
    const __m512i mask_hi16 = _mm512_set1_epi32(static_cast<int>(0xFFFF0000u));

    size_t tok = 0;
    for (; tok + 2 <= m_tokens; tok += 2) {
        compute_q4k_pblock_range_2tok(
            x_f32 + (tok + 0) * k_dim,
            x_f32 + (tok + 1) * k_dim,
            k_dim,
            w,
            y + (tok + 0) * w.rows,
            y + (tok + 1) * w.rows,
            p_begin,
            p_end);
    }

    for (; tok < m_tokens; ++tok) {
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

                const __m512i raw_S = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(S_ptr));
                const __m512 vS_even = _mm512_castsi512_ps(_mm512_slli_epi32(raw_S, 16));
                const __m512 vS_odd = _mm512_castsi512_ps(_mm512_and_si512(raw_S, mask_hi16));
                const __m512i raw_M = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(Mneg_ptr));
                const __m512 vM_even = _mm512_castsi512_ps(_mm512_slli_epi32(raw_M, 16));
                const __m512 vM_odd = _mm512_castsi512_ps(_mm512_and_si512(raw_M, mask_hi16));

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
                    const __m512i sg32 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sg)));
                    const __m512 eff_s_even = _mm512_mul_ps(vS_even, _mm512_cvtepi32_ps(_mm512_and_si512(sg32, mask_u8)));
                    const __m512 eff_s_odd = _mm512_mul_ps(vS_odd, _mm512_cvtepi32_ps(_mm512_srli_epi32(sg32, 8)));
                    const __m512i mg32 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mg)));
                    const __m512 eff_m_even = _mm512_mul_ps(vM_even, _mm512_cvtepi32_ps(_mm512_and_si512(mg32, mask_u8)));
                    const __m512 eff_m_odd = _mm512_mul_ps(vM_odd, _mm512_cvtepi32_ps(_mm512_srli_epi32(mg32, 8)));

                    const __m512 vsum_x = _mm512_set1_ps(sum_x);
                    acc_even = _mm512_fmadd_ps(eff_s_even, grp_even, acc_even);
                    acc_even = _mm512_fmadd_ps(eff_m_even, vsum_x, acc_even);
                    acc_odd = _mm512_fmadd_ps(eff_s_odd, grp_odd, acc_odd);
                    acc_odd = _mm512_fmadd_ps(eff_m_odd, vsum_x, acc_odd);
                }
            }

            store_interleaved_bf16_32(y_row + p * kQ4nxRows, acc_even, acc_odd);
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
    convert_bf16_to_f32_avx512(x, x_f32.data(), x_f32.size());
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

void ILinearExecutor::linear_q4k_m2_split(
    const bf16_t* x, const Q4KView& w, bf16_t* y0, bf16_t* y1) {
    std::vector<bf16_t> tmp(2 * w.rows);
    linear_q4k(x, w, tmp.data(), 2);
    std::memcpy(y0, tmp.data(), w.rows * sizeof(bf16_t));
    std::memcpy(y1, tmp.data() + w.rows, w.rows * sizeof(bf16_t));
}

void CpuAvx512LinearExecutor::linear_q4k_m2_split(
    const bf16_t* x, const Q4KView& w, bf16_t* y0, bf16_t* y1) {
    std::vector<float> x_f32(2 * w.cols);
    convert_bf16_to_f32_avx512(x, x_f32.data(), x_f32.size());
    const size_t grain = std::max<size_t>(1, w.p_blocks / (pool_.num_threads() * 2));
    pool_.parallel_for(w.p_blocks, grain, [&](size_t pb, size_t pe) {
        compute_q4k_pblock_range_2tok(
            x_f32.data(), x_f32.data() + w.cols, w.cols, w, y0, y1, pb, pe);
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

void ILinearExecutor::linear_q4k_decode_mlp_m2(
    const bf16_t* x, const Q4KView& gate_up, const Q4KView& down, bf16_t* y) {
    const size_t half = gate_up.rows / 2;
    std::vector<bf16_t> act(2 * half);
    linear_q4k_swiglu(x, gate_up, act.data(), 2);
    linear_q4k(act.data(), down, y, 2);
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
    if (m_tokens >= 16 && w.rows < 64) {
        const size_t raw_grain = std::max<size_t>(8, m_tokens / (pool_.num_threads() * 2));
        const size_t t_grain = ((raw_grain + 7) / 8) * 8;
        pool_.parallel_for(m_tokens, t_grain, [&](size_t tb, size_t te) {
            compute_q8_rowmajor_block(x + tb * w.cols, w, y + tb * w.rows, te - tb, 0, w.rows);
        });
        return;
    }

    if (w.rows < 64) {
        compute_q8_rowmajor_block(x, w, y, m_tokens, 0, w.rows);
        return;
    }

    const size_t grain = std::max<size_t>(8, w.rows / (pool_.num_threads() * 2));
    pool_.parallel_for(w.rows, grain, [&](size_t r_begin, size_t r_end) {
        compute_q8_rowmajor_block(x, w, y, m_tokens, r_begin, r_end);
    });
}

void CpuAvx512LinearExecutor::linear_bf16_f32(
    const bf16_t* x, const BF16View& w, float* y, size_t m_tokens) {
    if (m_tokens >= 16 && w.rows < 64) {
        const size_t raw_grain = std::max<size_t>(8, m_tokens / (pool_.num_threads() * 2));
        const size_t t_grain = ((raw_grain + 7) / 8) * 8;
        pool_.parallel_for(m_tokens, t_grain, [&](size_t tb, size_t te) {
            compute_bf16_f32_block(x + tb * w.cols, w, y + tb * w.rows, te - tb, 0, w.rows);
        });
        return;
    }

    if (w.rows < 64) {
        compute_bf16_f32_block(x, w, y, m_tokens, 0, w.rows);
        return;
    }

    const size_t grain = std::max<size_t>(8, w.rows / (pool_.num_threads() * 2));
    pool_.parallel_for(w.rows, grain, [&](size_t r_begin, size_t r_end) {
        compute_bf16_f32_block(x, w, y, m_tokens, r_begin, r_end);
    });
}

}  // namespace raon
