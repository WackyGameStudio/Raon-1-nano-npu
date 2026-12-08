#pragma once

#include "bf16_math.hpp"

#if defined(__AVX512F__)
#include <cstdlib>
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace raon {

struct Zen5CpuFeatures {
    bool avx512_vnni = false;
    bool avx512_bf16 = false;
};

namespace detail {

inline Zen5CpuFeatures detect_zen5_cpu_features() noexcept {
    Zen5CpuFeatures f{};
    if (const char* dis = std::getenv("RAON_DISABLE_ZEN5_ISA")) {
        if (dis[0] == '1' || dis[0] == 't' || dis[0] == 'T') {
            return f;
        }
    }
#if defined(_MSC_VER)
    int regs[4]{};
    __cpuidex(regs, 1, 0);
    const bool osxsave = (regs[2] & (1 << 27)) != 0;
    if (!osxsave) return f;
    const unsigned __int64 xcr0 = _xgetbv(0);
    if ((xcr0 & 0xE6u) != 0xE6u) return f;
    __cpuidex(regs, 0, 0);
    const int max_leaf = regs[0];
    if (max_leaf >= 7) {
        __cpuidex(regs, 7, 0);
        f.avx512_vnni = (regs[2] & (1 << 11)) != 0;
        if (regs[0] >= 1) {
            __cpuidex(regs, 7, 1);
            f.avx512_bf16 = (regs[0] & (1 << 5)) != 0;
        }
    }
#elif defined(__AVX512VNNI__) || defined(__AVX512BF16__)
    #ifdef __AVX512VNNI__
    f.avx512_vnni = true;
    #endif
    #ifdef __AVX512BF16__
    f.avx512_bf16 = true;
    #endif
#endif
    return f;
}

inline const Zen5CpuFeatures g_zen5_cpu_features = detect_zen5_cpu_features();

}  // namespace detail

inline const Zen5CpuFeatures& zen5_cpu_features() noexcept {
    return detail::g_zen5_cpu_features;
}

inline __m512 load_bf16_16_as_f32_v(const bf16_t* p) noexcept {
    const __m256i v16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m512i v32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16);
    return _mm512_castsi512_ps(v32);
}

inline __m512 load_i8_16_as_f32_v(const int8_t* p) noexcept {
    const __m128i v8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v8));
}

inline __m256i pack_f32_16_to_bf16_rne_v(__m512 v) noexcept {
#if defined(_MSC_VER) || defined(__AVX512BF16__)
    if (zen5_cpu_features().avx512_bf16) {
        return static_cast<__m256i>(_mm512_cvtneps_pbh(v));
    }
#endif
    const __m512i u = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i rounded = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    return _mm512_cvtepi32_epi16(_mm512_srli_epi32(rounded, 16));
}

inline __m512i pack_f32_32_to_bf16_rne_v(__m512 lo, __m512 hi) noexcept {
#if defined(_MSC_VER) || defined(__AVX512BF16__)
    if (zen5_cpu_features().avx512_bf16) {
        return static_cast<__m512i>(_mm512_cvtne2ps_pbh(hi, lo));
    }
#endif
    const __m256i h_lo = pack_f32_16_to_bf16_rne_v(lo);
    const __m256i h_hi = pack_f32_16_to_bf16_rne_v(hi);
    return _mm512_inserti64x4(_mm512_castsi256_si512(h_lo), h_hi, 1);
}

#if defined(_MSC_VER) || defined(__AVX512BF16__)
inline __m512 dpbf16_32_v(__m512 acc, __m512i a_bf16_32, __m512i b_bf16_32) noexcept {
    return _mm512_dpbf16_ps(
        acc,
        reinterpret_cast<__m512bh&>(a_bf16_32),
        reinterpret_cast<__m512bh&>(b_bf16_32));
}

inline __m512 dpbf16_32_v(__m512 acc, const bf16_t* a, const bf16_t* b) noexcept {
    return dpbf16_32_v(
        acc,
        _mm512_loadu_si512(reinterpret_cast<const __m512i*>(a)),
        _mm512_loadu_si512(reinterpret_cast<const __m512i*>(b)));
}
#endif

inline __m512 round_f32_16_bf16_v(__m512 v) noexcept {
    const __m512i u = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i rounded = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    const __m512i masked = _mm512_and_si512(rounded, _mm512_set1_epi32(static_cast<int>(0xFFFF0000u)));
    return _mm512_castsi512_ps(masked);
}

inline float hsum_f32_v(__m512 v) noexcept {
    const __m256 lo = _mm512_castps512_ps256(v);
    const __m256 hi = _mm512_extractf32x8_ps(v, 1);
    const __m256 s256 = _mm256_add_ps(lo, hi);
    const __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(s256), _mm256_extractf128_ps(s256, 1));
    const __m128 shuf = _mm_movehdup_ps(s128);
    const __m128 sums = _mm_add_ps(s128, shuf);
    const __m128 hi64 = _mm_movehl_ps(sums, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, hi64));
}

/// Fast vectorized exp(x) accurate to <1 ULP across [-87.33, +88.37].
inline __m512 exp_f32_avx512(__m512 x) noexcept {
    const __m512 clamped = _mm512_min_ps(
        _mm512_set1_ps(88.37f),
        _mm512_max_ps(_mm512_set1_ps(-87.33f), x));
    const __m512 n_f = _mm512_roundscale_ps(
        _mm512_mul_ps(clamped, _mm512_set1_ps(1.44269504088896341f)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    // Cody-Waite range reduction: ln2_hi has bottom 12 mantissa bits zero so n_f * ln2_hi is exact.
    __m512 r = _mm512_fnmadd_ps(n_f, _mm512_set1_ps(0.693145751953125f), clamped);
    r = _mm512_fnmadd_ps(n_f, _mm512_set1_ps(1.42860676533018705e-6f), r);

    __m512 p = _mm512_set1_ps(1.0f / 720.0f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));

    const __m512i exp_i = _mm512_slli_epi32(
        _mm512_add_epi32(_mm512_cvtps_epi32(n_f), _mm512_set1_epi32(127)),
        23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(exp_i));
}

inline __m512 sigmoid_f32_avx512(__m512 x) noexcept {
    const __m512 neg_x = _mm512_min_ps(
        _mm512_set1_ps(80.0f),
        _mm512_max_ps(_mm512_set1_ps(-80.0f), _mm512_sub_ps(_mm512_setzero_ps(), x)));
    const __m512 one = _mm512_set1_ps(1.0f);
    return _mm512_div_ps(one, _mm512_add_ps(one, exp_f32_avx512(neg_x)));
}

inline __m512 silu_f32_avx512(__m512 x) noexcept {
    return _mm512_mul_ps(x, sigmoid_f32_avx512(x));
}

inline __m512 gelu_tanh_f32_avx512(__m512 x) noexcept {
    const __m512 x2 = _mm512_mul_ps(x, x);
    const __m512 x3 = _mm512_mul_ps(x2, x);
    const __m512 inner = _mm512_fmadd_ps(_mm512_set1_ps(0.044715f), x3, x);
    // 0.5 * x * (1 + tanh(u)) == x * sigmoid(2 * u)
    const __m512 two_u = _mm512_mul_ps(_mm512_set1_ps(1.5957691216057308f), inner);
    return _mm512_mul_ps(x, sigmoid_f32_avx512(two_u));
}

}  // namespace raon
#endif  // __AVX512F__
