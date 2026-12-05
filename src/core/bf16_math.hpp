#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace raon {

using bf16_t = uint16_t;

inline float bf16_to_f32(bf16_t h) noexcept {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline bf16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    // Preserve NaN payload while avoiding normal rounding overflow on NaN.
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<bf16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<bf16_t>(u >> 16);
}

inline float sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline float logsigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        return -std::log1p(std::exp(-x));
    }
    return x - std::log1p(std::exp(x));
}

inline float silu_f32(float x) noexcept {
    return x * sigmoid_f32(x);
}

inline float gelu_tanh_f32(float x) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

inline void rms_norm_f32_to_f32(
    const float* x, const bf16_t* weight, float* out, size_t dim, float eps) noexcept {
    double sum_sq = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        const double v = static_cast<double>(x[i]);
        sum_sq += v * v;
    }
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(dim)) + eps);
    for (size_t i = 0; i < dim; ++i) {
        out[i] = x[i] * inv_rms * bf16_to_f32(weight[i]);
    }
}

inline void rms_norm_bf16_to_bf16(
    const bf16_t* x, const bf16_t* weight, bf16_t* out, size_t dim, float eps) noexcept {
    double sum_sq = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        const double v = static_cast<double>(bf16_to_f32(x[i]));
        sum_sq += v * v;
    }
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(dim)) + eps);
    for (size_t i = 0; i < dim; ++i) {
        out[i] = f32_to_bf16_rne(bf16_to_f32(x[i]) * inv_rms * bf16_to_f32(weight[i]));
    }
}

inline void rms_norm_f32_to_bf16(
    const float* x, const bf16_t* weight, bf16_t* out, size_t dim, float eps) noexcept {
    double sum_sq = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        const double v = static_cast<double>(x[i]);
        sum_sq += v * v;
    }
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(dim)) + eps);
    for (size_t i = 0; i < dim; ++i) {
        out[i] = f32_to_bf16_rne(x[i] * inv_rms * bf16_to_f32(weight[i]));
    }
}

}  // namespace raon
