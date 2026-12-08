#define FLM_MODEL_EXTENSION_IMPLEMENTATION
#include "AutoModel/model_extension.h"
#include "raon_frontend.hpp"
#include "raon_model.hpp"
#include "xrt_linear_executor.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>

#ifdef _WIN32
#include <windows.h>
#else
#include <limits.h>
#include <unistd.h>
#endif

namespace {

constexpr const char* kExtensionName = "raon1-nano-npu";
constexpr const char* kExtensionVersion = "0.3.0";
constexpr const char* kFamily = "raon1_nano";
constexpr const char* kBackend = "flm_npu";
constexpr const char* kProvider = "raon1_nano_ext";
constexpr int32_t kForcedEosIds[] = {259202, 259200};

std::string to_string(flm_span_v1 s) {
    return s.data ? std::string(static_cast<const char*>(s.data), s.size) : std::string();
}

void set_error(const flm_error_sink_v1* sink, std::string_view msg) noexcept {
    if (sink && sink->set_error) {
        sink->set_error(sink->context, msg.data(), msg.size());
    }
}

template <class Fn>
int guard(const flm_error_sink_v1* error, Fn&& fn) {
    try {
        std::forward<Fn>(fn)();
        return FLM_MODEL_EXTENSION_STATUS_OK;
    } catch (const std::invalid_argument& e) {
        set_error(error, e.what());
        return FLM_MODEL_EXTENSION_STATUS_INVALID_ARGUMENT;
    } catch (const std::exception& e) {
        set_error(error, e.what());
    } catch (...) {
        set_error(error, "unknown raon1-nano-npu backend exception");
    }
    return FLM_MODEL_EXTENSION_STATUS_ERROR;
}

std::filesystem::path host_executable_dir() {
#ifdef _WIN32
    wchar_t buf[MAX_PATH * 4]{};
    const DWORD len = GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(std::size(buf)));
    if (len > 0 && len < std::size(buf)) {
        return std::filesystem::path(buf).parent_path();
    }
    return {};
#else
    char buf[PATH_MAX]{};
    const ssize_t len = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (len > 0) {
        buf[len] = '\0';
        return std::filesystem::path(buf).parent_path();
    }
    return {};
#endif
}

std::string resolve_mm_xclbin(const flm_backend_create_context_v1& ctx) {
    namespace fs = std::filesystem;
    if (const char* env_xclbin = std::getenv("RAON_MM_XCLBIN"); env_xclbin && *env_xclbin) {
        std::error_code ec;
        if (fs::is_regular_file(env_xclbin, ec)) return env_xclbin;
    }
    const fs::path ext_root(to_string(ctx.extension_root));
    const fs::path asset_root(to_string(ctx.asset_root));
    const fs::path exe_dir = host_executable_dir();
    const fs::path candidates[] = {
        ext_root.empty() ? fs::path{} : (ext_root / "xclbins" / "mm_rtm2_glu.xclbin"),
        asset_root.empty() ? fs::path{} : (asset_root / "xclbins" / "mm_rtm2_glu.xclbin"),
        exe_dir.empty() ? fs::path{} : (exe_dir / "xclbins" / "D3-Edge-NPU2" / "mm_rtm2_glu.xclbin"),
        exe_dir.empty() ? fs::path{} : (exe_dir / "xclbins" / "Qwen3.5-4B-NPU2" / "mm_rtm2_glu.xclbin"),
        exe_dir.empty() ? fs::path{} : (exe_dir / ".." / "share" / "flm" / "xclbins" / "D3-Edge-NPU2" / "mm_rtm2_glu.xclbin"),
        ext_root.empty() ? fs::path{} : (ext_root / "xclbins" / "mm.xclbin"),
        asset_root.empty() ? fs::path{} : (asset_root / "xclbins" / "mm.xclbin"),
        asset_root.empty() ? fs::path{} : (asset_root / "xclbins" / "Qwen3.5-2B-NPU2" / "mm.xclbin"),
        exe_dir.empty() ? fs::path{} : (exe_dir / "xclbins" / "Qwen3.5-2B-NPU2" / "mm.xclbin"),
        exe_dir.empty() ? fs::path{} : (exe_dir / "xclbins" / "Qwen3.5-4B-NPU2" / "mm.xclbin"),
        exe_dir.empty() ? fs::path{} : (exe_dir / "xclbins" / "Qwen3.5-0.8B-NPU2" / "mm.xclbin"),
        exe_dir.empty() ? fs::path{} : (exe_dir / ".." / "share" / "flm" / "xclbins" / "Qwen3.5-2B-NPU2" / "mm.xclbin"),
    };
    for (const auto& p : candidates) {
        std::error_code ec;
        if (!p.empty() && fs::is_regular_file(p, ec)) {
            return p.lexically_normal().string();
        }
    }
    return {};
}

std::string resolve_lm_head_xclbin(const flm_backend_create_context_v1& ctx) {
    namespace fs = std::filesystem;
    if (const char* env_xclbin = std::getenv("RAON_LM_HEAD_XCLBIN"); env_xclbin && *env_xclbin) {
        std::error_code ec;
        if (fs::is_regular_file(env_xclbin, ec)) return env_xclbin;
    }
    const fs::path ext_root(to_string(ctx.extension_root));
    const fs::path asset_root(to_string(ctx.asset_root));
    const fs::path candidates[] = {
        ext_root.empty() ? fs::path{} : (ext_root / "xclbins" / "raon_lm_head_q8.xclbin"),
        asset_root.empty() ? fs::path{} : (asset_root / "xclbins" / "raon_lm_head_q8.xclbin"),
    };
    for (const auto& p : candidates) {
        std::error_code ec;
        if (!p.empty() && fs::is_regular_file(p, ec)) {
            return p.lexically_normal().string();
        }
    }
    return {};
}

std::string resolve_decode_gemv_xclbin(const flm_backend_create_context_v1& ctx) {
    namespace fs = std::filesystem;
    if (const char* env_xclbin = std::getenv("RAON_DECODE_GEMV_XCLBIN"); env_xclbin && *env_xclbin) {
        std::error_code ec;
        if (fs::is_regular_file(env_xclbin, ec)) return env_xclbin;
    }
    const fs::path ext_root(to_string(ctx.extension_root));
    const fs::path asset_root(to_string(ctx.asset_root));
    const fs::path candidates[] = {
        ext_root.empty() ? fs::path{} : (ext_root / "xclbins" / "raon_decode_gemv.xclbin"),
        asset_root.empty() ? fs::path{} : (asset_root / "xclbins" / "raon_decode_gemv.xclbin"),
    };
    for (const auto& p : candidates) {
        std::error_code ec;
        if (!p.empty() && fs::is_regular_file(p, ec)) {
            return p.lexically_normal().string();
        }
    }
    return {};
}

std::string resolve_mla_prefill_xclbin(const flm_backend_create_context_v1& ctx) {
    namespace fs = std::filesystem;
    if (const char* env_xclbin = std::getenv("RAON_MLA_PREFILL_XCLBIN"); env_xclbin && *env_xclbin) {
        std::error_code ec;
        if (fs::is_regular_file(env_xclbin, ec)) return env_xclbin;
    }
    const fs::path ext_root(to_string(ctx.extension_root));
    const fs::path asset_root(to_string(ctx.asset_root));
    const fs::path candidates[] = {
        ext_root.empty() ? fs::path{} : (ext_root / "xclbins" / "raon_mla_prefill.xclbin"),
        asset_root.empty() ? fs::path{} : (asset_root / "xclbins" / "raon_mla_prefill.xclbin"),
    };
    for (const auto& p : candidates) {
        std::error_code ec;
        if (!p.empty() && fs::is_regular_file(p, ec)) {
            return p.lexically_normal().string();
        }
    }
    return {};
}

class RaonBackend {
public:
    explicit RaonBackend(const flm_backend_create_context_v1& ctx) {
        const std::string model_path = to_string(ctx.model_path);
        const uint32_t max_ctx = ctx.context_length > 0 ? ctx.context_length : 32768u;
        model_.load(model_path, max_ctx);

        std::string resolved_xclbin;
        std::string resolved_lm_head_xclbin;
        std::string resolved_decode_gemv_xclbin;
        std::string resolved_mla_prefill_xclbin;
#ifdef RAON_HAS_XRT
#if defined(FLM_USE_HRX)
        const bool runtime_ok = (ctx.npu_runtime == FLM_MODEL_EXTENSION_NPU_RUNTIME_HRX);
#else
        const bool runtime_ok =
            (ctx.runtime_device_handle != nullptr &&
             ctx.npu_runtime == FLM_MODEL_EXTENSION_NPU_RUNTIME_XRT);
#endif
        if (runtime_ok) {
            resolved_xclbin = resolve_mm_xclbin(ctx);
            resolved_lm_head_xclbin = resolve_lm_head_xclbin(ctx);
            resolved_decode_gemv_xclbin = resolve_decode_gemv_xclbin(ctx);
            resolved_mla_prefill_xclbin = resolve_mla_prefill_xclbin(ctx);
            if (!resolved_xclbin.empty()) {
                raon::XrtExecutorConfig xcfg;
#if defined(FLM_USE_HRX)
                xcfg.borrowed_xcl_handle = nullptr;
#else
                xcfg.borrowed_xcl_handle = ctx.runtime_device_handle;
#endif
                xcfg.mm_xclbin_path = resolved_xclbin;
                xcfg.lm_head_xclbin_path = resolved_lm_head_xclbin;
                xcfg.decode_gemv_xclbin_path = resolved_decode_gemv_xclbin;
                xcfg.mla_prefill_xclbin_path = resolved_mla_prefill_xclbin;
                xcfg.npu_min_tokens = 16;
                xcfg.enable_preemption = (ctx.enable_preemption != 0);
                model_.set_linear_executor(
                    std::make_unique<raon::HrxNpuLinearExecutor>(model_.thread_pool(), xcfg));
            }
        }
#endif
        if (model_.linear_executor()->is_npu_active()) {
            const std::filesystem::path xp(resolved_xclbin);
            const std::filesystem::path lhp(resolved_lm_head_xclbin);
            const std::filesystem::path dgp(resolved_decode_gemv_xclbin);
            const std::filesystem::path mlap(resolved_mla_prefill_xclbin);
#if defined(RAON_HAS_XRT)
            const char* npu_rt_label = raon::kNpuRuntimeBackend;
#else
            const char* npu_rt_label = "npu";
#endif
            std::cout << "[raon1-nano-npu] " << npu_rt_label << " NPU offload active (mm.xclbin: "
                      << xp.filename().string()
                      << (model_.linear_executor()->is_decode_gemv_npu_active()
                              ? (", decode_gemv: " + dgp.filename().string())
                              : (model_.linear_executor()->is_lm_head_npu_active()
                                     ? (", lm_head: " + lhp.filename().string())
                                     : ""))
                      << (model_.linear_executor()->is_mla_prefill_npu_active()
                              ? (std::string(", mla_prefill: ") + mlap.filename().string() +
                                 (model_.linear_executor()->is_prefill_switch_active() ? " [ctrlpkt-switch]" : ""))
                              : "")
                      << (model_.linear_executor()->supports_prefill_fused_mlp()
                              ? ", prefill_mlp=runlist"
                              : "")
                      << (model_.linear_executor()->is_decode_split_switch_active()
                              ? ", decode_split_switch=on"
                              : "")
                      << ")" << std::endl;
        } else {
            std::cout << "[raon1-nano-npu] NPU offload inactive (CPU AVX-512 fallback)"
                      << std::endl;
        }
        const auto& pool = model_.thread_pool();
        std::cout << "[raon1-nano-npu] runtime: threads=" << pool.num_threads()
                  << ", game_mode=" << (pool.game_mode() ? "on" : "off")
                  << ", affinity=0x" << std::hex << pool.affinity_mask() << std::dec
                  << ", priority=" << pool.priority_name()
                  << ", decode_npu_min_mb=" << (model_.linear_executor()->decode_gemv_min_bytes() / (1024.0 * 1024.0))
                  << ", mla_decode=" << (model_.linear_executor()->is_mla_decode_npu_active() ? "on" : "off")
                  << "(min_kv=" << model_.linear_executor()->mla_decode_min_kv() << ")"
                  << ", prefix_cache_mb=" << (model_.prefix_cache_budget_bytes() / (1024.0 * 1024.0))
                  << ", prefix_stride=" << model_.prefix_cache_stride_tokens()
                  << ", mtp=" << (model_.is_mtp_active() ? "on(k=1)" : (model_.has_mtp() ? "disabled" : "none"))
                  << ", pl_ngram=" << model_.prompt_lookup_ngram()
                  << std::endl;
    }

    raon::RaonModel& model() noexcept { return model_; }

private:
    raon::RaonModel model_;
};

int cb_forward(void* obj, int32_t token, flm_bf16_view_v1* out, const flm_error_sink_v1* err) {
    if (!obj || !out) return FLM_MODEL_EXTENSION_STATUS_INVALID_ARGUMENT;
    return guard(err, [&] {
        auto& m = static_cast<RaonBackend*>(obj)->model();
        const raon::bf16_t* logits = m.forward(token);
        *out = {logits, m.config().vocab_size};
    });
}

int cb_prefill(void* obj, const int32_t* tokens, size_t count,
               const flm_prefill_payload_v1* payload, flm_bf16_view_v1* out,
               const flm_error_sink_v1* err) {
    if (!obj || (!tokens && count != 0) || !out) {
        return FLM_MODEL_EXTENSION_STATUS_INVALID_ARGUMENT;
    }
    if (payload && payload->object) {
        return FLM_MODEL_EXTENSION_STATUS_UNSUPPORTED;
    }
    return guard(err, [&] {
        auto& m = static_cast<RaonBackend*>(obj)->model();
        const auto before = m.prefix_cache_stats();
        const auto t0 = std::chrono::steady_clock::now();
        const raon::bf16_t* logits = m.prefill(tokens, count);
        const auto t1 = std::chrono::steady_clock::now();
        const auto after = m.prefix_cache_stats();
        if (after.reused_tokens > before.reused_tokens) {
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const uint64_t reused = after.reused_tokens - before.reused_tokens;
            const uint64_t zero_copy = after.zero_copy_mla_tokens - before.zero_copy_mla_tokens;
            std::cout << "[raon1-nano-npu] prefix_cache HIT: reused=" << reused << "/" << count
                      << " tok (zero_copy_mla=" << zero_copy << ", elapsed=" << ms
                      << " ms, used_mb=" << (after.used_bytes / (1024.0 * 1024.0)) << ")"
                      << std::endl;
        }
        *out = {logits, m.config().vocab_size};
    });
}

int cb_set_context_length(void* obj, int32_t len, const flm_error_sink_v1* err) {
    if (!obj) return FLM_MODEL_EXTENSION_STATUS_INVALID_ARGUMENT;
    return guard(err, [&] {
        static_cast<RaonBackend*>(obj)->model().set_context_length(len);
    });
}

int cb_update_max_length(void* obj, uint32_t max_len, const flm_error_sink_v1* err) {
    if (!obj) return FLM_MODEL_EXTENSION_STATUS_INVALID_ARGUMENT;
    return guard(err, [&] {
        static_cast<RaonBackend*>(obj)->model().update_max_length(max_len);
    });
}

int cb_clear_context(void* obj, const flm_error_sink_v1* err) {
    if (!obj) return FLM_MODEL_EXTENSION_STATUS_INVALID_ARGUMENT;
    return guard(err, [&] {
        static_cast<RaonBackend*>(obj)->model().clear_context();
    });
}

int cb_get_context_length(void* obj, int32_t* len, const flm_error_sink_v1* err) {
    if (!obj || !len) return FLM_MODEL_EXTENSION_STATUS_INVALID_ARGUMENT;
    return guard(err, [&] {
        *len = static_cast<RaonBackend*>(obj)->model().get_current_context_length();
    });
}

const flm_causal_lm_v1 kCausalLmTable = {
    sizeof(flm_causal_lm_v1),
    cb_forward,
    cb_prefill,
    cb_set_context_length,
    cb_update_max_length,
    cb_clear_context,
    cb_get_context_length,
};

int cb_checkpoint(void* obj, int32_t* ckpt, const flm_error_sink_v1* err) {
    if (!obj || !ckpt) return FLM_MODEL_EXTENSION_STATUS_INVALID_ARGUMENT;
    return guard(err, [&] {
        *ckpt = static_cast<RaonBackend*>(obj)->model().checkpoint();
    });
}

int cb_restore(void* obj, int32_t* ctx_len, const flm_error_sink_v1* err) {
    if (!obj || !ctx_len) return FLM_MODEL_EXTENSION_STATUS_INVALID_ARGUMENT;
    return guard(err, [&] {
        *ctx_len = static_cast<RaonBackend*>(obj)->model().restore();
    });
}

const flm_backend_state_v1 kStateTable = {
    sizeof(flm_backend_state_v1),
    cb_checkpoint,
    cb_restore,
};

const void* cb_query_capability(void* obj, uint32_t capability, uint32_t capability_abi) {
    if (!obj) return nullptr;
    if (capability == FLM_BACKEND_CAPABILITY_STATE && capability_abi == FLM_BACKEND_STATE_ABI_V1) {
        return &kStateTable;
    }
    return nullptr;
}

int create_backend(
    void*,
    const flm_backend_create_context_v1* context,
    flm_backend_instance_v1* instance,
    const flm_error_sink_v1* error) {
    if (!context ||
        context->struct_size < FLM_BACKEND_CREATE_CONTEXT_V1_MIN_SIZE ||
        !instance ||
        instance->struct_size < FLM_BACKEND_INSTANCE_V1_MIN_SIZE) {
        return FLM_MODEL_EXTENSION_STATUS_INVALID_ARGUMENT;
    }
    return guard(error, [&] {
        const size_t cap = instance->struct_size;
        auto backend = std::make_unique<RaonBackend>(*context);
        instance->struct_size = std::min(cap, sizeof(*instance));
        instance->object = backend.release();
        instance->destroy = [](void* p) { delete static_cast<RaonBackend*>(p); };
        instance->causal_lm = &kCausalLmTable;
        instance->detail = {kExtensionName, std::char_traits<char>::length(kExtensionName)};
        if (cap >= FLM_BACKEND_INSTANCE_V1_QUERY_CAPABILITY_SIZE) {
            instance->query_capability = cb_query_capability;
        }
    });
}

int register_raon_extension(
    const flm_model_extension_registrar_v1* registrar,
    const flm_error_sink_v1* error) {
    if (!registrar || registrar->struct_size < FLM_MODEL_EXTENSION_REGISTRAR_V1_FRONTEND_SIZE) {
        set_error(error, "Host registrar ABI is too old for raon1-nano-npu.");
        return FLM_MODEL_EXTENSION_STATUS_INVALID_ARGUMENT;
    }

    flm_backend_traits_v1 traits{};
    traits.struct_size = sizeof(flm_backend_traits_v1);
    traits.flags = FLM_BACKEND_TRAIT_REQUIRES_NPU_DEVICE;
    traits.max_context_length = 262144;
    traits.max_decode_length = 262144;
    traits.forced_bos_id = 0;
    traits.has_forced_bos_id = 0;
    traits.forced_eos_ids = kForcedEosIds;
    traits.forced_eos_ids_size = sizeof(kForcedEosIds) / sizeof(kForcedEosIds[0]);

    const int backend_status = registrar->register_backend_provider(
        registrar->host_context,
        kFamily,
        kBackend,
        kProvider,
        &traits,
        create_backend,
        nullptr);
    if (backend_status != FLM_MODEL_EXTENSION_STATUS_OK) {
        return backend_status;
    }

    return registrar->register_frontend_provider(
        registrar->host_context,
        kFamily,
        kProvider,
        raon_ext::CreateFrontend,
        nullptr);
}

const flm_model_extension_v1 kExtensionDescriptor = {
    sizeof(flm_model_extension_v1),
    FLM_MODEL_EXTENSION_ABI_V1,
#if defined(FLM_USE_HRX)
    FLM_MODEL_EXTENSION_NPU_RUNTIME_HRX,
#else
    FLM_MODEL_EXTENSION_NPU_RUNTIME_XRT,
#endif
    kExtensionName,
    kExtensionVersion,
    register_raon_extension,
};

}  // namespace

extern "C" FLM_MODEL_EXTENSION_EXPORT const flm_model_extension_v1*
flm_model_extension_query_v1(void) {
    return &kExtensionDescriptor;
}
