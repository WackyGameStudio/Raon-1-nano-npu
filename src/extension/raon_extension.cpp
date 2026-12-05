#define FLM_MODEL_EXTENSION_IMPLEMENTATION
#include "AutoModel/model_extension.h"

#include <cstring>
#include <string_view>

namespace {

constexpr const char* kExtensionName = "raon1-nano-npu";
constexpr const char* kExtensionVersion = "0.1.0";
constexpr const char* kFamily = "raon1_nano";
constexpr const char* kBackend = "flm_npu";
constexpr const char* kProvider = "raon1_nano_ext";
constexpr int32_t kForcedEosIds[] = {259202, 259200};

void set_error_message(const flm_error_sink_v1* error, std::string_view msg) noexcept {
    if (error && error->set_error) {
        error->set_error(error->context, msg.data(), msg.size());
    }
}

int create_backend_stub(
    void* /*factory_context*/,
    const flm_backend_create_context_v1* /*context*/,
    flm_backend_instance_v1* /*instance*/,
    const flm_error_sink_v1* error) {
    set_error_message(
        error,
        "raon1_nano backend is currently a Phase 0 stub; runtime execution is planned for Phase 2.");
    return FLM_MODEL_EXTENSION_STATUS_UNSUPPORTED;
}

int create_frontend_stub(
    void* /*factory_context*/,
    const flm_frontend_create_context_v1* /*context*/,
    flm_model_frontend_v1* /*frontend*/,
    const flm_error_sink_v1* error) {
    set_error_message(
        error,
        "raon1_nano frontend is currently a Phase 0 stub; runtime execution is planned for Phase 2.");
    return FLM_MODEL_EXTENSION_STATUS_UNSUPPORTED;
}

int register_raon_extension(
    const flm_model_extension_registrar_v1* registrar,
    const flm_error_sink_v1* error) {
    if (!registrar || registrar->struct_size < FLM_MODEL_EXTENSION_REGISTRAR_V1_FRONTEND_SIZE) {
        set_error_message(error, "Host registrar ABI is too old for raon1-nano-npu.");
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
        create_backend_stub,
        nullptr);
    if (backend_status != FLM_MODEL_EXTENSION_STATUS_OK) {
        return backend_status;
    }

    const int frontend_status = registrar->register_frontend_provider(
        registrar->host_context,
        kFamily,
        kProvider,
        create_frontend_stub,
        nullptr);
    return frontend_status;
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
