#pragma once

#include "AutoModel/model_extension.h"

namespace raon_ext {

int CreateFrontend(
    void* factory_context,
    const flm_frontend_create_context_v1* context,
    flm_model_frontend_v1* frontend,
    const flm_error_sink_v1* error);

}  // namespace raon_ext
