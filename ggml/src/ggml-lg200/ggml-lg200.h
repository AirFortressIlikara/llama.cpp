#pragma once

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// LG200 (2K3000) backend powered by lggpu-rt (KCD compute stack).
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_lg200_reg(void);

#ifdef __cplusplus
}
#endif
