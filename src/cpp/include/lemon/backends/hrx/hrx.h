#pragma once

#include "lemon/backends/backend_descriptor.h"

#include <set>
#include <string>

namespace lemon {
namespace backends {
namespace hrx {

inline const std::set<std::string>& reserved_custom_arg_flags() {
    static const std::set<std::string> kReservedCustomArgFlags = {
        "-c",
        "-dev",
        "-dr",
        "-hf",
        "-hff",
        "-hfr",
        "-m",
        "-mm",
        "-mu",
        "--ctx-size",
        "--device",
        "--docker-repo",
        "--hf-file",
        "--hf-repo",
        "--jinja",
        "--metrics",
        "--mmproj",
        "--model",
        "--model-url",
        "--no-jinja",
        "--port",
        "--rerank",
        "--reranking",
    };
    return kReservedCustomArgFlags;
}

inline const BackendDescriptor descriptor = {
    /*recipe*/          "llamacpp-hrx",
    /*display_name*/    "HRX GPU",
    /*binary*/          "llama-server",
    /*config_section*/  "hrx",
    /*default_device*/  DEVICE_GPU,
    /*slot_policy*/     SlotPolicy::Standard,
    /*selectable_backend*/ false,
    /*uses_ctx_size*/   true,
    /*dynamic_models*/  false,
    /*options*/ {
        {"hrx_args", "--hrx-args", "", "ARGS",
         "Custom arguments to pass to the HRX llama-server", "HRX Options"},
    },
    /*support*/ {
        {"hrx", BackendTier::Experimental, BackendFormat::Native, {"linux"},
         {{"amd_gpu", {"gfx1100", "gfx1151"}}},
         "AMD GPUs (gfx1100, gfx1151)",
         {{"gfx1100", {/*os*/ {"linux"}, /*channels*/ {}}},
          {"gfx1151", {/*os*/ {"linux"}, /*channels*/ {}}}}},
    },
    /*about*/ {
        {"hrx", {"Early access for AMD's experimental HRX GPU backend for llama.cpp.",
                 "AMD ROCm", "AMD ROCm", "MIT", "https://github.com/ROCm/ggml-staging-automation"}},
    },
    /*supported_modes*/ {"chat", "embeddings", "reranking", "classification"},
    /*required_checkpoints*/ {"main"},
    /*optional_checkpoints*/ {"mmproj", "draft"},
    /*default_capabilities*/ {},
    /*web_display_name*/ "",
    /*rocm_channels*/   {},
    /*exposes_prometheus_metrics*/ true,
    /*rocm_requires_cwsr_fix*/ false,
    /*version_policy*/  VersionPolicy::Exact,
    /*self_manages_downloads*/ false,
    /*takes_args*/      true,
    /*arg_variants*/    {},
    /*bin_variants*/    {"hrx"},
    /*config_extra*/    nlohmann::json::object(),
    /*streams_model_from_storage*/ false,
    /*containers*/ {},
    // SystemOne decision models (ISystemOneServer); validate_load refuses a
    // zero-shot prompt router, whose rule head only the llamacpp recipe applies.
    /*mode_capability_requirements*/ {{"classification", {"systemone"}}},
};

}  // namespace hrx
}  // namespace backends
}  // namespace lemon
