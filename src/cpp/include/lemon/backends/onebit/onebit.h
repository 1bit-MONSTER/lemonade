#pragma once
// onebit: the 1bit engine (github.com/1bit-MONSTER/engine) as a backend.
//
// The engine is one binary, `1bit`, that serves one model behind an
// OpenAI-compatible API on whichever device runs it: `1bit serve -m <model>
// --port <p> --device <auto|cpu|hrx|npu>`. Lemonade's own
// llamacpp backends serve every other GPU. Lemonade downloads and resolves
// GGUF checkpoints exactly as for llamacpp, launches `1bit serve` on the
// selected backend, and forwards OpenAI requests to it. CPU and Loom loads keep the engine in the
// request path. Other GGUF loads can opt into using the executable returned by
// `1bit serve ... --print-backend` directly (one hop; $LEMONADE_ONEBIT_ONE_HOP=1 enables it; the
// engine's docs/serve.md, "One hop from Lemonade"). `1bit` is installed
// separately (like flm); its path comes from $LEMONADE_ONEBIT_BIN (the service
// environment), then `1bit` on PATH. It is never taken from a load request.
#include "lemon/backends/backend_descriptor.h"

#include <nlohmann/json.hpp>

namespace lemon {
namespace backends {
namespace onebit {

inline const BackendDescriptor descriptor = {
    /*recipe*/          "onebit",
    /*display_name*/    "1bit engine (CPU, NPU, HRX)",
    /*binary*/          "1bit",
    /*config_section*/  "onebit",
    /*default_device*/  DEVICE_GPU,
    /*slot_policy*/     SlotPolicy::Standard,
    /*selectable_backend*/ true,   // onebit_backend / --onebit: the device 1bit serve runs on
    /*uses_ctx_size*/   true,      // passed to 1bit serve as --ctx-size
    /*dynamic_models*/  false,
    /*options*/ {
        {"onebit_backend", "--onebit", "", "BACKEND",
         "Device 1bit serve runs the model on: auto, cpu, hrx, npu or vulkan (Windows)", "1bit Options"},
        // engine#46-port (upstream v2026.46.2 breaking change 3): every option says whether a CLIENT should offer
        // a control for it. `onebit_args` is an allow-listed pass-through to `1bit serve` and `onebit_pm_experts` is
        // a file path inside our own package - neither is a preference a user picks, and showing them invites a
        // broken serve that reads as a model failure. `onebit_pm` and `onebit_backend` stay configurable: they are
        // the two choices this backend actually offers.
        {"onebit_args", "--onebit-args", "", "ARGS",
         "Extra tuning arguments for 1bit serve (allow-listed; see onebit::allowed_arg_flags)", "1bit Options",
         /*user_configurable=*/false},
        {"onebit_pm", "--onebit-pm", false, "BOOL",
         "Project Manager: the model answers or delegates each chat to an expert model this Lemonade runs (1bit serve --pm)", "1bit Options"},
        {"onebit_pm_experts", "--onebit-pm-experts", "", "PATH",
         "Experts file for --onebit-pm (default: the engine's built-in config/pm-experts.json)", "1bit Options",
         /*user_configurable=*/false},
    },
    /*support*/ {
        {"hrx", BackendTier::Guest, BackendFormat::Native, {"linux"}, {{"amd_gpu", {"gfx1151"}}}, "Strix Halo iGPU through AMD's HRX"},
        {"npu", BackendTier::Guest, BackendFormat::Native, {"linux"}, {{"amd_npu", {"XDNA2"}}}, "XDNA2 NPU (1bit NPU model directories)"},
        {"cpu", BackendTier::Guest, BackendFormat::Native, {"linux", "windows"}, {{"cpu", {"x86_64"}}}, "x86_64 CPU through 1bit serve (Linux, Windows)"},
        // engine#3883 Windows step 2: `1bit serve --device vulkan` on Windows (1bit.exe + ggml-vulkan.dll; vulkan-1.dll
        // comes with the GPU driver). Explicit only: the engine's `auto` keeps the CPU on Windows until a measured row
        // earns a GPU family there, so this backend is a choice, never a default.
        {"vulkan", BackendTier::Guest, BackendFormat::Native, {"windows"}, {{"cpu", {"x86_64"}}, {"amd_gpu", {}}, {"nvidia_gpu", {}}}, "Vulkan GPUs on Windows through 1bit serve --device vulkan"},
    },
    // `classification` is here because `OnebitServer` derives from `LlamaCppServer`, which
    // implements `IClassificationServer` (zero-shot labels answered through /v1/systemone). The
    // descriptor's capabilities are derived from the base classes, so the interface is stamped
    // whether or not this list names it -- and upstream's contract test requires the two to agree
    // in both directions (`test_backend_mode_contract`: "implemented and not declared agree").
    // Leaving it out made the pinned tree's own suite fail on this backend (found validating the
    // v2026.46.2 pin, engine#2282).
    // v2026.47.1 inserted `about` immediately before `supported_modes` in BackendDescriptor, and this
    // descriptor is built positionally, so every value below shifted one slot: the mode list landed in the
    // `about` map and the build stopped at "could not convert ... from brace-enclosed initializer list".
    // v2026.47.1's test_backend_contracts ("backend about") requires an entry for every backend in
    // `support`, so each variant names the engine it runs (the 1bit engine, one binary for all devices).
    /*about*/ {
        {"cpu", {"The 1bit engine serving GGUF models on an x86_64 CPU (Linux, Windows).",
                 "1bit-MONSTER", "1bit-MONSTER", "Apache-2.0", "https://github.com/1bit-MONSTER/engine"}},
        {"hrx", {"The 1bit engine on the Strix Halo iGPU through AMD's HRX runtime.",
                 "1bit-MONSTER", "1bit-MONSTER", "Apache-2.0", "https://github.com/1bit-MONSTER/engine"}},
        {"npu", {"The 1bit engine on the XDNA2 NPU, serving 1bit NPU model directories.",
                 "1bit-MONSTER", "1bit-MONSTER", "Apache-2.0", "https://github.com/1bit-MONSTER/engine"}},
        {"vulkan", {"The 1bit engine on a Vulkan GPU on Windows (ggml-vulkan beside 1bit.exe).",
                 "1bit-MONSTER", "1bit-MONSTER", "Apache-2.0", "https://github.com/1bit-MONSTER/engine"}},
    },
    /*supported_modes*/ {"chat", "embeddings", "reranking", "classification"},  // `1bit serve --embedding / --reranking`
    /*required_checkpoints*/ {"main"},
    /*optional_checkpoints*/ {"mmproj", "draft"},  // catalogue rows carry a vision projector and MTP draft
    /*default_capabilities*/ {},
    /*web_display_name*/ "1bit engine",
    /*rocm_channels*/   {},
    /*exposes_prometheus_metrics*/ false,
    /*rocm_requires_cwsr_fix*/ false,
    /*version_policy*/  VersionPolicy::AtLeast,  // installed separately, like flm
    /*self_manages_downloads*/ false,            // Lemonade downloads the GGUF, as for llamacpp
    /*takes_args*/      true,
    /*arg_variants*/    {},
    /*bin_variants*/    {},
    /*config_extra*/    nlohmann::json::object(),
};

// An NPU model directory: the engine's NPU route runs Q4NX weights (model.q4nx, config.json,
// tokenizer.json) with its own kernels, as the whole checkpoint repo, not one file. What it can run on
// is a property of the checkpoint, not of the caller's `--onebit` choice: `1bit serve` refuses an NPU
// pack on any other device ("an NPU model directory runs on --device npu"). Exposed because the
// router's NPU-exclusivity decision needs the same answer before a server exists.
bool is_npu_model_path(const std::string& path);

}  // namespace onebit
}  // namespace backends
}  // namespace lemon
