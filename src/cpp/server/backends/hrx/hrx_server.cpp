/**
 * HRX reuses llama-server's protocol but supports only its local-GGUF chat,
 * embeddings, reranking and SystemOne decision-model startup branches, including
 * embedded MTP heads, a model's own mmproj, and a separate MTP draft checkpoint
 * (Gemma-4's MTP head ships as its own `mtp-*.gguf`). HF loading, prompt-router
 * rule heads, and generic GPU-runtime setup stay omitted because the qualified
 * bundle owns those choices. The test-visible launch builders remain local until
 * both HRX and llama.cpp can share a startup seam without either recipe's policy
 * leaking into the other.
 */

#include "lemon/backends/hrx/hrx_server.h"

#include "lemon/auto_tune.h"
#include "lemon/backend_manager.h"
#include "lemon/chat_context.h"
#include "lemon/backends/backend_ops.h"
#include "lemon/backends/backend_utils.h"
#include "lemon/backends/hrx/hrx.h"
#include "lemon/model_manager.h"
#include "lemon/utils/custom_args.h"
#include "lemon/utils/recipe_arg_resolver.h"

#include <lemon/utils/aixlog.hpp>

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace lemon {
namespace backends {

namespace {

void validate_supported_build_host() {
#if !defined(__linux__) || (!defined(__x86_64__) && !defined(__amd64__))
    throw std::runtime_error(
        "The HRX backend is available on Linux x86-64 only");
#endif
}

}  // namespace

namespace hrx {

std::vector<std::string> build_server_argv(const std::string& gguf_path,
                                           const std::string& mmproj_path,
                                           const std::string& draft_path,
                                           int ctx_size,
                                           int port,
                                           const std::string& hrx_args,
                                           bool embeddings,
                                           const std::optional<llamacpp::SingleBatchPlan>&
                                               single_batch,
                                           bool reranking,
                                           bool mtp) {
    std::vector<std::string> argv = {
        "-m", gguf_path,
        "--ctx-size", std::to_string(ctx_size),
        "--device", "HRX0",
        "--port", std::to_string(port),
        "--jinja",
        "--metrics",
    };

    // A vision model carries its projector as a second file; without it the
    // server answers every image request with an error even though the model
    // advertises vision (llamacpp, rocmfpx and gufo pass it the same way).
    if (!mmproj_path.empty()) {
        argv.insert(argv.end(), {"--mmproj", mmproj_path});
    }

    // A separate MTP draft checkpoint (Gemma-4's `mtp-*.gguf`): the mtp label
    // already adds --spec-type draft-mtp; without this flag llama-server asks
    // the target GGUF for MTP layers and fails `failed to create MTP context`.
    // Only the MTP label forwards a separate draft: a shipped proven row such as
    // Muse-Glimmer-30B-GGUF (label `dflash`, draft `dflash-kquant.gguf`) was
    // proven without drafting, and passing its draft would enable speculative
    // decoding there for the first time without a row.
    if (!draft_path.empty() && mtp) {
        argv.insert(argv.end(), {"--model-draft", draft_path});
    }

    if (embeddings) {
        argv.push_back("--embeddings");
    }

    // A reranker answers /v1/rerank only when started with --reranking (llamacpp
    // passes the same flag); the user cannot add or drop it through hrx_args.
    if (reranking) {
        argv.push_back("--reranking");
    }

    // An encoder decision model reads its whole input in one physical batch;
    // the plan leaves out a flag the user set in hrx_args.
    if (single_batch) {
        if (single_batch->add_batch_size) {
            argv.insert(argv.end(), {"-b", std::to_string(single_batch->batch_size)});
        }
        if (single_batch->add_ubatch_size) {
            argv.insert(argv.end(), {"-ub", std::to_string(single_batch->batch_size)});
        }
    }

    if (!hrx_args.empty()) {
        const std::string validation_error =
            utils::validate_custom_args(hrx_args, reserved_custom_arg_flags());
        if (!validation_error.empty()) {
            throw std::invalid_argument(
                "Invalid custom HRX llama-server arguments:\n" +
                validation_error);
        }
    }

    // An auto slot count enables the unified KV buffer, which advertises the
    // full ctx_size to every slot instead of dividing it. Pinning the count
    // keeps ctx_size the context a request actually gets (llamacpp pins the
    // same default in resolve_llamacpp_runtime_args).
    const std::string resolved_args = utils::append_runtime_arg_defaults(
        hrx_args, {{"--parallel 1", "--parallel", {"-np"}}});

    const std::vector<std::string> custom_args =
        utils::parse_custom_args(resolved_args);
    argv.insert(argv.end(), custom_args.begin(), custom_args.end());
    return argv;
}

std::vector<std::pair<std::string, std::string>> build_server_environment() {
    return {{"GGML_DISABLE_VULKAN", "1"}};
}

}  // namespace hrx

InstallParams HrxServer::get_install_params(const std::string& backend,
                                            const std::string& version) {
    if (backend != "hrx") {
        throw std::invalid_argument(
            "Unsupported HRX backend '" + backend + "'; expected 'hrx'");
    }

    validate_supported_build_host();

    InstallParams params;
    // Own the slot: the llamacpp-hrx artifact is our build, released from our
    // llama.cpp fork at the engine pin (version 1bit-hrx-<pin>). AMD's
    // ROCm/ggml-staging-automation hrx-b129 is no longer the slot's source.
    params.repo = "1bit-MONSTER/llama.cpp";
    params.filename =
        "llama-" + version + "-bin-manylinux-hrx-x64.tar.gz";
    return params;
}

void HrxServer::load(const std::string& model_name,
                     const ModelInfo& model_info,
                     const RecipeOptions& options,
                     bool do_not_upgrade) {
    chat_context_capacity_ = 0;
    (void)do_not_upgrade;
    validate_supported_build_host();

    LOG(INFO, "HRX") << "Loading model: " << model_name << std::endl;
    LOG(DEBUG, "HRX") << "Per-model settings: "
                       << options.to_log_string() << std::endl;

    backend_manager_->install_backend(hrx::spec()->recipe, "hrx");

    const std::string gguf_path = model_info.resolved_path();
    if (gguf_path.empty()) {
        throw std::runtime_error(
            "GGUF file not found for checkpoint: " + model_info.checkpoint());
    }
    const std::string mmproj_path = model_info.resolved_path("mmproj");
    const std::string draft_path = model_info.resolved_path("draft");
    const bool uses_mtp =
        std::find(model_info.labels.begin(), model_info.labels.end(), "mtp") != model_info.labels.end();

    const bool embeddings = model_info.type == ModelType::EMBEDDING;
    const bool reranking = model_info.type == ModelType::RERANKING;
    int ctx_size = options.get_option("ctx_size");
    // Each string of an embeddings batch must fit the context on its own;
    // llamacpp raises its floor the same way.
    if (embeddings && ctx_size < EMBEDDING_CTX_SIZE) {
        ctx_size = static_cast<int>(EMBEDDING_CTX_SIZE);
    }
    const std::string hrx_args = options.get_option("hrx_args");

    // A SystemOne decision model answers /v1/systemone and /v1/classify; an
    // encoder one is sized as llamacpp sizes it (trained context, one batch).
    std::optional<llamacpp::SingleBatchPlan> single_batch;
    if (is_encoder_decision_model(model_info)) {
        ctx_size = llamacpp::encoder_decision_ctx_size(ctx_size, model_info.max_context_window);
        single_batch = llamacpp::plan_single_batch(ctx_size, utils::parse_custom_args(hrx_args));
    }
    set_decision_model_state(model_info, single_batch ? single_batch->max_input_tokens : 0);

    const int backend_port = choose_port();
    const std::string executable =
        BackendUtils::get_backend_binary_path(*hrx::spec(), "hrx");
    const std::vector<std::string> argv = hrx::build_server_argv(
        gguf_path, mmproj_path, draft_path, ctx_size, backend_port, hrx_args, embeddings,
        single_batch, reranking, uses_mtp);
    const std::vector<std::pair<std::string, std::string>> environment =
        hrx::build_server_environment();

    ServerCommand command;
    command.program = executable;
    command.args = argv;
    command.env = environment;
    command.port = backend_port;

    const bool info_logging_enabled = log_level_ == "info";
    const bool inherit_output = info_logging_enabled || is_debug();
    start_server(std::make_unique<NativeProcess>(ProcessOutput{inherit_output, true}), command);
    chat_context_capacity_ = chat_context::llama_capacity(read_context_metadata("/props"));
}

}  // namespace backends
}  // namespace lemon

namespace lemon {
namespace backends {

namespace {

class HrxOps : public BackendOps {
public:
    void resolve_runtime_options(const ModelInfo& info, RecipeOptions& options) const override {
        const json merge_args_value = options.get_option("merge_args");
        const bool merge_args =
            merge_args_value.is_boolean() ? merge_args_value.get<bool>() : true;
        if (!merge_args) return;

        const bool uses_mtp =
            std::find(info.labels.begin(), info.labels.end(), "mtp") != info.labels.end();
        if (!uses_mtp) return;

        const json custom_args_value = options.get_option("hrx_args");
        const std::string custom_args =
            custom_args_value.is_string() ? custom_args_value.get<std::string>() : "";
        options.set_option("hrx_args", utils::append_runtime_arg_defaults(
            custom_args, {{"--spec-type draft-mtp", "--spec-type"}}));
    }

    void populate_metadata(ModelInfo& info,
                           const BackendOpsContext& ctx) const override {
        llamacpp::ops()->populate_metadata(info, ctx);
    }

    std::string resolve_checkpoint_path(
        const ModelInfo& info,
        const CheckpointResolveContext& ctx) const override {
        return llamacpp::ops()->resolve_checkpoint_path(info, ctx);
    }

    std::string find_imported_checkpoint(
        const std::string& import_dir) const override {
        return llamacpp::ops()->find_imported_checkpoint(import_dir);
    }

    std::string validate_registration_checkpoint(
        const std::string& checkpoint) const override {
        return llamacpp::ops()->validate_registration_checkpoint(checkpoint);
    }

    std::string validate_checkpoint_file(
        const std::string& resolved_path) const override {
        return llamacpp::ops()->validate_checkpoint_file(resolved_path);
    }

    std::string validate_load(const ModelInfo& info) const override {
        // lemond applies a prompt router's rule head only on the llamacpp recipe.
        if (is_rule_head_router_model(info)) {
            return "model '" + info.model_name + "' has a 'rulehead' checkpoint, which the "
                   "llamacpp-hrx recipe does not apply; use the llamacpp recipe";
        }
        return llamacpp::ops()->validate_load(info);
    }
};

}  // namespace

namespace hrx {

std::unique_ptr<WrappedServer> create(const BackendContext& ctx) {
    return make_server<HrxServer>(ctx);
}

const BackendSpec* spec() {
    return make_spec<HrxServer>(descriptor);
}

const BackendOps* ops() {
    return single_ops<HrxOps>();
}

}  // namespace hrx
}  // namespace backends
}  // namespace lemon
