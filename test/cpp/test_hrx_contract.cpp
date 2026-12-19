// Proves HRX keeps its narrow install, custom-argument, and process-launch
// contract. These checks resolve runtime options and call the launch helpers without
// starting the backend or duplicating descriptor-derived data tables.

#include "lemon/backends/backend_descriptor_registry.h"
#include "lemon/backends/backend_ops.h"
#include "lemon/backends/hrx/hrx.h"
#include "lemon/backends/hrx/hrx_server.h"
#include "lemon/model_manager.h"
#include "lemon/models/json_catalog.h"
#include "lemon/recipe_options.h"
#include "lemon/utils/custom_args.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <fstream>
#include <functional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace hrx = lemon::backends::hrx;
using lemon::backends::HrxServer;

constexpr const char* kReleaseVersion = "1bit-hrx-f8c98e95";

int failures = 0;

void check(const std::string& what, bool ok) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) {
        ++failures;
    }
}

bool throws_exception(const std::function<void()>& operation) {
    try {
        operation();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

void check_launch_contract() {
    const std::vector<std::string> expected_argv = {
        "-m", "/models/qualified.gguf",
        "--ctx-size", "32768",
        "--device", "HRX0",
        "--port", "14123",
        "--jinja",
        "--metrics",
        "--threads", "7",
        "--load-mode", "none",
        "--parallel", "1",
    };
    const auto argv = hrx::build_server_argv(
        "/models/qualified.gguf", "", "", 32768, 14123,
        "--threads 7 --load-mode none");
    check("HRX builds the complete managed argv with a benign custom tail",
          argv == expected_argv);

    const std::vector<std::string> expected_default_argv = {
        "-m", "/models/qualified.gguf",
        "--ctx-size", "32768",
        "--device", "HRX0",
        "--port", "14123",
        "--jinja",
        "--metrics",
        "--parallel", "1",
    };
    check("HRX pins --parallel 1 when no custom args are given",
          hrx::build_server_argv("/models/qualified.gguf", "", "", 32768, 14123, "") ==
              expected_default_argv);

    const std::vector<std::string> expected_override_argv = {
        "-m", "/models/qualified.gguf",
        "--ctx-size", "32768",
        "--device", "HRX0",
        "--port", "14123",
        "--jinja",
        "--metrics",
        "-np", "2",
    };
    check("HRX lets a custom -np override the --parallel default",
          hrx::build_server_argv("/models/qualified.gguf", "", "", 32768, 14123,
                                 "-np 2") == expected_override_argv);

    const std::vector<std::string> expected_vision_argv = {
        "-m", "/models/qualified.gguf",
        "--ctx-size", "32768",
        "--device", "HRX0",
        "--port", "14123",
        "--jinja",
        "--metrics",
        "--mmproj", "/models/qualified-mmproj.gguf",
        "--parallel", "1",
    };
    check("HRX passes the model's mmproj so a vision model can serve images",
          hrx::build_server_argv("/models/qualified.gguf",
                                 "/models/qualified-mmproj.gguf", "", 32768, 14123,
                                 "") == expected_vision_argv);
    check("HRX omits --mmproj for a text-only model",
          lemon::utils::custom_args_has_flag(
              hrx::build_server_argv("/models/qualified.gguf", "", "", 32768, 14123,
                                     ""),
              "--mmproj") == false);

    const std::vector<std::string> expected_draft_argv = {
        "-m", "/models/qualified.gguf",
        "--ctx-size", "32768",
        "--device", "HRX0",
        "--port", "14123",
        "--jinja",
        "--metrics",
        "--mmproj", "/models/qualified-mmproj.gguf",
        "--model-draft", "/models/qualified-mtp.gguf",
        "--parallel", "1",
    };
    check("HRX passes a separate MTP draft checkpoint so Gemma-4 MTP rows can load",
          hrx::build_server_argv("/models/qualified.gguf",
                                 "/models/qualified-mmproj.gguf",
                                 "/models/qualified-mtp.gguf", 32768, 14123,
                                 "", false, std::nullopt, false, true) == expected_draft_argv);
    const auto dflash_draft_argv = hrx::build_server_argv(
        "/models/qualified.gguf", "", "/models/dflash-kquant.gguf", 32768, 14123, "");
    check("HRX leaves a non-MTP (dflash) draft checkpoint out of the launch",
          lemon::utils::custom_args_has_flag(dflash_draft_argv, "--model-draft") == false);

    const std::vector<std::string> expected_embeddings_argv = {
        "-m", "/models/embedder.gguf",
        "--ctx-size", "8192",
        "--device", "HRX0",
        "--port", "14123",
        "--jinja",
        "--metrics",
        "--embeddings",
        "--parallel", "1",
    };
    check("HRX starts an embedding model with --embeddings",
          hrx::build_server_argv("/models/embedder.gguf", "", "", 8192, 14123, "",
                                 true) == expected_embeddings_argv);
    check("HRX serves embeddings through its capability mask",
          (hrx::capabilities() & lemon::CAP_EMBEDDINGS) != 0);
    check("HRX serves reranking through its capability mask",
          (hrx::capabilities() & lemon::CAP_RERANKING) != 0);
    check("HRX descriptor lists the reranking mode",
          std::find(hrx::descriptor.supported_modes.begin(),
                    hrx::descriptor.supported_modes.end(),
                    "reranking") != hrx::descriptor.supported_modes.end());
    const std::vector<std::string> expected_reranking_argv = {
        "-m", "/models/reranker.gguf",
        "--ctx-size", "4096",
        "--device", "HRX0",
        "--port", "14123",
        "--jinja",
        "--metrics",
        "--reranking",
        "--parallel", "1",
    };
    check("HRX starts a reranker with --reranking",
          hrx::build_server_argv("/models/reranker.gguf", "", "", 4096, 14123, "", false,
                                 std::nullopt, true) == expected_reranking_argv);
    check("HRX omits --reranking for a chat model",
          lemon::utils::custom_args_has_flag(
              hrx::build_server_argv("/models/qualified.gguf", "", "", 4096, 14123, ""),
              "--reranking") == false);
    check("HRX descriptor lists the embeddings mode",
          std::find(hrx::descriptor.supported_modes.begin(),
                    hrx::descriptor.supported_modes.end(),
                    "embeddings") != hrx::descriptor.supported_modes.end());

    // An encoder decision model gets llamacpp's single physical batch.
    const std::vector<std::string> expected_encoder_argv = {
        "-m", "/models/decider.gguf",
        "--ctx-size", "4096",
        "--device", "HRX0",
        "--port", "14123",
        "--jinja",
        "--metrics",
        "-b", "4096",
        "-ub", "4096",
        "--parallel", "1",
    };
    check("HRX starts an encoder decision model in one physical batch",
          hrx::build_server_argv("/models/decider.gguf", "", "", 4096, 14123, "", false,
                                 lemon::backends::llamacpp::plan_single_batch(4096, {})) ==
              expected_encoder_argv);
    const std::vector<std::string> user_batch = {"-b", "2048"};
    const auto user_batch_argv = hrx::build_server_argv(
        "/models/decider.gguf", "", "", 4096, 14123, "-b 2048", false,
        lemon::backends::llamacpp::plan_single_batch(4096, user_batch));
    const auto ub = std::find(user_batch_argv.begin(), user_batch_argv.end(), "-ub");
    check("HRX keeps a user -b and sizes -ub to it",
          std::count(user_batch_argv.begin(), user_batch_argv.end(), "-b") == 1 &&
              ub != user_batch_argv.end() && std::next(ub) != user_batch_argv.end() &&
              *std::next(ub) == "2048");
    check("HRX serves SystemOne classification through its capability mask",
          (hrx::capabilities() & lemon::CAP_CLASSIFICATION) != 0);
    check("HRX descriptor lists the classification mode",
          std::find(hrx::descriptor.supported_modes.begin(),
                    hrx::descriptor.supported_modes.end(),
                    "classification") != hrx::descriptor.supported_modes.end());
    check("HRX gates the classification mode on the systemone label",
          lemon::backends::recipe_gates_mode_on("llamacpp-hrx", "systemone") &&
              !lemon::backends::recipe_gates_mode_on("llamacpp-hrx", "zero-shot"));
    lemon::ModelInfo router;
    router.model_name = "router";
    router.recipe = "llamacpp-hrx";
    router.labels = {"classification", "zero-shot"};
    router.checkpoints["main"] = "org/router:router.gguf";
    router.checkpoints["rulehead"] = "org/router:rulehead.bin";
    check("HRX refuses a prompt router's rule head",
          hrx::ops()->validate_load(router).find("rulehead") != std::string::npos);

    const std::vector<std::pair<std::string, std::string>> expected_environment = {
        {"GGML_DISABLE_VULKAN", "1"},
    };
    check("HRX builds the exact process environment",
          hrx::build_server_environment() == expected_environment);
}

void check_admission_contract() {
    const std::set<std::string> expected_reserved_flags = {
        "-c", "-dev", "-dr", "-hf", "-hff", "-hfr", "-m", "-md", "-mm", "-mu",
        "--ctx-size", "--device", "--docker-repo", "--hf-file",
        "--hf-repo", "--jinja", "--metrics", "--mmproj", "--model",
        "--model-draft", "--model-url", "--no-jinja", "--port", "--rerank",
        "--reranking", "--spec-draft-model",
    };
    check("HRX reserves exactly its managed flags and aliases",
          hrx::reserved_custom_arg_flags() == expected_reserved_flags);

    const bool spaced_flag_rejected = throws_exception([] {
        (void)hrx::build_server_argv(
            "/models/qualified.gguf", "", "", 4096, 14123, "-m replacement.gguf");
    });
    check("HRX rejects a space-form managed argument", spaced_flag_rejected);
    const bool rerank_flag_rejected = throws_exception([] {
        (void)hrx::build_server_argv(
            "/models/qualified.gguf", "", "", 4096, 14123, "--reranking");
    });
    check("HRX rejects a user --reranking (the model's mode decides it)",
          rerank_flag_rejected);

    const bool equals_flag_rejected = throws_exception([] {
        (void)hrx::build_server_argv(
            "/models/qualified.gguf", "", "", 4096, 14123, "--port=1");
    });
    check("HRX rejects an equals-form managed argument", equals_flag_rejected);
}

void check_catalog_mtp_contract() {
    std::ifstream stream(HRX_TEST_CATALOG_PATH);
    const auto catalog = lemon::json::parse(stream);
    const std::string name = "Qwen3.5-35B-A3B-HRX";
    const auto info = lemon::models::parse_registry_row(
        name, catalog.at(name), lemon::models::RegistryRowRules{});
    check("HRX MTP catalog entry parses", info.has_value());
    if (!info) return;

    check("HRX MTP catalog entry selects the HRX recipe",
          info->recipe == "llamacpp-hrx");
    check("HRX MTP catalog entry uses the dedicated MTP checkpoint",
          info->checkpoint() ==
              "unsloth/Qwen3.5-35B-A3B-MTP-GGUF:Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf");
    lemon::RecipeOptions options(info->recipe, lemon::json::object());
    hrx::ops()->resolve_runtime_options(*info, options);
    check("Catalog MTP capability enables draft-mtp",
          options.get_option("hrx_args") == "--spec-type draft-mtp");
}

void check_mtp_contract() {
    lemon::ModelInfo info;
    info.labels = {"chat", "mtp"};
    lemon::RecipeOptions options("llamacpp-hrx", lemon::json::object());
    hrx::ops()->resolve_runtime_options(info, options);
    const auto args = hrx::build_server_argv(
        "/models/qualified.gguf", "", "", 4096, 14123,
        options.get_option("hrx_args"));
    check("MTP capability automatically reaches the HRX launch command",
          lemon::utils::custom_args_has_flag(args, "--spec-type"));
    check("MTP selects draft-mtp without overriding backend draft defaults",
          options.get_option("hrx_args") == "--spec-type draft-mtp");
    hrx::ops()->resolve_runtime_options(info, options);
    check("Repeated resolution does not duplicate MTP arguments",
          options.get_option("hrx_args") == "--spec-type draft-mtp");

    for (const std::string custom : {"--spec-type none", "--spec-type=none",
                                    "--spec-type draft-mtp --spec-draft-n-max 4"}) {
        lemon::RecipeOptions overridden("llamacpp-hrx", {{"hrx_args", custom}});
        hrx::ops()->resolve_runtime_options(info, overridden);
        check("Explicit speculative arguments win: " + custom,
              overridden.get_option("hrx_args") == custom);
    }

    lemon::RecipeOptions disabled("llamacpp-hrx", {{"merge_args", false},
                                                  {"hrx_args", "--threads 7"}});
    hrx::ops()->resolve_runtime_options(info, disabled);
    check("merge_args=false disables automatic MTP defaults",
          disabled.get_option("hrx_args") == "--threads 7");

    info.labels = {"chat"};
    lemon::RecipeOptions ordinary("llamacpp-hrx", {{"hrx_args", "--threads 7"}});
    hrx::ops()->resolve_runtime_options(info, ordinary);
    check("Non-MTP models retain their original arguments",
          ordinary.get_option("hrx_args") == "--threads 7");
}

void check_installer_contract() {
#if defined(__linux__) && (defined(__x86_64__) || defined(__amd64__))
    const auto params = HrxServer::get_install_params("hrx", kReleaseVersion);
    check("HRX installer selects our fork's release repository",
          params.repo == "1bit-MONSTER/llama.cpp");
    check("HRX installer maps the version to our fork's release asset",
          params.filename ==
              "llama-1bit-hrx-f8c98e95-bin-manylinux-hrx-x64.tar.gz");
#else
    const bool unsupported_host_rejected = throws_exception([] {
        (void)HrxServer::get_install_params("hrx", kReleaseVersion);
    });
    check("HRX installer rejects a non-Linux-x86-64 host",
          unsupported_host_rejected);
#endif

    const bool wrong_backend_rejected = throws_exception([] {
        (void)HrxServer::get_install_params("rocm", kReleaseVersion);
    });
    check("HRX installer rejects another backend", wrong_backend_rejected);
}

}  // namespace

int main() {
    try {
        check_launch_contract();
        check_admission_contract();
        check_catalog_mtp_contract();
        check_mtp_contract();
        check_installer_contract();
    } catch (const std::exception& error) {
        check(std::string("unexpected exception: ") + error.what(), false);
    }

    if (failures == 0) {
        std::printf("\nAll HRX contract checks passed.\n");
        return 0;
    }
    std::printf("\n%d HRX contract check(s) failed.\n", failures);
    return 1;
}
