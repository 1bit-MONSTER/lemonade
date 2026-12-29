// onebit_server.cpp: the 1bit engine (`1bit serve`) as a Lemonade backend.
#include "lemon/backends/onebit/onebit_server.h"
#include "lemon/backends/onebit/onebit_vision.h"
#include "lemon/backends/onebit/onebit_env.h"

#include "lemon/backends/backend_ops.h"
#include "lemon/backends/backend_utils.h"
#include "lemon/backends/onebit/onebit.h"
#include "lemon/backends/onebit/onebit_slot_policy.h"
#include "lemon/backends/onebit/npu_load_backoff.h"
#include "lemon/utils/http_client.h"
#include "lemon/error_types.h"
#include "lemon/server_process.h"
#include "lemon/utils/process_manager.h"
#include "lemon/utils/path_utils.h"
#include "lemon/system_info.h"
#include <set>

#include <lemon/utils/aixlog.hpp>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>
#include <string>
#include <vector>

namespace lemon {
namespace backends {

namespace {

// An NPU model directory: the engine's NPU route runs Q4NX weights (model.q4nx, config.json,
// tokenizer.json) with its own kernels, as the whole checkpoint repo, not one file. Published through
// onebit::is_npu_model_path() so the router can answer it before a server exists.
bool is_npu_model_dir(const std::string& path) { return onebit::is_npu_model_path(path); }

// GGUF checkpoints are llamacpp's to manage (variant resolution, GGUF metadata, cache
// validation); only the runtime differs. A checkpoint that names no file and holds
// model.q4nx is an NPU model directory, handed to `1bit serve` as the directory.
class OnebitOps : public BackendOps {
public:
    // A host that can serve a CPU GGUF cannot necessarily load an NPU pack.
    // Keep catalogue discovery consistent with the checkpoint restrictions in load().
    std::optional<std::vector<std::string>> model_backends(const ModelInfo& info) const override {
        const bool pack = is_npu_model_dir(info.resolved_path());
        const auto& options = info.recipe_options;
        const std::string selected = options.has_option("onebit_backend")
            ? options.get_option("onebit_backend").get<std::string>() : "";
        if (!pack && (selected.empty() || selected == "auto")) return std::nullopt;
        const std::string required = pack ? "npu" : selected;
        for (const auto& backend : SystemInfo::get_supported_backends("onebit").backends) {
            if (backend == required) return std::vector<std::string>{required};
        }
        return std::vector<std::string>{};
    }
    void populate_metadata(ModelInfo& info, const BackendOpsContext& ctx) const override {
        if (is_npu_model_dir(info.resolved_path())) return;  // no GGUF to read
        llamacpp::ops()->populate_metadata(info, ctx);
    }
    std::string resolve_checkpoint_path(const ModelInfo& info,
                                        const CheckpointResolveContext& ctx) const override {
        if (ctx.type == "main" && ctx.variant.empty()) {
            const std::string dir = BackendOps::resolve_checkpoint_path(info, ctx);
            if (is_npu_model_dir(dir)) return dir;
        }
        return llamacpp::ops()->resolve_checkpoint_path(info, ctx);
    }
    std::string find_imported_checkpoint(const std::string& import_dir) const override {
        return llamacpp::ops()->find_imported_checkpoint(import_dir);
    }
    std::string validate_registration_checkpoint(const std::string& checkpoint) const override {
        return llamacpp::ops()->validate_registration_checkpoint(checkpoint);
    }
    std::string validate_checkpoint_file(const std::string& resolved_path) const override {
        if (is_npu_model_dir(resolved_path)) return "";
        return llamacpp::ops()->validate_checkpoint_file(resolved_path);
    }
    // `1bit version` prints "1bit <version>". Run directly, not through a shell.
    std::string resolve_version(const std::string&, const std::string& file_version) const override {
        if (!file_version.empty() && file_version != "unknown") return file_version;
        const std::string bin = onebit::resolve_binary();
        std::string out;
        try {
            utils::ProcessManager::run_process_with_output(
                bin, {"version"}, [&out](const std::string& line) { out += line; return true; }, "", 10, false);
        } catch (const std::exception&) {
            return "unknown";
        }
        const auto sp = out.find(' ');
        std::string v = sp == std::string::npos ? "" : out.substr(sp + 1);
        while (!v.empty() && (v.back() == '\n' || v.back() == '\r')) v.pop_back();
        return v.empty() ? "unknown" : v;
    }
    InstallCheck check_install(const std::string&, bool) const override {
        const std::string bin = onebit::resolve_binary();
        bool found = false;
        if (std::filesystem::path(bin).has_parent_path()) {
            std::error_code ec;
            found = std::filesystem::is_regular_file(bin, ec);
#ifndef _WIN32
            found = found && ::access(bin.c_str(), X_OK) == 0;
#endif
        } else {
            found = !utils::find_executable_in_path(bin).empty();
        }
        return {found, found ? "" : "the 1bit binary was not found (github.com/1bit-MONSTER/engine)"};
    }
};

// A BOOL recipe option as written in a catalog entry (true), a user registration or the CLI
// ("true", "1", "yes", "on").
bool option_true(const nlohmann::json& v) {
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_number()) return v.get<double>() != 0;
    if (v.is_string()) {
        const std::string s = v.get<std::string>();
        return s == "true" || s == "1" || s == "yes" || s == "on";
    }
    return false;
}

std::vector<std::string> split_args(const std::string& s) {
    std::vector<std::string> out;
    std::istringstream in(s);
    for (std::string a; in >> a;) out.push_back(a);
    return out;
}

// One hop (engine docs/serve.md, "One hop from Lemonade"): for a GGUF, `1bit serve ... --print-backend`
// makes every check serve makes before a load (architecture, memory, recipes) and prints the
// llama-server it would start, on the port Lemonade chose. Lemonade starts that server itself and
// forwards to it directly, as for llamacpp: one HTTP hop and two processes instead of two and three.
// Only an explicit $LEMONADE_ONEBIT_ONE_HOP=1 allows direct launch.
struct BackendPlan {
    enum class Kind { Direct, ServeOnly, Refused } kind = Kind::ServeOnly;
    bool cpu = false;
    std::string executable;
    std::vector<std::string> args;
    std::vector<std::pair<std::string, std::string>> env;
    // [{path, body}]: the requests `1bit serve` sends a backend once it is ready, in order, so the first
    // client request does not pay HRX's one-time costs (engine #492: per-shape programs; the second
    // request builds the small-batch weight layout a short chat prompt needs). The plan's "warmups",
    // or its single "warmup" from an older engine; none off HRX and with ONEBIT_NO_WARMUP=1 in this
    // process's environment, which --print-backend inherits
    std::vector<nlohmann::json> warmups;
    int exit_code = 0;
};

bool one_hop_enabled() {
    const char* v = std::getenv("LEMONADE_ONEBIT_ONE_HOP");
    return v && std::string(v) == "1";
}

BackendPlan plan_backend(const std::string& bin, std::vector<std::string> serve_argv, bool allow_direct) {
    BackendPlan plan;
    serve_argv.push_back("--print-backend");
    std::string json_line;
    int rc = -1;
    try {
        // stdout only: serve's notes (memory, recipes) go to its stderr, which is lemond's log
        rc = utils::ProcessManager::run_process_with_output(
            bin, serve_argv,
            [&json_line](const std::string& line) {
                if (!line.empty() && line[0] == '{') json_line = line;
                return true;
            },
            "", 60, false);
    } catch (const std::exception& e) {
        LOG(WARNING, "1bit") << "one hop: " << bin << " --print-backend did not run (" << e.what()
                             << "); serving through 1bit serve" << std::endl;
        return plan;
    }
    plan.exit_code = rc;
    if (rc == 3) {  // does not fit: serve would refuse the same load with the same line
        plan.kind = BackendPlan::Kind::Refused;
        return plan;
    }
    if (rc != 0) {  // 5: the route needs serve (NPU, --pm, ...); anything else: an engine without one hop
        if (rc != 5) {
            LOG(INFO, "1bit") << "one hop: --print-backend exited " << rc << "; serving through 1bit serve" << std::endl;
        }
        return plan;
    }
    try {
        const auto j = nlohmann::json::parse(json_line);
        const auto argv = j.at("argv").get<std::vector<std::string>>();
        if (argv.empty()) return plan;
        // CPU plans can name an external llama-server even with an embedded engine.
        // Keep the engine in charge of execution and its matching runtime libraries.
        // A Loom worker plan still needs the engine for alias translation,
        // card selection and recovery. Its argv is not a standalone llama-server.
        const auto device = j.value("device", "");
        if (!allow_direct || device == "cpu" || device == "loom") {
            plan.cpu = device == "cpu";
            return plan;
        }
        plan.executable = argv[0];
        plan.args.assign(argv.begin() + 1, argv.end());
        if (j.contains("env") && j["env"].is_object()) {
            for (const auto& [k, v] : j["env"].items()) plan.env.emplace_back(k, v.get<std::string>());
        }
        auto request = [](const nlohmann::json& w) {
            return w.is_object() && w.contains("path") && w["path"].is_string() && w.contains("body") &&
                   w["body"].is_object();
        };
        if (j.contains("warmups") && j["warmups"].is_array()) {
            for (const auto& w : j["warmups"]) {
                if (request(w)) plan.warmups.push_back(w);
            }
        } else if (j.contains("warmup") && request(j["warmup"])) {
            plan.warmups.push_back(j["warmup"]);
        }
        plan.kind = BackendPlan::Kind::Direct;
    } catch (const std::exception& e) {
        LOG(WARNING, "1bit") << "one hop: unreadable --print-backend output (" << e.what()
                             << "); serving through 1bit serve" << std::endl;
    }
    return plan;
}

// How long the one-hop warm-up may hold the load. The plan's warm-ups are what HRX builds its per-shape
// programs with, so they take hundreds of milliseconds when they work at all; 600 s was the HTTP client's
// generic bound and it does not belong on a request the load path waits behind. Measured cost of getting
// this wrong (c26 evidence, 2026-11-05 05:53): a 1.2B model auto-resolved to a 128k window on a shared
// GPU, the warm-up chat sat for the full ten minutes, and `POST /api/v1/load` returned before it while
// nothing else happened -- the operator sees a load that "succeeded" and a model that never answers.
constexpr long kOneHopWarmupTimeoutSeconds = 30;

// One hop: what `1bit serve` did between "backend ready" and its first client request. A failed
// warm-up only costs the first request its speed, so it is logged, not fatal (as in serve).
void send_warmup(int port, const nlohmann::json& warmup) {
    const std::string url = "http://127.0.0.1:" + std::to_string(port) + warmup["path"].get<std::string>();
    const auto t0 = std::chrono::steady_clock::now();
    try {
        const auto r = utils::HttpClient::post(url, warmup["body"].dump(), {{"Content-Type", "application/json"}},
                                               kOneHopWarmupTimeoutSeconds,
                                               utils::HttpSecurityPolicy::TrustedLoopback);
        const long ms = static_cast<long>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                              std::chrono::steady_clock::now() - t0).count());
        if (r.status_code == 200) {
            LOG(INFO, "1bit") << "one hop: warm-up request " << warmup["path"].get<std::string>() << " took " << ms
                              << " ms" << std::endl;
        } else {
            LOG(WARNING, "1bit") << "one hop: warm-up request " << warmup["path"].get<std::string>()
                                 << " failed (HTTP " << r.status_code << ")" << std::endl;
        }
    } catch (const std::exception& e) {
        const long ms = static_cast<long>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                              std::chrono::steady_clock::now() - t0).count());
        LOG(WARNING, "1bit") << "one hop: warm-up request " << warmup["path"].get<std::string>() << " failed after "
                             << ms << " ms (" << e.what() << ")"
                             << (ms >= kOneHopWarmupTimeoutSeconds * 1000
                                     ? "; the model is loaded, but its first request pays what the warm-up could not"
                                     : "")
                             << std::endl;
    }
}

}  // namespace

SlotPolicy OnebitServer::effective_slot_policy(const RecipeOptions& options) const {
    // `--onebit npu` owns the NPU: the array runs one hardware context at a time (issue 0011,
    // engine #1084/#1085), so the router must evict NPU peers before this load. HRX shares the GPU.
    const auto backend = options.get_option("onebit_backend");
    return onebit::slot_policy_for_backend_option(
        backend.is_string() ? backend.get<std::string>() : std::string());
}

void OnebitServer::load(const std::string& model_name,
                        const ModelInfo& model_info,
                        const RecipeOptions& options,
                        bool do_not_upgrade) {
    (void)do_not_upgrade;
    LOG(INFO, "1bit") << "Loading model: " << model_name << std::endl;

    const std::string model = model_info.resolved_path();
    if (model.empty()) {
        throw std::runtime_error("1bit model '" + model_name + "' has no resolved checkpoint");
    }
    const std::string bin = onebit::resolve_binary();
    // Only a device someone chose. get_option() fills an unset *_backend with the first supported
    // backend (hrx), which would bypass 1bit serve's own routing: an NPU model directory goes to
    // the NPU, and a build without HRX serves on the CPU.
    std::string device = options.has_option("onebit_backend") ? options.get_option("onebit_backend").get<std::string>() : "";
    if (device.empty()) device = "auto";
    // An NPU model directory runs on the NPU and nowhere else: `1bit serve` refuses the pairing in its own
    // words ("an NPU model directory runs on --device npu") and exits 1, which reached the caller as a 500
    // twice after the router's evict-and-retry (c28 take 19:48:50, three passes out of three). Which device a
    // checkpoint can run on is a property of the checkpoint, so a caller asking for another one is corrected
    // here, with the reason in the log, instead of being handed to the engine to refuse.
    const bool npu_pack = onebit::is_npu_model_path(model);
    // A GGUF on the NPU is refused before anything starts: the repack cannot work on a release, and the retry
    // loop would end in a driver hint that is not the problem (engine#3958).
    if (const std::string why = onebit::npu_gguf_refusal(model_name, model, device); !why.empty())
        throw std::runtime_error(why);
    if (npu_pack && device != "npu") {
        LOG(WARNING, "1bit") << "'" << model_name << "' is an NPU model directory; it cannot run on '" << device
                             << "', so this load uses npu" << std::endl;
        device = "npu";
    }
    // The engine runs on the device the option names, so that is the device this model is
    // reported on: health's `device` field and the router's NPU checks read get_device_type(),
    // which otherwise keeps the descriptor's default (hrx => gpu) for an NPU model.
    // Auto uses the default device until the engine returns a CPU plan.
    device_type_ = device == "npu" ? DEVICE_NPU : (device == "cpu" ? DEVICE_CPU : DEVICE_GPU);
    const int backend_port = choose_port();
    const int ctx_size = options.get_option("ctx_size");

    // --alias: replies carry Lemonade's model name, so requests and responses
    // pass through unchanged.
    std::vector<std::string> argv = {"serve", "-m", model, "--port", std::to_string(backend_port),
                                     "--device", device, "--alias", model_name};
    // A deployment may stage SHA-matched Loom cards ahead of the built-in route table.
    // Accept the operator's path only from the service environment, never from onebit_args.
    if (!npu_pack && (device == "auto" || device == "hrx")) {
        if (const char* routes = std::getenv("LEMONADE_ONEBIT_LOOM_ROUTES"); routes && *routes) {
            argv.insert(argv.end(), {"--loom-routes", routes});
        }
    }
    if (ctx_size > 0) {
        argv.push_back("--ctx-size");
        argv.push_back(std::to_string(ctx_size));
    }
    // A vision model's projector (engine#3549): without it llama-server answers image parts with a 500.
    std::vector<std::string> mmproj_argv;
    {
        const std::string mmproj = model_info.resolved_path("mmproj");
        std::error_code mec;
        const bool mmproj_on_disk = !mmproj.empty() && std::filesystem::is_regular_file(mmproj, mec);
        if (!mmproj.empty() && !mmproj_on_disk && !npu_pack) {
            LOG(WARNING, "1bit") << "'" << model_name << "' names a projector that is not on disk (" << mmproj
                                 << "); loading it without one, so it answers text only" << std::endl;
        }
        mmproj_argv = onebit::mmproj_args(mmproj, npu_pack, mmproj_on_disk);
        for (const auto& a : mmproj_argv) argv.push_back(a);
    }
    // Embedding and reranking models run in that role (llama-server --embedding / --reranking
    // on the device asked for); chat models need no flag.
    if (model_info.type == ModelType::EMBEDDING) argv.push_back("--embedding");
    if (model_info.type == ModelType::RERANKING) argv.push_back("--reranking");
    // onebit_pm (a built-in entry's recipe_options, or a user registration's): the model is the
    // engine's Project Manager, delegating to expert models it asks this Lemonade to run.
    if (option_true(options.get_option("onebit_pm"))) {
        argv.push_back("--pm");
        if (!lemonade_url_.empty()) {
            argv.push_back("--lemonade-url");
            argv.push_back(lemonade_url_);
        }
        const std::string experts = options.get_option("onebit_pm_experts");
        if (!experts.empty()) {
            argv.push_back("--pm-experts");
            argv.push_back(experts);
        }
    }
    const std::string extra_args = options.get_option("onebit_args");
    if (const std::string err = onebit::validate_args(extra_args); !err.empty()) {
        throw std::invalid_argument("Invalid onebit_args for '" + model_name + "': " + err);
    }
    for (auto& a : split_args(extra_args)) argv.push_back(std::move(a));

    const bool inherit_output = (log_level_ == "info") || is_debug();
    std::error_code ec;
    BackendPlan plan;
    // Auto still asks 1bit which device it selected, so CPU health stays accurate.
    // A successful plan alone never opts the operator into bypassing the engine.
    const bool allow_direct = one_hop_enabled();
    if ((device == "auto" || (device != "cpu" && allow_direct)) &&
        std::filesystem::is_regular_file(model, ec) && !option_true(options.get_option("onebit_pm"))) {
        plan = plan_backend(bin, argv, allow_direct);
        if (plan.cpu) device_type_ = DEVICE_CPU;
    }
    if (plan.kind == BackendPlan::Kind::Refused) {
        throw std::runtime_error("1bit serve refused '" + model_name + "' (exit " + std::to_string(plan.exit_code) +
                                 "; its reason is in the log above)");
    }
    // start_server() runs the process, waits for /health and starts the backend watchdog; it
    // throws with the process stopped when the server exits, the load is cancelled or 600 s pass.
    ServerCommand command;
    if (plan.kind == BackendPlan::Kind::Direct) {
        LOG(INFO, "1bit") << "one hop: " << plan.executable << " on port " << backend_port << std::endl;
        command.program = plan.executable;
        command.args = plan.args;
        command.env = plan.env;
    } else {
        command.program = bin;
        command.args = argv;
    }
    // ... and that projector runs on the CPU, on either path (onebit_vision.h: the HRX image path aborts, #3549)
    for (auto& kv : onebit::mmproj_env(mmproj_argv)) {
        LOG(INFO, "1bit") << "'" << model_name << "': projector on the CPU (" << kv.first << "=" << kv.second
                          << "; engine#3549)" << std::endl;
        command.env.push_back(std::move(kv));
    }
    command.port = backend_port;
    // NPU: the array refuses a new hardware context for ~2 s after the previous holder exits (0011v2 frees
    // the partition late; ctx_create answers -ENODEV, driver code 102). The router already waits for its NPU
    // holder to be evicted (slot_policy ExclusiveNpu), so what is left is the partition itself: back off and
    // retry inside a 10 s budget before failing the load (TOS3-C29 item 2). The port is kept across attempts:
    // start_server() stops the failed child before it throws, so the listener is already gone.
    //
    // Output readers run on detached threads. Keep one flag per load, shared across retries so a
    // delayed diagnostic survives a failed attempt. Never return arbitrary child output to clients.
    std::shared_ptr<std::atomic<bool>> missing_kernels;
    ProcessOutput output{inherit_output, true};
    if (device_type_ == DEVICE_NPU) {
        missing_kernels = std::make_shared<std::atomic<bool>>(false);
        output.inherit = true;  // The process manager needs pipes even at quiet log levels.
        output.classify_line = [missing_kernels, inherit_output](const std::string& line) {
            if (onebit::missing_npu_kernels(line)) missing_kernels->store(true);
            return inherit_output ? utils::classify_generic_line(line) : utils::ProcessLineLevel::Drop;
        };
    }
    const auto check_kernels = [&]() {
        if (missing_kernels && missing_kernels->load() && !load_cancelled()) {
            throw ConfigurationException(
                "Missing NPU kernels. Set ONEBIT_NPU_KERNELS to the matching full ELF directory.");
        }
    };
    onebit::NpuLoadBackoff npu_backoff;
    const auto load_t0 = std::chrono::steady_clock::now();
    for (int attempt = 1;; ++attempt) {
        check_kernels();
        try {
            auto process = std::make_unique<NativeProcess>(output);
            // Measured on HRX (this box): the child is reaped before the wait starts, exit-and-respawn costs
            // 0.115 s median / 0.197 s max, and 100 evict+load cycles at 0 and 250 ms were clean (no failed
            // load, no dead child, no router retry). 250 ms is ~2x that. The NPU keeps the platform default:
            // its 2 s is a third of an NPU switch and the driver's teardown is not measured, so nothing here
            // shortens a device whose risk is unknown.
            if (device_type_ == DEVICE_GPU) {
                process->set_cleanup_wait_ms(250);
            }
            start_server(std::move(process), command);
            break;
        } catch (const std::runtime_error& e) {
            const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count();
            // A cancelled load rethrows untouched (not an NPU refusal -- see NpuStartAction), everything else
            // either fails or waits out the partition as before.
            const auto action = onebit::npu_start_action(load_cancelled(), device_type_ == DEVICE_NPU, npu_backoff,
                                                         attempt, elapsed);
            if (action == onebit::NpuStartAction::RethrowCancelled) throw;
            check_kernels();
            if (action == onebit::NpuStartAction::Fail) {
                if (device_type_ == DEVICE_NPU) {
                    throw std::runtime_error("1bit serve failed to start for '" + model_name + "' (" +
                                             command.program + "): " +
                                             onebit::npu_load_backoff_give_up(e.what(), attempt, elapsed));
                }
                throw std::runtime_error("1bit serve failed to start for '" + model_name + "' (" +
                                         command.program + "): " + e.what());
            }
            const double delay = onebit::npu_load_backoff_delay(npu_backoff, attempt + 1);
            LOG(WARNING, "1bit") << "NPU start attempt " << attempt << " failed after " << int(elapsed * 1000)
                                  << " ms: " << e.what() << "; retrying in " << int(delay * 1000) << " ms" << std::endl;
            std::this_thread::sleep_for(std::chrono::milliseconds(int(delay * 1000)));
        }
    }
    // before load() returns, so Lemonade marks the model loaded only after it
    if (plan.kind == BackendPlan::Kind::Direct) {
        for (const auto& w : plan.warmups) send_warmup(backend_port, w);
    }
    LOG(DEBUG, "1bit") << "Model loaded on port " << get_backend_port() << " (" << device
                       << (plan.kind == BackendPlan::Kind::Direct ? ", one hop" : "") << ")" << std::endl;
}

namespace onebit {

bool is_npu_model_path(const std::string& path) {
    std::error_code ec;
    return !path.empty() && std::filesystem::is_directory(path, ec) &&
           std::filesystem::exists(std::filesystem::path(path) / "model.q4nx", ec);
}

std::string resolve_binary() {
#ifdef _WIN32
    // engine#3883 Windows step 2: an engine Lemonade installed (the llamacpp layout under the downloaded bin dir) wins
    // over PATH; $LEMONADE_ONEBIT_BIN wins over both. The path is UTF-8, the way ProcessManager takes it.
    const std::filesystem::path installed =
        utils::path_from_utf8(BackendUtils::get_install_directory("onebit", "")) / "1bit.exe";
    std::error_code ec;
    const bool there = std::filesystem::is_regular_file(installed, ec);
    return engine_binary_from(std::getenv("LEMONADE_ONEBIT_BIN"), there ? utils::path_to_utf8(installed) : "", there,
                              true);
#else
    return engine_binary();
#endif
}

const std::set<std::string>& allowed_arg_flags() {
    static const std::set<std::string> flags = {
        "-fa", "--flash-attn", "--parallel", "--mtp", "--mtp-max", "--mtp-p-min", "--spec-type",
        "--spec-draft-n-max", "--spec-draft-p-min", "--moe-prefetch", "--moe-subst", "--load-mode",
        "--no-repack", "--no-host", "--strict-device", "--placement-report", "--watchdog",
        "--watchdog-prompt-tps", "--no-mem-check", "--hrx-cwsr-placement", "--npu-opt", "--route-policy",
        "--laya", "--pm-router", "--no-recipes", "--ssd-streaming", "--jinja", "--metrics", "--family",
        "--no-mtp",
    };
    return flags;
}

std::string validate_args(const std::string& onebit_args) {
    bool after_flag = false;
    for (const auto& tok : split_args(onebit_args)) {
        if (!tok.empty() && tok[0] == '-') {
            const std::string flag = tok.substr(0, tok.find('='));
            if (!allowed_arg_flags().count(flag)) {
                return "'" + flag + "' is not an allowed 1bit serve tuning flag "
                       "(addresses, ports, URLs and binary or file paths are set by Lemonade)";
            }
            after_flag = tok.find('=') == std::string::npos;
        } else if (!after_flag) {
            return "'" + tok + "' does not follow a flag";
        } else {
            after_flag = false;
        }
    }
    return "";
}

std::unique_ptr<WrappedServer> create(const BackendContext& ctx) {
    auto server = std::make_unique<OnebitServer>(ctx.log_level, ctx.model_manager, ctx.backend_manager);
    server->set_lemonade_url(ctx.api_url);
    return server;
}

// Installed separately: nothing for Lemonade to download.
const BackendSpec* spec() { return nullptr; }

const BackendOps* ops() { return single_ops<OnebitOps>(); }

}  // namespace onebit

}  // namespace backends
}  // namespace lemon
