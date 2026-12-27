/*
 * Copyright 2026 bong-water-water-bong
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include <algorithm>
#include <chrono>
#include <string>

namespace lemon {
namespace backends {
namespace onebit {

// Starting an NPU backend is a request for the array, not a fork: the engine opens an AMDXDNA hardware
// context, and the driver refuses one for ~2 s after the previous holder exits (0011v2 frees the
// partition late; the refusal is `-ENODEV` / code 102 at ctx_create). Lemonade evicts the old NPU
// holder before it starts the new one, so on a model switch the replacement child lands exactly in
// that window and the load fails for a reason that is gone a moment later.
//
// The engine queues a refusal internally (`1bit serve --load-queue-ms`); this is the same patience held
// on the side that decides to start the child at all, so a payload whose engine predates that queue,
// or a refusal the engine reports instead of absorbing, still ends in a load instead of a 500.
//
// Match only explicit kernel provisioning errors from engine app/serve.cpp and app/oga_pack.cpp.
// A context refusal, an unknown failure or an optional fast lane declining still gets the normal budget.
inline bool missing_npu_kernels(const std::string& line) {
    return line.find("no NPU kernel (full ELF) directory resolves for it: set ONEBIT_NPU_KERNELS") != std::string::npos ||
           (line.find("no NPU kernel (full ELF) directory for ") != std::string::npos &&
            line.find(": set ONEBIT_NPU_KERNELS to a directory") != std::string::npos) ||
           line.find("this build has no NPU kernel set for that shape: the container is model-generic") != std::string::npos;
}

struct NpuLoadBackoff {
    // The c29 board evidence (TOS3-C29 item 2): the release check reads code 102 for ~2 s after the
    // holder exits. 10 s is the budget the release cycle asked for — long enough for the partition,
    // short enough that a genuinely dead array still answers the load request promptly.
    double window_s = 10.0;
    double first_delay_s = 0.25;
    double max_delay_s = 2.0;
};

// The delay before the next attempt. Attempt 1 is the immediate first try and never sleeps.
inline double npu_load_backoff_delay(const NpuLoadBackoff& p, int attempt) {
    if (attempt <= 1) return 0.0;
    double d = p.first_delay_s;
    for (int i = 2; i < attempt; ++i) d = std::min(d * 2.0, p.max_delay_s);
    return std::min(d, p.max_delay_s);
}

// Whether another attempt fits in the budget after `attempts` failures that took `elapsed_s` so far.
// It bounds the DELAYS: an attempt is itself bounded by start_server's own ready-wait (600 s), so a load
// whose child takes seconds to fail can run past this window. The give-up line says "of delays" for that
// reason, and a reader should not read `window_s` as a hard bound on the load.
inline bool npu_load_backoff_more(const NpuLoadBackoff& p, int attempts, double elapsed_s) {
    return elapsed_s + npu_load_backoff_delay(p, attempts + 1) <= p.window_s;
}

// What the loop does with one start failure. A cancelled load rethrows untouched: wait_for_ready() answers
// false on the cancel flag and start_server() throws its fixed "failed to start", so without this a cancel
// would be indistinguishable from an NPU refusal and would respawn a child every 0.25-2 s until the budget
// ran out. Named and pure so it can be asserted without a device (test_onebit_npu_load_backoff), and it is
// the same first check vllm/onnxruntime/fastflowlm make in their own catch blocks.
enum class NpuStartAction { RethrowCancelled, Fail, Retry };

inline NpuStartAction npu_start_action(bool cancelled, bool npu, const NpuLoadBackoff& p, int attempts,
                                       double elapsed_s) {
    if (cancelled) return NpuStartAction::RethrowCancelled;
    if (!npu) return NpuStartAction::Fail;
    return npu_load_backoff_more(p, attempts, elapsed_s) ? NpuStartAction::Retry : NpuStartAction::Fail;
}

// What the operator reads when the budget ran out: name the refusal, the wait, and what fixes it.
inline std::string npu_load_backoff_give_up(const std::string& detail, int attempts, double elapsed_s) {
    return "the NPU did not start the backend in " + std::to_string(attempts) + " attempt(s) over " +
           std::to_string(int(elapsed_s * 1000)) + " ms of delays (last: " + detail +
           "); another client may still be releasing the array, or the driver needs a reload "
           "(modprobe -r amdxdna && modprobe amdxdna)";
}

// A GGUF entry asked to run on the NPU. On a release the NPU serves Q4NX packs, so `1bit serve` would try a
// GGUF->Q4NX repack, find no converter (`GGUF repack failed (rc=1)`), and the load would retry seven times before
// handing the operator "the driver needs a reload" — which is not what is wrong (engine#3958). Refusing here, with
// the reason and the two ways out, costs no child process and no retry. Named and pure so it is asserted without a
// device; an NPU pack directory never ends in `.gguf`, so `is_npu_model_path()` checkpoints pass through.
inline std::string npu_gguf_refusal(const std::string& model_name, const std::string& model,
                                    const std::string& device) {
    if (device != "npu") return std::string();
    const std::string ext = ".gguf";
    if (model.size() < ext.size() || model.compare(model.size() - ext.size(), ext.size(), ext) != 0)
        return std::string();
    return "'" + model_name + "' is a GGUF; on a release the NPU serves Q4NX packs, and this model is not one: use the "
           "-NPU build of it, or onebit_backend=hrx for this one";
}

}  // namespace onebit
}  // namespace backends
}  // namespace lemon
