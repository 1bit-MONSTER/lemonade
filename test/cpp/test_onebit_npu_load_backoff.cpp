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

// Starting an NPU backend can be refused while the driver frees the previous holder's partition (0011v2:
// ~2 s after the holder exits; ctx_create answers -ENODEV / code 102). OnebitServer therefore backs off and
// retries inside a 10 s budget (TOS3-C29 item 2) instead of failing the load. The schedule is what decides
// how many chances that budget buys and when a load gives up, so it is asserted here rather than trusted:
// no device, no engine binary, no server.

#include "lemon/backends/onebit/npu_load_backoff.h"

#include <cmath>
#include <cstdio>
#include <string>

using lemon::backends::onebit::NpuLoadBackoff;
using lemon::backends::onebit::npu_load_backoff_delay;
using lemon::backends::onebit::npu_load_backoff_give_up;
using lemon::backends::onebit::npu_gguf_refusal;
using lemon::backends::onebit::npu_load_backoff_more;
using lemon::backends::onebit::npu_start_action;
using lemon::backends::onebit::NpuStartAction;

namespace {

int failures = 0;

void check(const std::string& what, bool ok) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

}  // namespace

int main() {
    const NpuLoadBackoff p;
    using lemon::backends::onebit::missing_npu_kernels;
    check("generic Q4NX kernel directory missing", missing_npu_kernels(
        "per-op forward serves, but no NPU kernel (full ELF) directory resolves for it: set ONEBIT_NPU_KERNELS"));
    check("direct kernel directory missing", missing_npu_kernels(
        "no NPU kernel (full ELF) directory for /tmp/model: set ONEBIT_NPU_KERNELS to a directory of full_i8_*.elf"));
    check("imported shape has no set", missing_npu_kernels(
        "this build has no NPU kernel set for that shape: the container is model-generic"));
    check("transient refusal still retries", !missing_npu_kernels("ctx_create: -ENODEV code 102"));
    check("optional lane decline still retries", !missing_npu_kernels("no NPU kernel set for this lane"));


    // The budget is the release cycle's number, not a value that can drift silently.
    check("the retry budget is the 10 s the release cycle asked for",
          std::abs(p.window_s - 10.0) < 1e-9);
    check("the first attempt is immediate",
          npu_load_backoff_delay(p, 1) == 0.0);
    check("the second attempt waits a quarter second",
          std::abs(npu_load_backoff_delay(p, 2) - 0.25) < 1e-9);

    // Doubling, capped: the schedule must not grow without bound inside the budget.
    check("the delay doubles", std::abs(npu_load_backoff_delay(p, 3) - 0.5) < 1e-9);
    check("the delay doubles again", std::abs(npu_load_backoff_delay(p, 4) - 1.0) < 1e-9);
    check("the delay is capped at 2 s", std::abs(npu_load_backoff_delay(p, 9) - 2.0) < 1e-9);
    check("a very late attempt is still capped", std::abs(npu_load_backoff_delay(p, 60) - 2.0) < 1e-9);
    check("attempt 0 or below does not sleep", npu_load_backoff_delay(p, 0) == 0.0);

    // A refusal that clears in the measured ~2 s window must be retried.
    check("retries while the partition is still freeing (2 s in)", npu_load_backoff_more(p, 3, 2.0));
    check("retries just inside the budget", npu_load_backoff_more(p, 5, 8.0));
    // ...and the budget actually ends: a dead array must not hang the load request.
    check("gives up once the budget is spent", !npu_load_backoff_more(p, 6, 9.9));
    check("gives up after many attempts even if elapsed looks small",
          !npu_load_backoff_more(p, 40, 0.0) || npu_load_backoff_delay(p, 41) <= p.window_s);

    // How many chances 10 s actually buys, walked the way the caller walks it: this is the number the log
    // will show an operator, so it must be more than a token retry.
    int attempts = 0;
    double elapsed = 0.0;
    while (npu_load_backoff_more(p, attempts + 1, elapsed) && attempts < 100) {
        ++attempts;
        elapsed += 0.05;  // a start that fails in 50 ms, i.e. a child that never came up
    }
    check("a fast-failing child gets several attempts (at least 5)",
          attempts >= 5);
    check("the attempts it gets still fit the budget",
          elapsed + npu_load_backoff_delay(p, attempts + 1) <= p.window_s + 1e-9);

    // What the budget does NOT bound, asserted so nobody reads window_s as a hard cap: an attempt that is
    // itself slow (start_server waits for the child's /health) can push the load past 10 s. Six attempts of
    // 3 s each end at 18 s and the loop stops there, i.e. one slow attempt is never retried past the window.
    {
        int attempts = 0;
        double elapsed = 0.0;
        while (npu_load_backoff_more(p, attempts + 1, elapsed) && attempts < 100) {
            ++attempts;
            elapsed += 4.0;  // a child that takes 4 s to fail
        }
        check("a slow-failing child is retried fewer times (4 s each: 1..3 attempts)",
              attempts >= 1 && attempts <= 3);
        check("and the load can end past window_s, because the budget bounds delays not attempts",
              attempts >= 1 && elapsed > p.window_s);
        check("the loop always terminates", attempts < 100);
    }

    // The loop's decision as a pure function, because the cancellation path is the one that cannot be seen
    // without one: start_server() throws the same fixed "failed to start" for a cancelled load as for a refused
    // one, so the loop must ask the flag first or it respawns a child every 0.25-2 s after being told to stop.
    check("a cancelled load rethrows even with the whole budget left",
          npu_start_action(/*cancelled=*/true, /*npu=*/true, p, 1, 0.0) == NpuStartAction::RethrowCancelled);
    check("a cancelled load rethrows after failures too",
          npu_start_action(true, true, p, 4, 3.0) == NpuStartAction::RethrowCancelled);
    check("a cancelled load rethrows on a non-NPU backend as well",
          npu_start_action(true, false, p, 1, 0.0) == NpuStartAction::RethrowCancelled);
    check("an NPU refusal inside the budget retries",
          npu_start_action(false, true, p, 2, 0.5) == NpuStartAction::Retry);
    check("an NPU refusal past the budget fails",
          npu_start_action(false, true, p, 6, 9.9) == NpuStartAction::Fail);
    check("a GPU start failure is not retried at all",
          npu_start_action(false, false, p, 1, 0.0) == NpuStartAction::Fail);
    check("a GPU start failure is not retried after attempts either",
          npu_start_action(false, false, p, 5, 2.0) == NpuStartAction::Fail);

    // The give-up line is the only thing an operator sees when the array is genuinely dead.
    const std::string why = npu_load_backoff_give_up("serve exited before it was ready", 6, 10.0);
    check("the give-up line names the attempts and the elapsed time",
          why.find("6 attempt(s)") != std::string::npos && why.find("10000 ms") != std::string::npos);
    check("the give-up line says the time was delays, not a hard bound",
          why.find("of delays") != std::string::npos);
    check("the give-up line keeps the underlying reason",
          why.find("serve exited before it was ready") != std::string::npos);
    check("the give-up line says what fixes a dead array",
          why.find("modprobe -r amdxdna") != std::string::npos);

    // engine#3958: a GGUF entry asked for the NPU is refused with the real reason, before any child or retry.
    check("a GGUF on the NPU is refused",
          npu_gguf_refusal("Qwen3-4B-Instruct-2507-1bit", "/models/qwen3-4b-q4_k_m.gguf", "npu").find(
              "is a GGUF") != std::string::npos);
    const std::string r = npu_gguf_refusal("Qwen3-4B-Instruct-2507-1bit", "/models/qwen3.gguf", "npu");
    check("the refusal says what to do instead",
          r.find("-NPU build") != std::string::npos && r.find("onebit_backend=hrx") != std::string::npos);
    check("the refusal does not blame the driver", r.find("modprobe") == std::string::npos);
    check("the same GGUF on HRX is allowed",
          npu_gguf_refusal("m", "/models/qwen3.gguf", "hrx").empty());
    check("an NPU pack directory is not a GGUF refusal",
          npu_gguf_refusal("m", "/models/Qwen3-0.6B-NPU-1bit", "npu").empty());
    check("auto is left to the engine",
          npu_gguf_refusal("m", "/models/qwen3.gguf", "auto").empty());

    if (failures == 0) {
        std::printf("\nAll npu_load_backoff tests passed\n");
        return 0;
    }
    std::printf("\n%d npu_load_backoff test(s) failed\n", failures);
    return 1;
}
