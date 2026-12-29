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

// The onebit backend's slot policy is a property of the variant, not of the recipe: `--onebit npu`
// claims the whole NPU (the array runs one hardware context at a time, so a second NPU model must
// evict the first — issue 0011, engine #1084/#1085) while `--onebit hrx` shares the GPU. The
// router's NPU-exclusivity switch reads this, so getting it wrong either wedges the NPU or evicts
// models that were never in conflict. Contract test, no device and no server needed.

#include "lemon/backends/onebit/onebit.h"
#include "lemon/backends/onebit/onebit_slot_policy.h"
#include "lemon/backends/onebit/onebit_env.h"

#include <cstdio>
#include <string>

using lemon::SlotPolicy;
using lemon::backends::onebit::descriptor;
using lemon::backends::onebit::slot_policy_for_backend_option;
using lemon::backends::onebit::slot_policy_for_model;

namespace {

int failures = 0;

void check(const std::string& what, bool ok) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

}  // namespace

int main() {
    check("npu option is exclusive",
          slot_policy_for_backend_option("npu") == SlotPolicy::ExclusiveNpu);
    bool cpu_available = false;
    for (const auto& entry : descriptor.support) {
        if (entry.backend == "cpu" && entry.supported_os.count("linux")) cpu_available = true;
    }
    check("the onebit recipe exposes a Linux CPU route", cpu_available);
    // engine#3883 Windows step 2: onebit runs on Windows (cpu, and an explicit vulkan), and every supported backend
    // carries an `about` entry (upstream's test_backend_contracts requires one per `support` backend)
    bool win_cpu = false, win_vulkan = false, vulkan_off_linux = true, about_all = true;
    for (const auto& entry : descriptor.support) {
        if (entry.backend == "cpu" && entry.supported_os.count("windows")) win_cpu = true;
        if (entry.backend == "vulkan" && entry.supported_os.count("windows")) win_vulkan = true;
        if (entry.backend == "vulkan" && entry.supported_os.count("linux")) vulkan_off_linux = false;
        if (!descriptor.about.count(entry.backend)) about_all = false;
    }
    check("the onebit recipe exposes a Windows CPU route", win_cpu);
    check("the onebit recipe exposes an explicit Vulkan route on Windows only", win_vulkan && vulkan_off_linux);
    check("every supported onebit backend has an about entry", about_all);
    namespace ob = lemon::backends::onebit;
    check("binary: $LEMONADE_ONEBIT_BIN wins over an installed engine",
          ob::engine_binary_from("C:/x/1bit.exe", "C:/cache/onebit/1bit.exe", true, true) == "C:/x/1bit.exe");
    check("binary: an installed engine wins over PATH",
          ob::engine_binary_from(nullptr, "C:/cache/onebit/1bit.exe", true, true) == "C:/cache/onebit/1bit.exe");
    check("binary: an empty $LEMONADE_ONEBIT_BIN is unset",
          ob::engine_binary_from("", "C:/cache/onebit/1bit.exe", true, true) == "C:/cache/onebit/1bit.exe");
    check("binary: no install -> 1bit.exe on Windows PATH, 1bit elsewhere",
          ob::engine_binary_from(nullptr, "C:/cache/onebit/1bit.exe", false, true) == "1bit.exe" &&
          ob::engine_binary_from(nullptr, "", false, false) == "1bit");
    check("CPU GGUF loads do not claim the NPU",
          slot_policy_for_model("cpu", false) == SlotPolicy::Standard);
    check("an NPU pack still needs its exclusive slot when CPU was requested",
          slot_policy_for_model("cpu", true) == SlotPolicy::ExclusiveNpu);
    check("hrx option shares the GPU",
          slot_policy_for_backend_option("hrx") == SlotPolicy::Standard);
    check("auto option does not claim the NPU",
          slot_policy_for_backend_option("auto") == SlotPolicy::Standard);
    check("an unset option does not claim the NPU",
          slot_policy_for_backend_option("") == SlotPolicy::Standard);
    check("an unknown value does not claim the NPU",
          slot_policy_for_backend_option("cuda") == SlotPolicy::Standard);

    // A checkpoint decides what it can run on: an NPU model directory claims the NPU even when the caller
    // asked for the GPU variant, because `1bit serve` refuses the pairing (c28 take: `onebit_backend=hrx` on
    // an .q4nx pack -> 500, three passes out of three). Without this the router would also start a second
    // NPU context beside a resident one, which is the wedge issue 0011 is about.
    check("an NPU pack claims the NPU even when hrx was asked for",
          slot_policy_for_model("hrx", true) == SlotPolicy::ExclusiveNpu);
    check("an NPU pack claims the NPU when nothing was asked for",
          slot_policy_for_model("", true) == SlotPolicy::ExclusiveNpu);
    check("an NPU pack asked for as npu is unchanged",
          slot_policy_for_model("npu", true) == SlotPolicy::ExclusiveNpu);
    check("a GGUF checkpoint keeps sharing the GPU when hrx was asked for",
          slot_policy_for_model("hrx", false) == SlotPolicy::Standard);
    check("a GGUF checkpoint asked for as npu claims the NPU",
          slot_policy_for_model("npu", false) == SlotPolicy::ExclusiveNpu);

    // The recipe-level policy stays Standard on purpose: the descriptor is shared by all devices,
    // so claiming the NPU there would evict NPU models on every HRX load.
    check("the descriptor itself stays recipe-level",
          descriptor.slot_policy == SlotPolicy::Standard);
    check("the recipe is the one the router keys on",
          std::string(descriptor.recipe) == "onebit");

    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("ALL ONEBIT SLOT-POLICY TESTS PASSED\n");
    return 0;
}
