// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Where the onebit engine binary is. One rule, two callers: the backend's
// `resolve_binary()` and the Laya client, which runs `1bit route --serve` as a
// resident decision daemon. $LEMONADE_ONEBIT_BIN, else `1bit` from $PATH (`1bit.exe` on Windows); the backend's
// resolve_binary() also looks in Lemonade's own install directory first (engine_binary_from).
#pragma once

#include <cstdlib>
#include <string>

namespace lemon {
namespace backends {
namespace onebit {

// The lookup order, as a pure function so every platform's answer is testable on any host (engine#3883 Windows step 2):
// $LEMONADE_ONEBIT_BIN, then an engine Lemonade installed under its own backend directory
// (<downloaded bin dir>/onebit/1bit.exe on Windows, the llamacpp layout), then the bare name for a PATH lookup --
// `1bit.exe` on Windows, where the engine ships as 1bit.exe beside its ggml DLLs.
inline std::string engine_binary_from(const char* env, const std::string& installed, bool installed_exists,
                                      bool windows) {
    if (env && *env) return env;
    if (installed_exists && !installed.empty()) return installed;
    return windows ? "1bit.exe" : "1bit";
}

inline std::string engine_binary() {
#ifdef _WIN32
    constexpr bool kWindows = true;
#else
    constexpr bool kWindows = false;
#endif
    return engine_binary_from(std::getenv("LEMONADE_ONEBIT_BIN"), "", false, kWindows);
}

}  // namespace onebit
}  // namespace backends
}  // namespace lemon
