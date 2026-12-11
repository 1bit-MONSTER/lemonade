<!--
Copyright 2026 bong-water-water-bong
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->
# llamacpp-hrx catalogue rows added for engine#3741, entry by entry

engine#3741 asks that every model the catalogue lists runs on a route we own. This page records the
`llamacpp-hrx` rows added for models that, before them, were offered only on upstream `llamacpp`, and how
each was proven on Strix Halo (gfx1151). `test/test_hrx_catalogue_rows.py` checks that each row below is in
`src/cpp/resources/server_models.json` with the checkpoint, revision and sha256 named here.

## Quant rule

Q4_K_M from the model's official repo; unsloth's Q4_K_M where the official repo has none. The catalogue
checkpoint has no revision field, so the revision each file was proven at is pinned here, with its sha256
(equal to the Hugging Face LFS oid at that revision).

## What "proven" means here

The binary the recipe pins (`backend_versions.json` → `llamacpp-hrx: hrx-b129`), from
`ROCm/ggml-staging-automation` release `hrx-b129`, tarball sha256 `309e124c…b524058` (equal to the pin);
`llama-server --version` → `10237 (44ee5710d)`. The argv is the one `hrx_server.cpp` builds:

    llama-server -m <gguf> --ctx-size 4096 --device HRX0 --port <p> --jinja --metrics --parallel 1

One `box-hold gpu` ticket, per entry:

1. the server reaches `/health` = ok, and GPU memory (VRAM + GTT, `/sys/class/drm/card0/device`) grows by
   more than the GGUF's size between launch and ready (the weights are on the GPU);
2. one warm-up request, discarded;
3. two greedy requests (`temperature 0`, `top_k 1`, `enable_thinking: false`): "capital of France" must
   answer Paris; "17 * 23" must answer 391, **or** match the CPU reference byte for byte on the same file
   (MiniCPM-o-2.6: the model itself answers 401 on CPU, and HRX agrees);
4. three 128-token generations for decode speed;
5. no new `amdgpu` fault/timeout/reset line in `dmesg` during the entry.

## Entries and their proofs (2026-12-11, hrx-b129)

| row | file (repo@revision : file) | sha256 | ready | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) |
|---|---|---|---|---|---|---|
| Qwen3-8B-HRX | `Qwen/Qwen3-8B-GGUF@7c41481f57cb95916b40956ab2f0b139b296d974 : Qwen3-8B-Q4_K_M.gguf` | `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785` | 11.1 s | 584 → 10,459 (4,794) | Paris / 391 | 34.3, 34.5, 34.7 |
| Qwen3.5-4B-MTP-HRX | `unsloth/Qwen3.5-4B-MTP-GGUF@86835bf9949e4d14d6860f7910b1340ad4f271a9 : Qwen3.5-4B-Q4_K_M.gguf` | `3874209241c9a397e2f62cd3f70f80fd2dfbf0dfccb6838416bdb48a714e8630` | 8.1 s | 584 → 6,690 (2,703) | Paris / 391 | 47.3, 47.2, 48.3 |
| MiniCPM-o-4.5-HRX | `openbmb/MiniCPM-o-4_5-gguf@47eeee5b877167846601d816a192f9a2ee62fc25 : MiniCPM-o-4_5-Q4_K_M.gguf` | `1237a97ee081b8abebc47aa7dad565701e8f5f904cdc92f6723ac4281bbc0932` | 18.2 s | 584 → 10,136 (4,793) | Paris / 391 | 36.4, 36.3, 36.5 |
| MiniCPM-o-2.6-HRX | `openbmb/MiniCPM-o-2_6-gguf@4659f57732eddf7996cdafbd1a646c1db5ff1084 : Model-7.6B-Q4_K_M.gguf` | `4f635fc0c0bb88d50ccd9cf1f1e5892b5cb085ff88fe0d8e1148fd9a8a836bc2` | 16.4 s | 584 → 9,497 (4,464) | Paris. / 401 (= CPU) | 40.9, 41.3, 40.9 |

`dmesg` amdgpu fault/timeout/reset line count: unchanged across all four entries.

## What these rows do not claim

- **Text only.** The `llamacpp` siblings carry an `mmproj` (vision; Omni also audio). These rows carry none
  and no `vision` label, until the HRX route's projector path is proven.
- **No MTP.** `Qwen3.5-4B-MTP-HRX` serves the MTP repo's file without `--spec-type draft-mtp`: with it, the
  first draft decode on hrx-b129 faults the GPU (`HSA_STATUS_ERROR_MEMORY_FAULT`, compute queue reset), the
  same as on hrx-b99. The engine's own HRX `llama-server` (build 11210, `a6ff6c124`) serves the same file
  with draft-mtp (acceptance 64/177). So the row carries no `mtp` label, and the recipe does not add the flag.
- **`suggested: false`.** No row is advertised as a pick without a measured quality ladder.

## Checked and not added

| model | file | result on hrx-b129 |
|---|---|---|
| Qwen2.5-Omni-3B | `ggml-org/Qwen2.5-Omni-3B-GGUF@75f1b73b : Qwen2.5-Omni-3B-Q4_K_M.gguf` (`4b0bd358…`) | HTTP 500: `unsupported HRX node 1: RMS_NORM f32[2048,2]` on the first request |
| Qwen2.5-Omni-7B | `ggml-org/Qwen2.5-Omni-7B-GGUF@89b78543 : Qwen2.5-Omni-7B-Q4_K_M.gguf` (`09883dff…`) | HTTP 500: `unsupported HRX node 1: RMS_NORM f32[3584,2]` |
| Qwen3-30B-A3B | `Qwen/Qwen3-30B-A3B-GGUF@e4d4bafd : Qwen3-30B-A3B-Q4_K_M.gguf` (`0d003f66…`) | not run on b129 (disk floor). On hrx-b99 it loads and emits garbage ("The ocean, the, the……", 17*23 → 37); the engine's HRX `llama-server` answers correctly on the same file |
