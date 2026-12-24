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
# Ryzen AI LLM entries on the Linux appliance

`src/cpp/resources/server_models.json` carries 42 entries on the `ryzenai-llm` recipe, all AMD checkpoints
`amd/<model>_rai_1.9.0_npu`. That recipe runs AMD's Ryzen AI SW server (`lemonade-sdk/ryzenai-server`, pinned
in `src/cpp/resources/backend_versions.json`), and its backend descriptor declares Windows as its only operating
system (`src/cpp/include/lemon/backends/ryzenai/ryzenai.h`, `supported_os {"windows"}`; also
[Backends Reference](backends-reference.md)). So none of the 42 runs on the Linux appliance as written.

This page records, entry by entry, how each one is served there (engine#3741 item 3; the table and its review
are on that issue, comments 7970177336 and 7982105863). `test/test_ryzenai_llm_map.py` checks that every
`ryzenai-llm` entry in the catalogue appears here exactly once, and that each named route still exists.

## Summary

| status | entries | meaning |
|---|---|---|
| shipped | 2 | an NPU pack on our own route (`onebit` recipe, NPU device) |
| waived, GPU route | 15 | no NPU pack of ours; a GPU row on the appliance serves the same model |
| waived, no route | 25 | no NPU pack of ours and no GPU row for this model |

**Waiver.** `ryzenai-llm` is AMD's Windows-only Ryzen AI SW runtime. These entries are not served on the Linux
appliance. Where a GPU sibling row exists, that row serves the model. An NPU pack on our route needs its Q4NX
shape in the engine's `config/npu-release-sets.config` first.

## Entries

The last column names an official FastFlowLM NPU2 pack of the same model and size. It is the upgrade path, not
something this page owes. Each pack was matched by name and size, then checked against the `base_model` field its
model card declares, compared with the source model AMD's card names. That field settles one case: AMD's
`amd/Llama-3.1-8B_rai_1.9.0_npu` names base `meta-llama/Llama-3.1-8B`, while `FastFlowLM/Llama-3.1-8B-NPU2`
declares `meta-llama/Llama-3.1-8B-Instruct`, so that row says none. Elsewhere the field cannot prove identity, as
the next section shows.

| entry | AMD checkpoint | status | our route on the appliance | official FastFlowLM NPU2 pack, same variant |
|---|---|---|---|---|
| `Gemma-4-12B-it-NPU` | `amd/gemma-4-12B-it_rai_1.9.0_npu` | waived, GPU route | `Gemma-4-12B-it-GGUF` (llamacpp-hrx) | `FastFlowLM/Gemma4-12B-IT-NPU2` |
| `Gemma-4-E2B-it-NPU` | `amd/gemma-4-e2b-it-mobius-int4_rai_1.9.0_npu` | waived, GPU route | `Gemma-4-E2B-it-HRX` (llamacpp-hrx) | `FastFlowLM/Gemma4-E2B-IT-NPU2` |
| `Gemma-4-E4B-it-NPU` | `amd/gemma-4-e4b-it-mobius-int4_rai_1.9.0_npu` | waived, GPU route | `Gemma-4-E4B-it-HRX` (llamacpp-hrx) | `FastFlowLM/Gemma4-E4B-IT-NPU2` |
| `Granite-4.1-8B-NPU` | `amd/granite-4.1-8b_rai_1.9.0_npu` | waived, no route | none | none |
| `HY-MT1.5-1.8B-NPU` | `amd/HY-MT1.5-1.8B_rai_1.9.0_npu` | waived, no route | none | none |
| `HY-MT1.5-7B-NPU` | `amd/HY-MT1.5-7B_rai_1.9.0_npu` | waived, no route | none | none |
| `Hunyuan-0.5B-Instruct-NPU` | `amd/Hunyuan-0.5B-Instruct_rai_1.9.0_npu` | waived, no route | none | none |
| `Hunyuan-1.8B-Instruct-NPU` | `amd/Hunyuan-1.8B-Instruct_rai_1.9.0_npu` | waived, no route | none | none |
| `Hunyuan-4B-Instruct-NPU` | `amd/Hunyuan-4B-Instruct_rai_1.9.0_npu` | waived, no route | none | none |
| `Hunyuan-7B-Instruct-NPU` | `amd/Hunyuan-7B-Instruct_rai_1.9.0_npu` | waived, no route | none | none |
| `Hy-MT2-1.8B-NPU` | `amd/Hy-MT2-1.8B_rai_1.9.0_npu` | waived, no route | none | `FastFlowLM/Hy-MT2-1.8B-NPU2` |
| `Llama-3.1-8B-NPU` | `amd/Llama-3.1-8B_rai_1.9.0_npu` | waived, no route | none | none |
| `Llama-3.2-1B-Instruct-NPU` | `amd/Llama-3.2-1B-Instruct_rai_1.9.0_npu` | waived, GPU route | `Llama-3.2-1B-Instruct-HRX` (llamacpp-hrx) | `FastFlowLM/Llama-3.2-1B-NPU2` |
| `Llama-3.2-1B-NPU` | `amd/Llama-3.2-1B_rai_1.9.0_npu` | waived, no route | none | none |
| `Llama-3.2-3B-Instruct-NPU` | `amd/Llama-3.2-3B-Instruct_rai_1.9.0_npu` | waived, GPU route | `Llama-3.2-3B-Instruct-HRX` (llamacpp-hrx) | `FastFlowLM/Llama-3.2-3B-NPU2` |
| `Llama-3.2-3B-NPU` | `amd/Llama-3.2-3B_rai_1.9.0_npu` | waived, no route | none | none |
| `Meta-Llama-3-8B-NPU` | `amd/Meta-Llama-3-8B_rai_1.9.0_npu` | waived, no route | none | none |
| `Meta-Llama-3.1-8B-Instruct-NPU` | `amd/Meta-Llama-3.1-8B-Instruct_rai_1.9.0_npu` | waived, GPU route | `Meta-Llama-3.1-8B-Instruct-HRX` (llamacpp-hrx) | none |
| `Mistral-7B-Instruct-v0.2-NPU` | `amd/Mistral-7B-Instruct-v0.2_rai_1.9.0_npu` | waived, no route | none | none |
| `Mistral-7B-Instruct-v0.3-NPU` | `amd/Mistral-7B-Instruct-v0.3_rai_1.9.0_npu` | waived, no route | none | none |
| `Phi-3-mini-128k-instruct-NPU` | `amd/Phi-3-mini-128k-instruct_rai_1.9.0_npu` | waived, no route | none | none |
| `Phi-3.5-mini-instruct-NPU` | `amd/Phi-3.5-mini-instruct_rai_1.9.0_npu` | waived, no route | none | none |
| `Phi-4-NPU` | `amd/phi-4_rai_1.9.0_npu` | waived, no route | none | none |
| `Phi-4-mini-instruct-NPU` | `amd/Phi-4-mini-instruct_rai_1.9.0_npu` | waived, GPU route | `Phi-4-mini-instruct-HRX` (llamacpp-hrx) | `FastFlowLM/Phi4-mini-Instruct-NPU2` |
| `Qwen-2.5-1.5B-Instruct-NPU` | `amd/Qwen-2.5_1.5B_Instruct_rai_1.9.0_npu` | waived, no route | none | none |
| `Qwen2-1.5B-NPU` | `amd/Qwen2-1.5B_rai_1.9.0_npu` | waived, no route | none | none |
| `Qwen2-7B-NPU` | `amd/Qwen2-7B_rai_1.9.0_npu` | waived, no route | none | none |
| `Qwen2.5-0.5B-Instruct-NPU` | `amd/Qwen2.5-0.5B-Instruct_rai_1.9.0_npu` | waived, no route | none | none |
| `Qwen2.5-3B-Instruct-NPU` | `amd/Qwen2.5_3B_Instruct_rai_1.9.0_npu` | waived, no route | none | `FastFlowLM/Qwen2.5-3B-Instruct-NPU2` |
| `Qwen2.5-7B-Instruct-NPU` | `amd/Qwen2.5-7B-Instruct_rai_1.9.0_npu` | waived, no route | none | none |
| `Qwen2.5-Coder-1.5B-Instruct-NPU` | `amd/Qwen2.5-Coder-1.5B-Instruct_rai_1.9.0_npu` | waived, GPU route | `Qwen2.5-Coder-1.5B-Instruct-1bit` (onebit) | none |
| `Qwen2.5-Coder-7B-Instruct-NPU` | `amd/Qwen2.5-Coder-7B-Instruct_rai_1.9.0_npu` | waived, GPU route | `Qwen2.5-Coder-7B-Instruct-1bit` (onebit) | none |
| `Qwen3-1.7B-NPU` | `amd/Qwen3-1.7B_rai_1.9.0_npu` | shipped | `Qwen3-1.7B-NPU-1bit` (onebit, NPU) | `FastFlowLM/Qwen3-1.7B-NPU2` |
| `Qwen3-4B-Instruct-2507-NPU` | `amd/Qwen3-4B-Instruct-2507_rai_1.9.0_npu` | waived, GPU route | `Qwen3-4B-Instruct-2507-HRX` (llamacpp-hrx); NPU measured after the release (below) | `FastFlowLM/Qwen3-4B-Instruct-2507-NPU2` |
| `Qwen3-4B-NPU` | `amd/Qwen3-4B_rai_1.9.0_npu` | shipped | `Qwen3-4B-NPU-1bit` (onebit, NPU) | `FastFlowLM/Qwen3-4B-NPU2` |
| `Qwen3-8B-NPU` | `amd/Qwen3-8B_rai_1.9.0_npu` | waived, GPU route | `Qwen3-8B-HRX` (llamacpp-hrx), `Qwen3-8B-1bit` (onebit) | `FastFlowLM/Qwen3-8B-NPU2` |
| `Qwen3-VL-4B-Instruct-NPU` | `amd/Qwen3-VL-4B-Instruct_rai_1.9.0_npu` | waived, GPU route | `Qwen3-VL-4B-Instruct-HRX` (llamacpp-hrx) | `FastFlowLM/Qwen3-VL-4B-Instruct-NPU2` |
| `Qwen3.5-4B-NPU` | `amd/Qwen3.5_4B_rai_1.9.0_npu` | waived, GPU route | `Qwen3.5-4B-GGUF` (llamacpp-hrx), `Qwen3.5-4B-1bit` (onebit) | `FastFlowLM/Qwen3.5-4B-NPU2` |
| `Qwen3.5-9B-NPU` | `amd/Qwen3.5_9B_rai_1.9.0_npu` | waived, GPU route | `Qwen3.5-9B-GGUF` (llamacpp-hrx) | `FastFlowLM/Qwen3.5-9B-NPU2` |
| `SmolLM2-135M-Instruct-NPU` | `amd/SmolLM2-135M-Instruct_rai_1.9.0_npu` | waived, no route | none | none |
| `VideoChat-Flash-Qwen2.5-7B-NPU` | `amd/VideoChat-Flash-Qwen2_5-7B_InternVideo2-1B_rai_1.9.0_npu` | waived, no route | none | none |
| `gpt-oss-20b-NPU` | `amd/gpt-oss-20b_rai_1.9.0_npu` | waived, GPU route | `gpt-oss-20b-HRX` (llamacpp-hrx) | `FastFlowLM/GPT-OSS-20B-NPU2` |

## Qwen3-4B-Instruct-2507: NPU after the release

`Qwen3-4B-Instruct-2507-NPU` is waived for v2026.52 with a GPU route: `Qwen3-4B-Instruct-2507-HRX` serves the
model from `unsloth/Qwen3-4B-Instruct-2507-GGUF` (`qwen3.rope.freq_base` 5,000,000, as the authors' config gives).
Its shape (`2560x9728x32x8`) is already in the engine's NPU release set, but the only NPU pack,
`FastFlowLM/Qwen3-4B-Instruct-2507-NPU2` at revision `ac798e56` (6 files, 3,303,712,785 bytes), carries the
original Qwen3-4B `config.json`: `rope_theta` 1,000,000 and 40,960 positions, where
`Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f` gives 5,000,000 and 262,144. The engine's NPU route reads
`rope_theta` from that file, so the pack would run at the wrong RoPE base. A release serves the NPU from Q4NX packs
only (engine#3958), so the GGUF cannot stand in. The NPU row and its measurement come after the release
(engine#3741).

## What the pack cards declare

Checked 2026-12-23 against both model cards (AMD's "Source model" line and the FastFlowLM card's `base_model`):

| entry | AMD source model | FastFlowLM `base_model` | reading |
|---|---|---|---|
| Llama-3.2-1B-Instruct, Llama-3.2-3B-Instruct, Qwen3-1.7B, Qwen3-8B, Qwen3-VL-4B-Instruct | same repo as FastFlowLM | same | agree |
| Qwen3.5-4B, Qwen3.5-9B, gpt-oss-20b | `Qwen/Qwen3.5_4B`, `Qwen/Qwen3.5_9B`, `amd/gpt-oss-20b` | `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B`, `openai/gpt-oss-20b` | same model under another spelling or mirror |
| Qwen3-4B, Qwen2.5-3B-Instruct | `Qwen/Qwen3-4B`, `Qwen/Qwen2.5_3B_Instruct` | `Qwen/Qwen3-4B-Base`, `Qwen/Qwen2.5-3B` | the card names the parent of the model, as Qwen's own cards do |
| Gemma-4-12B-it | `google/gemma-4-12B-it` | `google/gemma-4-E2B` | the card's field is wrong for a 12B pack; matched by name and size only |
| Gemma-4-E4B-it | `google/gemma-4-e4b-it-mobius-int4` | `google/gemma-4-E4B-it` | AMD starts from an int4 derivative; same model family |
| Gemma-4-E2B-it, Hy-MT2-1.8B, Phi-4-mini-instruct, Qwen3-4B-Instruct-2507 | (Hy-MT2: no source line) | not declared | matched by name and size only |

## How this was checked

- The catalogue entries, checkpoints and sibling rows come from `server_models.json` on this branch.
- Shapes come from the model authors' own `config.json` files on Hugging Face (`Qwen/Qwen3-1.7B`, `Qwen3-4B`,
  `Qwen3-4B-Instruct-2507`, `Qwen3-8B`), compared against the engine's `config/npu-release-sets.config`.
- FastFlowLM packs come from the authors' own organisation listing (`huggingface.co/api/models?author=FastFlowLM`);
  the variant check reads both model cards (table above).
- Nothing was downloaded or run on a device.
