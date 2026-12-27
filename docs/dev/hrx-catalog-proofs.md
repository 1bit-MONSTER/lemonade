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

The route the appliance serves, end to end: a `lemond` (2026.50.7+1bit, from the 1bit package) with this
branch's `server_models.json`, started by the package's `lemond-onebit`, which sets `LEMONADE_HRX_HRX_BIN` to the
package's `lemonade-hrx` (engine#3399). `lemonade-hrx` execs the engine's own HRX `llama-server` (build 11210,
`a6ff6c124`, engine `a4d4c5bba940`), not AMD's `hrx-b129` download that `backend_versions.json` used to pin (the HRX slot now pins our `1bit-hrx-206d4601` build). The row is
pulled with `POST /api/v1/pull` and loaded with `POST /api/v1/load` (`ctx_size` 4096); the child process it starts
is recorded, for example:

    .../1bit/hrx/llama/bin/llama-server -m <gguf> --ctx-size 4096 --device HRX0 --port <p> --jinja --metrics \
        [--spec-type draft-mtp] --parallel 1 -ngl 99 --cache-reuse 256

One `box-hold gpu` ticket, per entry:

1. the load returns 200, the child is the engine's `llama-server`, and GPU memory (VRAM + GTT,
   `/sys/class/drm/card0/device`) grows by more than the GGUF's size (the weights are on the GPU);
2. one warm-up request, discarded;
3. two greedy chat requests through `lemond` (`temperature 0`, `enable_thinking: false`): "capital of France"
   must answer Paris; "17 * 23" must answer 391, **or** match the CPU reference on the same file
   (MiniCPM-o-2.6: the model itself answers 401 on CPU);
4. three 128-token generations for decode speed;
5. no new `amdgpu` fault/timeout/reset line in `dmesg` during the entry;
6. golden comparison (method of the `loom-benchmark` skill): the 20 `bench_common.PROMPTS`, rendered and
   tokenized by the route's own server, 64 greedy tokens with top-5 log-probs from the route and from the
   lemonade-sdk llama.cpp ROCm build `b1404` (gfx1151) on the same GGUF, one model loaded at a time. Every
   prompt must match in full or first diverge at a near-tie (the two tokens within 1.0 nat in the reference's
   distribution). Where the route's token is outside the reference's top 5, both servers are asked for a
   prefill view (prompt plus the common prefix, top 20), as the skill does after a failure. Qwen3-8B, "Write
   a regular expression that matches an email address.", token 37: the reference gives the two tokens
   -0.740 (its own) and -0.671 (the route's), the route -0.770 and -0.643; both sides repeat run to run.

## Quantized-weight rows: the exact-F32 tie-break (2026-12-18, engine#3741)

Ruled by the engine#3741 orchestrator on 2026-12-18 (05:45 AST, under the owner's delegation;
[engine#3741 comment 7836430223](https://github.com/1bit-MONSTER/engine/issues/3741#issuecomment-7836430223)):

1. **First check, unchanged.** The golden threshold (1.0 nat) against the normal CPU / reference base stays the
   first check of every row.
2. **Tie-break, only for a row that FAILS it.** The tie-break base is the same file dequantized to F32, run on
   the CPU: F32 weights x F32 activations, the exact value of the quantized model.
3. **Pass condition.** The row passes if HRX is within the threshold of that exact value at **every** failing
   position, and the report prints all three per position: HRX, the CPU base, exact.
4. **Limits.** No tie-break without a failing position. It is never used to skip the first check.

Why a base can be the inaccurate side: for a quantized weight ggml's CPU backend does not multiply by the F32
activations. `type_traits_cpu[GGML_TYPE_Q4_0]` is `vec_dot = ggml_vec_dot_q4_0_q8_0`, `vec_dot_type = GGML_TYPE_Q8_0`
(the K-quants: `Q8_K`), so every activation row is first rounded to 8 bits; the "CPU f32" arm on a quantized file
is that approximation. The HRX route keeps the activations in f16 and accumulates in f32. The dequantized file has
F32 weights, so its CPU run rounds nothing.

How it is run (`test/hrx_golden_tiebreak.py`):

    llama-quantize --allow-requantize <row>.gguf <row>-as-F32.gguf F32 4
    python3 test/hrx_golden_tiebreak.py exact POSITIONS.json --server <the route's llama-server> --gguf <row>-as-F32.gguf
    python3 test/hrx_golden_tiebreak.py check POSITIONS.json

`POSITIONS.json` lists the failing positions of the first check: the shared prefix (prompt ids plus the tokens
before the divergence), the route's and the base's token, and the top log-probs of the route and of the base at
that prefix. `exact` starts the same `llama-server` on the CPU (`--device none -ngl 0 -t 4`, under the thermal
wrapper) on the F32 file and records its top log-probs at each prefix. `check` reads "within the threshold" with
the golden's own near-tie measure: the route's token is at most 1.0 nat below the exact arm's top token, in the
exact arm's distribution. It prints the three distributions per position, exits 0 on PASS and 1 on FAIL, and
exits 2 without a verdict when there is no failing position or when a listed position passes the first check.
The F32 file is the parameter count x 4 bytes; it is made for the run and removed after it.

First use, the finding that led to the rule (Qwen3-1.7B-Q4_0, prompt "Write a bash one-liner to count lines in
...", generated position 43; [engine#3741 comment 7835456771](https://github.com/1bit-MONSTER/engine/issues/3741#issuecomment-7835456771)).
The script's report, with the route's log-probs from the installed package (engine `e4957ae2666e`, llama.cpp
`e73d0230d8db`) and the CPU base from the row's first-check run:

    row Qwen3-1.7B-HRX: exact-F32 tie-break, threshold 1.0 nat, exact file Qwen3-1.7B-Q4_0-as-F32.gguf
    position 43, prompt 'Write a bash one-liner to count lines in': route token 16448, base token 28
      HRX       : 16448 -0.971 | 28 -1.176 | 659 -1.366 | 198 -4.069 | 1131 -4.482
      cpu-f32   : 28 -0.339 | 16448 -2.005 | 659 -2.270 | 198 -4.138 | 1131 -4.683
      exact F32 : 16448 -0.972 | 28 -1.173 | 659 -1.365 | 198 -4.107 | 1131 -4.496
      first check: FAIL (base gap 1.666 nat); exact gap: 0.000 nat -> PASS
    verdict: PASS (1 failing position)

This section records the rule and its first report; it is not the row's proof entry, which is added with the
row's full proof.

## Entries and their proofs (2026-12-11)

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen3-8B-HRX | `Qwen/Qwen3-8B-GGUF@7c41481f57cb95916b40956ab2f0b139b296d974 : Qwen3-8B-Q4_K_M.gguf` | `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785` | 9.4 s | 169 → 5,462 (4,794) | Paris / 391 | 32.6, 34.3, 34.0 | PASS 13, 0.187; one prompt by prefill view (below) |
| Qwen3.5-4B-MTP-HRX | `unsloth/Qwen3.5-4B-MTP-GGUF@86835bf9949e4d14d6860f7910b1340ad4f271a9 : Qwen3.5-4B-Q4_K_M.gguf` | `3874209241c9a397e2f62cd3f70f80fd2dfbf0dfccb6838416bdb48a714e8630` | 65.0 s (first load) | 169 → 4,038 (2,703) | Paris / 391 | 81.1, 80.8, 75.4 (draft-mtp, acceptance 64/177) | PASS 13, 0.244 |
| MiniCPM-o-4.5-HRX | `openbmb/MiniCPM-o-4_5-gguf@47eeee5b877167846601d816a192f9a2ee62fc25 : MiniCPM-o-4_5-Q4_K_M.gguf` | `1237a97ee081b8abebc47aa7dad565701e8f5f904cdc92f6723ac4281bbc0932` | 3.1 s | 169 → 5,460 (4,793) | Paris / 391 | 45.0, 44.9, 44.8 | PASS 18, 0.031 |
| MiniCPM-o-2.6-HRX | `openbmb/MiniCPM-o-2_6-gguf@4659f57732eddf7996cdafbd1a646c1db5ff1084 : Model-7.6B-Q4_K_M.gguf` | `4f635fc0c0bb88d50ccd9cf1f1e5892b5cb085ff88fe0d8e1148fd9a8a836bc2` | 4.4 s | 169 → 4,848 (4,464) | Paris. / 401 (= CPU) | 47.2, 47.1, 47.1 | PASS 12, 0.096 |
| Qwen3-30B-A3B-HRX | `Qwen/Qwen3-30B-A3B-GGUF@e4d4bafdfb96a411a163846265362aceb0b9c63a : Qwen3-30B-A3B-Q4_K_M.gguf` | `0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5` | 35.8 s | 169 → 18,329 (17,697) | Paris / 391 | 86.3, 88.9, 91.6 | PASS 11, 0.628 |
| K2-Horizon-3.7B-HRX | `IFM/K2-Horizon-3.7B-GGUF@839b82cdd4e8b7c824b509172ae0cd1fab56576e : K2-Horizon-4B-Q4_K_M.gguf` | `07773aed93890d4f5d08b421430000d5c8d73cefc74fbdc32e67d820f23207b2` | 1.7 s | 169 → 3,630 (3,010) | Paris / 391 | 70.6, 71.5, 70.7 | PASS 11, 0.211 (with BOS, 12-19 re-run; BOS-less was PASS 7, 0.183; see the BOS note) |
| K2-Horizon-0.9B-HRX | `IFM/K2-Horizon-0.9B-GGUF@8055ef2dc1d1577663e03b64f0aaa06ac036d8ef : K2-Horizon-1B-Q4_K_M.gguf` | `78bff592aeba235c767c93a0bda5870d5a4a8dca21c2a2d502930dd3078c79f2` | 1.1 s | 169 → 1,153 (635) | Paris / 391 | 249.7, 250.9, 255.6 | PASS 11, 0.31 |
| LFM3-1.7B-HRX | `LiquidAI/LFM3-1.7B-GGUF@cd0c74c575b5c416f3011b5b4c298077f26ca8c2 : LFM3-1.7B-Q4_K_M.gguf` | `3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4` | 5.1 s | 169 → 1,466 (1,049) | Paris / 391 | 134.9, 130.2, 142.0 | PASS 11, 0.138 |
| LFM2.5-24B-A2B-HRX | `unsloth/LFM2.5-24B-A2B-GGUF@aacc77834f6aa568c93b4dbd6d295059736be98c : LFM2.5-24B-A2B-UD-Q4_K_XL.gguf` | `a235d23638cc5549cb1ff61da7522c8a7e97f056f27093462a1e56f35aba91d8` | 2.4 s | 169 → 14,643 (14,188) | Paris / 391 | 82.4, 81.6, 80.2 | PASS 9, 0.356 (with BOS, 12-19 re-run; BOS-less was PASS 5, 0.356; see the BOS note) |
| K2-Horizon-7B-HRX | `IFM/K2-Horizon-7B-GGUF@d263b697e5b882110bba9f7213107e8c2368ef34 : K2-Horizon-7B-Q4_K_M.gguf` | `eb89c15a0ae9712be2ee462bf43802de14200f20f93b73da6eb68c2ebdd28e4e` | 2.1 s | 169 → 5,778 (5,333) | Paris / 391 | 42.0, 42.2, 42.3 | PASS 16, 0.062 (with BOS, 12-19 re-run; BOS-less was PASS 9, 0.13; see the BOS note) |
| MiniCPM4-8B-HRX | `OpenBMB/MiniCPM4-8B-GGUF@5e4751f57b110a0318cee65ec82109bad89c12b8 : MiniCPM4-8B-Q4_K_M.gguf` | `80b99ec4ceac302e7d474c8659e96b9f6c3bbeb73c41b2ef841c7fcb6d8250f3` | 1.6 s | 169 → 5,153 (4,735) | Paris / 391 | 42.1, 42.3, 42.2 | PASS 12, 0.09 (with BOS, 12-19 re-run; BOS-less was PASS 9, 0.255; see the BOS note) |
| MiniCPM4.1-8B-HRX | `OpenBMB/MiniCPM4.1-8B-GGUF@ebb834d0ad9acfa98bd16bc963ec51be5f7e08c1 : MiniCPM4.1-8B-Q4_K_M.gguf` | `9d2ffb9145bf7a88ddb94b2542b42d925293666c42962aa158eeb62fc9708654` | 6.3 s | 169 → 5,160 (4,735) | Paris / 391 | 42.0, 42.7, 41.9 | PASS 19, 0.157 (with BOS, 12-19 re-run; BOS-less was PASS 13, 0.157; see the BOS note) |
| LFM2.5-8B-A1B-HRX | `LiquidAI/LFM2.5-8B-A1B-GGUF@49c14831707011e64d70b2ebd8462ba08d608434 : LFM2.5-8B-A1B-Q4_K_M.gguf` | `4923ec14f06b968b74d663e5949867d2d9c3bf13a20b8be1a9f9af39989b2bb0` | 1.9 s | 169 → 5,319 (4,917) | Paris / 391 | 141.8, 145.5, 141.8 | PASS 13, 0.504 (with BOS, 12-19 re-run; BOS-less was PASS 11, 0.455; see the BOS note) |
| LFM2-8B-A1B-HRX | `LiquidAI/LFM2-8B-A1B-GGUF@145e98524a2ed11d35a45e0080febcee063749b6 : LFM2-8B-A1B-Q4_K_M.gguf` | `d2185b22630fc68043dac7182f12e86e5ad14990229a90b6c9ad3f4421ddaf82` | 1.3 s | 169 → 5,218 (4,811) | Paris / 391 | 145.8, 153.2, 151.2 | PASS 13, 0.474 (with BOS, 12-19 re-run; BOS-less was PASS 13, 0.474; see the BOS note) |
| DeepSeek-Qwen3-8B-HRX | `unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF@eb48357c179d34dbf515983f798dfb8752a0f261 : DeepSeek-R1-0528-Qwen3-8B-Q4_1.gguf` | `a06b2a5256eaaeeb3f1b66d6a36c68bb8600d0ad5560ad7565218e0f4e5b10c0` | 2.2 s | 169 → 5,624 (5,005) | Paris / 391 (339 / 1,601 tok, reasoning) | 42.9, 42.9, 43.0 | PASS 6, 0.255 |
| Qwen3-14B-HRX | `unsloth/Qwen3-14B-GGUF@a04a82c4739b3ef5fa6da7d10261db2c67dd1985 : Qwen3-14B-Q4_0.gguf` | `009f54ffc8d8082e7921139924229d4deea61c9174a0a357d91384bd299ff78e` | 2.1 s | 169 → 8,831 (8,147) | Paris / 391 | 25.2, 25.0, 25.1 | PASS 13, 0.068 |
| gpt-oss-20b-HRX | `unsloth/gpt-oss-20b-GGUF@d449b42d93e1c2c7bda5312f5c25c8fb91dfa9b4 : gpt-oss-20b-Q4_K_M.gguf` | `c27536640e410032865dc68781d80a08b98f8db5e93575919af8ccc0568aeb4f` | 3.5 s | 169 → 11,213 (11,085) | Paris / 391 | 77.0, 77.3, 77.2 | PASS 10, 0.67 |
| LFM2-24B-A2B-HRX | `LiquidAI/LFM2-24B-A2B-GGUF@6247d03b87c27c05a258feb5acdfb4d5efbf0bd8 : LFM2-24B-A2B-Q4_K_M.gguf` | `eb4d2d4d4e61b795726c2f526c4434ca6bc725ad7a783691b58681f025cf58f2` | 3.0 s | 169 → 14,215 (13,748) | Paris / 391 | 109.8, 109.2, 107.1 | PASS 6, 0.81 (with BOS, 12-19 re-run; BOS-less was PASS 11, 0.708; see the BOS note) |
| granite-4.0-h-tiny-HRX | `unsloth/granite-4.0-h-tiny-GGUF@56b37fdc52891304726c4a0a8b140dd1fc1582d5 : granite-4.0-h-tiny-Q4_K_M.gguf` | `d9baffe0c4c061e699ddeb8a51271f1e1bab29579a27ad3f213bf621a30b24ee` | 1.7 s | 169 → 4,500 (4,058) | Paris. / 391 | 123.9, 121.8, 126.0 | PASS 13, 0.315 |
| Playable1-HRX | `playable/Playable1-GGUF@4763506d9ce9e6487eac5d9459f50561c01c40fd : Playable1-q4_k_m.gguf` | `52e8125c08b55cf37f48488640295c1f4bfd62f0814677368ff1a594d167d2e8` | 1.4 s | 169 → 4,849 (4,466) | Paris / 391 | 47.8, 47.2, 46.9 | PASS 17, 0.065 |
| gpt-oss-20b-mxfp4-HRX | `ggml-org/gpt-oss-20b-GGUF@41e8a94d15d62070b36cf4553a0250717ecf46b8 : gpt-oss-20b-MXFP4.gguf` | `27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901` | 2.4 s | 169 → 11,466 (11,549) | Paris / 391 | 68.7, 69.1, 68.4 | PASS 11, 0.155 |
| Devstral-Small-2507-HRX | `mistralai/Devstral-Small-2507_gguf@ee2f0c00c5c86862f471fbf533268cf01b80d4a6 : Devstral-Small-2507-Q4_K_M.gguf` | `1bcc2b1b7b7ea3168ba2dbe782432c464f2240598bd193930122c41b117c1796` | 12.7 s | 169 → 14,508 (13,670) | Paris / 391 | 15.0, 14.9, 14.9 | PASS 14, 0.145 (with BOS, 12-19 re-run; BOS-less was PASS 14, 0.085; see the BOS note) |
| GLM-4.7-Flash-HRX | `unsloth/GLM-4.7-Flash-GGUF@0d32489ecb9db6d2a4fc93bd27ef01519f95474d : GLM-4.7-Flash-UD-Q4_K_XL.gguf` | `b0d4fbc1211f891b4cfbf2a497160bfe06a49412420068904d426b7a13f4ba7f` | 62.8 s | 169 → 17,141 (16,709) | Paris / 391 | 35.2, 38.6, 39.0 | PASS 11, 0.166 |
| K2-Horizon-32B-HRX | `IFM/K2-Horizon-32B-GGUF@3b21146ff5b0b226b2104dc293a1796e32e3df9f : K2-Horizon-32B-Q4_K_M.gguf` | `a7736a63cdf2b90a27a7b7920ae7d3bf2d2db1b411ac659411729d7447d066c8` | 5.7 s | 169 → 20,969 (20,100) | Paris / 391 | 10.6, 10.7, 10.6 | PASS 16, 0.041 (with BOS, 12-19 re-run; BOS-less was PASS 18, 0.041; see the BOS note) |

`dmesg` amdgpu fault/timeout/reset line count: unchanged across every entry.

The rows added on 12-14 and 12-15 (the LFM rows, K2-Horizon-7B, MiniCPM4-8B, MiniCPM4.1-8B) had their
golden runs made with the sampler pinned in the request on both sides (`repeat_penalty` 1.0,
`frequency_penalty`/`presence_penalty` 0, `temperature` 0, `top_k` 1, `top_p` 1.0, `min_p` 0.0). Left to each
server's defaults the two sides apply different sampler settings and one side emits its own rank-2 token at a
few percent of positions, which reads as a 2-nat divergence; pinned, the self-consistency count is 0/128 on
both sides and what remains is a near-tie swap (engine#3741).

The two LFM 8B rows were run with `ignore_eos` **off**. With it on, a model that had chosen EOS was forced
into a flat 1e-5 tail that the two servers report differently — the route (the engine's `llama-server`)
renormalises after masking EOS (its top reads -0.05), `b1404` reports pre-mask (EOS -0.0, next token -12.35) —
so a stop point read as one `FAIL` (`Why is the sky blue?`, position 43, emoji vs space). With it off both
sides stop where the model stops.

## Embedding entries (2026-12-11, needs the embeddings launch of #87)

Proven the same way, through a `lemond` built from this tree, except steps 3, 4 and 6. Instead, `POST /api/v1/embeddings`
through `lemond` embeds four texts, and llama.cpp ROCm `b1404` (`--embeddings`, same GGUF, loaded alone) embeds
the same four. Each pair of vectors must have cosine similarity >= 0.99. The child was started with
`--embeddings`.

| row | file (repo@revision : file) | sha256 | GPU mem at ready (MiB) | dim | cosine to b1404 (4 texts) |
|---|---|---|---|---|---|
| nomic-embed-text-v1-HRX | `nomic-ai/nomic-embed-text-v1-GGUF@90c80ac5c2a0d13de9a36cf1dec39f34acee54a8 : nomic-embed-text-v1.Q4_K_M.gguf` | `7b910918b82f87301b0301134c4a131a15a6123962e8b89a0554ba7357d285fb` | 169 → 368 | 768 | 0.99952, 0.99968, 0.99965, 0.99953 |
| Qwen3-Embedding-4B-HRX | `Qwen/Qwen3-Embedding-4B-GGUF@f4602530db1d980e16da9d7d3a70294cf5c190be : Qwen3-Embedding-4B-Q4_K_M.gguf` | `2b0cf8f17b4c723c27303015383c27ec4bf2d8314bb677d05e920dd70bb0f16b` | 169 → 8,271 | 2560 | 0.99973, 0.99976, 0.99982, 0.99983 |
| Qwen3-Embedding-8B-HRX | `Qwen/Qwen3-Embedding-8B-GGUF@69d0e58a13e463cd99a9b83e3f5fee7c10265fab : Qwen3-Embedding-8B-Q4_K_M.gguf` | `3fcd3febec8b3fd64435204db75bf0dd73b91e8d0661e0331acfe7e7c3120b85` | 169 → 10,193 | 4096 | 0.99973, 0.99985, 0.99984, 0.99981 |
| Qwen3-Embedding-0.6B-HRX | `Qwen/Qwen3-Embedding-0.6B-GGUF@370f27d7550e0def9b39c1f16d3fbaa13aa67728 : Qwen3-Embedding-0.6B-Q8_0.gguf` | `06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439` | 169 → 1,652 | 1024 | 0.99942, 0.99966, 0.99965, 0.99964 |
| nomic-embed-text-v2-moe-HRX | `nomic-ai/nomic-embed-text-v2-moe-GGUF@ffbcf4c99e5d617dda10ec8c0e9f75754b0cbb80 : nomic-embed-text-v2-moe.Q8_0.gguf` | `06e7a7e594a26985523c18383aba4aad39fe6e14f08ffc6ab5b554e1ccdc3cff` | 169 → 594 | 768 | 0.99964, 0.99965, 0.99958, 0.99907 |

`dmesg` amdgpu fault/timeout/reset line count: unchanged.

## SystemOne entries (2026-12-12, needs the decision-model launch of this change)

Laya and Julia-1 publish no Q4_K_M, in `ggml-org` or `unsloth`. Each row takes `Q8_0`, the smallest published quant and the file of
its `llamacpp` sibling. Each is proven through a `lemond` built from this tree, except steps 3, 4 and 6. Instead,
`POST /api/v1/systemone` sends three requests through `lemond`, the ones `test/server_systemone.py` uses:
- typed answers: choice, noul and score;
- a 2,317-token state;
- a four-label choice.
llama.cpp ROCm `b1404`, given the same GGUF and loaded alone, answers the same three. The choices must be equal, and every
probability, noul and score must be within 0.02. `POST /api/v1/classify` must rank "cooking" first for the
cheesecake text. The child was started as an encoder decision model: `--ctx-size 8192 -b 4096 -ub 4096`.

| row | file (repo@revision : file) | sha256 | GPU mem at ready (MiB) | input tokens (route = b1404) | max diff to b1404 |
|---|---|---|---|---|---|
| Laya-HRX | `ggml-org/Laya-GGUF@83d83a173ecc9a04c5360f3a051e82d498c19b69 : Laya-Q8_0.gguf` | `ac6a51fd7a7907bc9dd61e85f7e6b989f57a635e2232a8f0345f5c51ca6cb3ea` | 169 → 979 | 136, 2317, 35 | 0.0053 |
| Julia-1-HRX | `ggml-org/Julia-1-GGUF@28ada03933a77bd332c197dc86fc2cb24e43b8f9 : Julia-1-Q8_0.gguf` | `ff6cbbe856f1810a8b171528ea908d3b43b5742e73f0698689467559078f347d` | 169 → 484 | 110, 2317, 32 | 0.122 (see below) |

Laya: `/classify` gave cooking 0.694, eating 0.202, pii 0.065 and coding 0.039. The `dmesg` amdgpu fault/timeout/reset line count was unchanged.

Julia-1 (2026-12-13, engine `main` at llama.cpp pin `110e8b55`, which contains fork llama.cpp#642). Before #642 the
2,317-token state failed: `GGML_HRX_STRICT=1` aborted because `GET_ROWS f32 [384,2317]` was not placed on HRX (the
kernel's 2,048-token ceiling). With the pin, states of 2,041, 2,087, 2,317, 3,467 and 3,973 tokens all load and answer.
All three choices are equal to `b1404`'s, but the short requests miss the 0.02 bound. As an arbiter the fork's own CPU
backend (the same `llama-server`, no HRX) was run on the same GGUF. The HRX route follows it, and `b1404` is the outlier:

| answer | b1404 | HRX route | fork CPU |
|---|---|---|---|
| route: billing / shipping / technical | 0.042 / 0.878 / 0.079 | 0.021 / 0.949 / 0.030 | 0.021 / 0.948 / 0.032 |
| angry (noul) | 0.835 | 0.887 | 0.819 |
| urgency: P(1) / P(2) / score | 0.917 / 0.082 / 1.084 | 0.795 / 0.204 / 1.205 | 0.808 / 0.192 / 1.193 |
| topic (2,317 tokens): finance | 0.9992 | 0.9993 | 0.9992 |
| label: cooking / pii | 0.987 / 0.013 | 0.976 / 0.024 | 0.978 / 0.022 |

Max difference: HRX to CPU 0.068 (the noul), `b1404` to CPU 0.110, HRX to `b1404` 0.122. `/classify` gave cooking 0.959,
pii 0.039, eating 0.002 and coding 0.0003. The `dmesg` amdgpu fault/timeout/reset line count was unchanged.

## Qwen2.5-Omni entries (2026-12-14, needs an engine pin with fork llama.cpp#655: engine#4452)

Text decode only (the rows carry no `mmproj`, see below). Proven with steps 1-6 above, but with the child
`llama-server` built from the engine at fork llama.cpp#655 (`5200f5c`, on `cbb79bc`). That change places Qwen2.5's block
M-RoPE (sections `{16, 24, 24, 0}`) on HRX. Without it, `GGML_HRX_STRICT=1` (which `1bit serve --print-backend-env` sets
for this route) aborts both loads with 72 ROPEs off HRX. The rows need an engine pin that contains #655.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen2.5-Omni-3B-HRX | `ggml-org/Qwen2.5-Omni-3B-GGUF@75f1b73b657a50f5092502799457ccb4a4a1f9df : Qwen2.5-Omni-3B-Q4_K_M.gguf` | `4b0bd358c1e9ec55dd3055ef6d71c958c821533d85916a10cfa89c4552a86e29` | 1.3 s | 169 → 2,360 (2,007) | Paris / 391 | 92.9, 92.3, 92.9 | PASS 15, 0.205 |
| Qwen2.5-Omni-7B-HRX | `ggml-org/Qwen2.5-Omni-7B-GGUF@89b785438c8901d4635e42f50480ba5985a1bbf1 : Qwen2.5-Omni-7B-Q4_K_M.gguf` | `09883dff531dc56923a041c9c99c7c779e26ffde32caa83adeeb7502ec3b50fe` | 2.0 s | 169 → 4,844 (4,466) | Paris / 391 | 47.1, 47.2, 47.2 | PASS 16, 0.033 |

`dmesg` amdgpu fault/timeout/reset line count: unchanged.

Re-run 2026-12-15 on the engine pin itself (engine#4452 head `c790d967`, llama.cpp `060a1c64`, which contains #655's
merge `8321ad82`; DL build, child via `ONEBIT_HRX_LLAMA_SERVER` + `GGML_BACKEND_PATH`), same steps:

| row | load | GPU mem at ready (MiB) | answers | decode tok/s (3 runs) | golden vs b1404 |
|---|---|---|---|---|---|
| Qwen2.5-Omni-3B-HRX | 1.4 s | 169 → 2,360 | Paris / 391 | 97.7, 96.2, 98.4 | PASS 15, 0.205 |
| Qwen2.5-Omni-7B-HRX | 1.9 s | 169 → 4,844 | Paris / 391 | 47.3, 48.1, 47.8 | PASS 16, 0.033 |

Fault line count unchanged (162 → 162).

## Reranking entries (2026-12-16, needs the reranking launch of this change)

Neither model has a GGUF in its maker's repo or in `unsloth`. Each row takes a file from its `llamacpp` sibling's repo: the
Q4_K_M where that repo publishes one (jina), else the only file it has (bge, Q8_0). Both are proven through a `lemond` built from
this tree on the engine's HRX llama-server (engine main `cee5cf47`, llama.cpp `19505acc`). Steps 3, 4 and 6 are replaced by:
`POST /api/v1/rerank` through `lemond`, three queries of five documents each; the same requests to llama.cpp ROCm `b1404`
(`--reranking`, same GGUF, loaded alone); and a third arm, `b1404` on the CPU (`--device none`), so the two GPU results can be
measured against one reference. The child was started with `--reranking`. Scores are the model's raw relevance logits.

| row | file (repo@revision : file) | sha256 | GPU mem at ready (MiB) | top document same as b1404 and CPU | full order same as CPU | max score diff: route vs CPU / b1404 vs CPU (score spread) |
|---|---|---|---|---|---|---|
| bge-reranker-v2-m3-HRX | `pqnet/bge-reranker-v2-m3-Q8_0-GGUF@40b702f058a57439f4206f27140d05dadb9c6c10 : bge-reranker-v2-m3-q8_0.gguf` | `ad1a16cbec026ae2a7625ac9f6055d993591acaea64783be595323a508d38042` | 169 → 607 | 3/3 | 2/3 (query 1: two irrelevant documents 0.05 apart swap) | 0.21249 / 0.06867 (6.2 to 18.9) |
| jina-reranker-v1-tiny-en-HRX | `mradermacher/jina-reranker-v1-tiny-en-GGUF@a76777c8b117dd01f69f76af506578c67884ca0a : jina-reranker-v1-tiny-en.Q4_K_M.gguf` | `fb971d6a3eb91d6e536e54da66e86407e2301ed3b3ffa925cbfb8ed11319fc45` | 169 → 296 | 3/3 | 2/3 (query 3: a 0.0001 tie that b1404 GPU orders like the route) | 0.00068 / 0.00082 (0.02 to 0.12) |

`dmesg` amdgpu fault/timeout/reset line count: unchanged (162 → 162).

bge is the row to watch. Its route scores sit 0.21 from the CPU reference, while b1404 on the GPU sits 0.07 from it. That is about
1 % of the score spread, and it moves no relevant document. But it is three times b1404's distance, so it is recorded here as a
measured gap, not called noise.

## Vision models as text entries (2026-12-16)

Text decode only, as for the Qwen2.5-Omni entries: these rows carry no `mmproj` and no `vision` label (see below). Each file is
the Q4_K_M from the maker's repo (LiquidAI, OpenBMB), or from `ggml-org` where the maker publishes no GGUF (Qwen2.5-VL, whose
`llamacpp` sibling uses the same repo). All nine pull from Hugging Face, like the other OpenBMB `llamacpp-hrx` rows (Qwen3-VL-4B from Qwen's repo, gemma-3-4b-it from `ggml-org`); the revisions
and sha256 below are Hugging Face's. The OpenBMB `llamacpp` siblings pull the same repo names from ModelScope. Each row was proven with steps 1-6 above, through a `lemond` built from this tree, on the engine's
HRX llama-server (engine main, llama.cpp `19505acc`), under `box-hold gpu`.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| LFM3-VL-2B-HRX | `LiquidAI/LFM3-VL-2B-GGUF@1add221a5ea6c047fcf1eaaf2d247939d7cf8849 : LFM3-VL-2B-Q4_K_M.gguf` | `56dac2e192ff0d9ab8507f4f1aeb4aed0463449bbbefaac79497f041c95f21eb` | 3.8 s | 169 → 1,456 (1,048) | Paris / 391 | 125.9, 137.7, 136.1 | PASS 17, 0.183 |
| MiniCPM-V-4-HRX | `OpenBMB/MiniCPM-V-4-gguf@60090eeca29c7e58492db014eebf02e9c39a96cf : ggml-model-Q4_K_M.gguf` | `b0ff610e9c92b30389ff1e0dd40fffed3c1f02a9d34a735fd5fba6a5ad25672b` | 2.4 s | 169 → 2,501 (2,088) | Paris / 371 | 93.4, 90.3, 93.4 | PASS 15, 0.1 (with BOS, 12-19 re-run; BOS-less was PASS 14, 0.287; see the BOS note) |
| Qwen2.5-VL-3B-Instruct-HRX | `ggml-org/Qwen2.5-VL-3B-Instruct-GGUF@5037fcf163dd95d1e41d1974465f0898ed108ca2 : Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf` | `d02fe9b69ad8cadbbd228e387667af66612c44bed29ffc8eb1e7caf9ac486c12` | 2.2 s | 169 → 2,360 (1,840) | Paris / 401 | 95.9, 94.2, 95.2 | PASS 12, 0.117 |
| MiniCPM-V-4.5-HRX | `OpenBMB/MiniCPM-V-4_5-gguf@6c477db4ba2566ce10614792e91aa0cb45b061f3 : MiniCPM-V-4_5-Q4_K_M.gguf` | `c1c3c33100b15b4caf7319acce4e23c0eb0ce1cbd12f70e8d24f05aa67b7512f` | 7.2 s | 169 → 5,452 (4,793) | Paris / 391 | 39.4, 38.9, 40.0 | PASS 15, 0.101 |
| Qwen3-VL-4B-Instruct-HRX | `Qwen/Qwen3-VL-4B-Instruct-GGUF@1cd86afb9a95c410a6038ab3b40d8b578c892266 : Qwen3VL-4B-Instruct-Q4_K_M.gguf` | `66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a` | 1.2 s | 169 → 3,415 (2,382) | Paris / 391 | 76.5, 77.8, 78.3 | PASS 14, 0.201 |
| Gemma-3-4b-it-HRX | `ggml-org/gemma-3-4b-it-GGUF@d0976223747697cb51e056d85c532013931fe52e : gemma-3-4b-it-Q4_K_M.gguf` | `882e8d2db44dc554fb0ea5077cb7e4bc49e7342a1f0da57901c0802ea21a0863` | 1.3 s | 169 → 3,018 (2,374) | Paris / 391 | 74.1, 75.2, 75.2 | PASS 14, 0.591 (with BOS, 12-19 re-run; BOS-less was PASS 17, 0.435; see the BOS note) |
| Gemma-4-E2B-it-HRX | `unsloth/gemma-4-E2B-it-GGUF@0314792d7f1f7e229411f620751375812bb9faf2 : gemma-4-E2B-it-Q4_K_M.gguf` | `740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8` | 2.0 s | 169 → 1,872 (file 2,963; host-side table — see below) | Paris / 391 | 103.1, 102.0, 102.5 | PASS 11, 0.744 (with BOS, 12-19 re-run; BOS-less was PASS 14, 0.141; see the BOS note) |
| Gemma-4-E4B-it-HRX | `unsloth/gemma-4-E4B-it-GGUF@bfc15c382204943c3a8fff0c750b94ae2364d7a3 : gemma-4-E4B-it-Q4_K_M.gguf` | `85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87` | 2.4 s | 169 → 3,398 (file 4,747; host-side table — see below) | Paris / 391 | 56.6, 59.2, 58.7 | PASS 13, 0.122 (with BOS, 12-19 re-run; BOS-less was PASS 13, 0.126; see the BOS note) |
| Ornith-1.5-9B-HRX | `ornith-ai/Ornith-1.5-9B-GGUF@abdd624b12ebf020b767fff532ff44fe552b28c3 : Ornith-1.5-9B-Q4_K_M.gguf` | `70c112196e0b7023803c9762752e46d29e612a92c83f995bc3ba1ceb07e8fab6` | 2.0 s | 169 → 6,666 (5,512) | Paris / 391 | 65.2, 70.8, 71.7 | PASS 14, 0.189 |

`dmesg` amdgpu fault/timeout/reset line count: unchanged (162 → 162).

Two answers to the "17 × 23" check are wrong: MiniCPM-V-4 says 371 and Qwen2.5-VL-3B says 401. In both cases these are the
model's answers, not the route's. On the golden set's own "What is 17 * 23?" prompt, Qwen2.5-VL-3B matches b1404 for all 64
tokens, and MiniCPM-V-4 first diverges at token 2 on a 0.007-nat tie.


**Gemma-4-E2B-it-HRX and the host-side per-layer embedding table.** Its GPU memory does not grow by more than the
file: 169 → 1,872 MiB at ready, +5 s 1,872, 2,419 after one request, and a **plateau of 2,443 MiB** after three
requests (one of them a 128-token generation) against the **2,963 MiB** file. The GGUF tensor table (`gguf` reader:
601 tensors, 2,948 MiB total) explains it: **`per_layer_token_embd.weight` is 1,540 MiB (Q5_K)** - Gemma's
"effective 2B" per-layer token-embedding row-lookup table, which the runtime keeps on the host by design - leaving
**1,408 MiB of weights the runtime places on the GPU** (Q4_K 1,070 MiB, Q6_K 205 MiB, F32 106 MiB, BF16 26 MiB,
including `token_embd` 216 MiB). Orchestrator decision (2026-12-16): proof step 1 is about proving the weights the
runtime places on the GPU are there, so the **adjusted check for this architecture is growth >= non-PLE weights**:
2,443 - 169 = **2,274 MiB >= 1,408 MiB**. Golden still passes (PASS 14, gap 0.141 nat) and decode is 103 tok/s.
`test/test_hrx_catalogue_rows.py` pins these numbers and the adjusted check (`HOST_SIDE_TABLE_ROWS`), so this row
cannot be a one-off.

**Gemma-4-E4B-it-HRX** has the same host-side per-layer embedding table: 169 → 3,398 MiB at ready against a 4,747 MiB
file. The GGUF tensor table (`gguf` reader: 720 tensors, 4,732 MiB) shows `per_layer_token_embd.weight` 1,848 MiB
(Q5_K) host-side, leaving **2,884 MiB** of weights the runtime places on the GPU (Q4_K 2,166, Q6_K 453, F32 212,
BF16 52). Adjusted check: growth 3,398 - 169 = **3,229 MiB >= 2,884 MiB**. Golden PASS 13, gap 0.126 nat; decode
57-59 tok/s. Pinned in `HOST_SIDE_TABLE_ROWS` like the E2B row.

## Qwen3.5-27B and Qwen2.5-Coder-32B entries (2026-12-16)

Qwen3.5-27B is a text row (its `llamacpp` sibling carries an `mmproj`; this row does not, and has no `vision` label), with the
unsloth Q4_K_M because Qwen publishes no GGUF of it. Qwen2.5-Coder-32B uses Qwen's own single-file Q4_K_M. Both were proven with
steps 1-6 above, through a `lemond` built from this tree, on the engine's HRX llama-server (llama.cpp `19505acc`), under `box-hold gpu`.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen3.5-27B-HRX | `unsloth/Qwen3.5-27B-GGUF@3221f178a6b842d04f1fb42f1c413534adcc0a6a : Qwen3.5-27B-Q4_K_M.gguf` | `84b5f7f112156d63836a01a69dc3f11a6ba63b10a23b8ca7a7efaf52d5a2d806` | 55.1 s | 169 → 16,149 (15,965) | Paris / 391 | 9.9, 10.3, 10.4 | PASS 16, 0.04 |
| Qwen2.5-Coder-32B-Instruct-HRX | `Qwen/Qwen2.5-Coder-32B-Instruct-GGUF@9d3053fce650fe1cdbdb75998c2a87add9d178ef : qwen2.5-coder-32b-instruct-q4_k_m.gguf` | `4d64b316b5e6319d9613e0d97935d9ebd631fc7e334da400d00085eca749d085` | 13.6 s | 169 → 20,067 (18,931) | Paris / 391 | 11.0, 11.0, 11.0 | PASS 17, 0.06 |

`dmesg` amdgpu fault/timeout/reset line count: unchanged (162 → 162). Both are dense 27-32B models, so decode is about 10-11
tok/s; that is a speed fact, not a defect.

## Qwen3.5-9B-GGUF entry (2026-12-16)

This upstream row (no `-HRX` suffix; vision row, carries `mmproj-F16.gguf` and the `vision` label) was
returned to `llamacpp-hrx` after its direct `lemond` re-proof passed. It was one of the five rows #116
switched and #117 reverted; the other four fail their re-proofs and stay `llamacpp`. The re-proof ran on
fork main `6ea497a4` under one `box-hold gpu` ticket on the llama.cpp HRX-server route (the loom card
`/data/loom-cards/qwen3.5-9b-loom/` is unusable: its `@drafter/Qwen3.5-9B-DFlash-Q8_0.gguf` weight link is
missing, so lemond falls back to the llama.cpp route); the catalogue `checkpoint` is the row proven below.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen3.5-9B-GGUF | `unsloth/Qwen3.5-9B-GGUF@3885219b6810b007914f3a7950a8d1b469d598a5 : Qwen3.5-9B-UD-Q4_K_XL.gguf` | `6f5d30666c2d8ae16a306e616d95341dcf3cc46810df84d7e6f5a7d1e4c1b293` | 17.8 s | 169 → 5,749 (5,690) | Paris / 391 | 37.0, 36.8, 37.3 | PASS 17, 0.105 |

`dmesg` amdgpu fault/timeout/reset lines: 0. The 5,580 MiB growth is 110 MiB (1.9 %) under the 5,690 MiB
file. `1bit serve` logs `memory: need 6.23 GiB (weights 5.56 + KV/state 0.17 + compute 0.50)`, and 5.56 GiB
is 5,693 MiB, matching the file: no host-side tensor is involved (unlike the Gemma PLE rows). It is the
same immediate-after-load accounting shortfall as the accepted `gpt-oss-20b-HRX` rows (41 and 252 MiB under
their files), stated as measured with no host-side reason. The proof exercises the text path (load, two
chat answers, decode, golden); the row's `vision` path (mmproj) is not claimed by this entry.

**Condition 2: distribution against the same CPU f32 base logits (2026-12-18).** Windows: 512 tokens × 8
chunks of wiki.test.raw; the base was recorded by the package `llama-perplexity` on the CPU (`--device
none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 8.6471 ± 0.50409) with the installed package
`1bit 0.0.1 (engine e4957ae2666e llama.cpp e73d0230d8db hrx-system aa5d8466f50f built 2026-12-18T06:36:04Z)`.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.00243 ± 0.00008 | 0.00155 | 0.0163 | 0.072 | 97.55 ± 0.34 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.00268 ± 0.00009 | 0.00177 | 0.0166 | 0.084 | 97.26 ± 0.36 % |

HRX mean KLD is 0.002428 ± 0.000076 vs b1404 0.002681 ± 0.000091 (delta −0.000253, combined SE 0.000119
= −2.13 SE); same top-1 is 97.55 ± 0.34 % vs 97.26 ± 0.36 % (delta +0.294 %, combined SE 0.498 % = +0.59
SE). HRX is lower on mean KLD, median (0.00155 vs 0.00177), 99 % (0.0163 vs 0.0166) and max (0.072 vs
0.084), and higher on same top-1; condition 2 PASS under the 12-18 00:45 uniform bar.

## Qwen2.5-VL-7B-Instruct-GGUF entry (2026-12-17)

This upstream row (no `-HRX` suffix; vision row, carries `mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf` and the
`vision` label) was returned to `llamacpp-hrx` after its direct `lemond` re-proof passed. It was one of the
five rows #116 switched and #117 reverted. On the package of 2026-12-16 20:18Z (engine `a6c9f5e5`, llama.cpp
`ba31314c12fb`) the earlier failure is gone: under `GGML_HRX_STRICT=1` it used to `ggml_abort` (exit 134)
with `placement_observer: "norm-0" is RMS_NORM f32 ... not placed on HRX; 114 of 961 nodes off HRX
(RMS_NORM x 57, GET_ROWS x 1, ROPE x 56), 228 splits`. The re-proof ran on fork main `0c41240bf` under one
`box-hold gpu` ticket on the llama.cpp HRX-server route; the catalogue `checkpoint` is the row proven below.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B-Instruct-GGUF | `ggml-org/Qwen2.5-VL-7B-Instruct-GGUF@508edd0afaa66bb9e9f40587acc2184f02daf1f6 : Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf` | `9258bf05b12686d097ff3b6b18d968ab393649780aa2b3cd67fec43d50554392` | 1.5 s | 169 → 4,849 (4,466) | Paris / 391 | 46.8, 47.3, 47.1 | PASS 14, 0.081 |

`dmesg` amdgpu fault/timeout/reset lines: 0. GPU growth at ready is 4,680 MiB, 214 MiB over the 4,466 MiB
model file (the mmproj is not loaded into the text route). The proof exercises the text path (load, two
chat answers, decode, golden); the row's `vision` path (mmproj) is not claimed by this entry.

**Condition 2: distribution against the same CPU f32 base logits (2026-12-18).** Windows: 512 tokens × 8
chunks of wiki.test.raw; the base was recorded by the package `llama-perplexity` on the CPU (`--device
none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 10.2112 ± 0.61202) with the installed package
`1bit 0.0.1 (engine e4957ae2666e llama.cpp e73d0230d8db hrx-system aa5d8466f50f built 2026-12-18T06:36:04Z)`.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.00413 ± 0.00013 | 0.00302 | 0.0231 | 0.118 | 96.28 ± 0.42 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.00469 ± 0.00013 | 0.00345 | 0.0272 | 0.107 | 96.32 ± 0.42 % |

HRX mean KLD is 0.004134 ± 0.000129 vs b1404 0.004690 ± 0.000125 (delta −0.000556, combined SE 0.000180
= −3.10 SE); same top-1 is 96.28 ± 0.42 % vs 96.32 ± 0.42 % (delta −0.049 %, combined SE 0.591 % = −0.08
SE). HRX is lower on mean KLD, median (0.00302 vs 0.00345) and 99 % (0.0231 vs 0.0272), higher on max
(0.118 vs 0.107), and same top-1 within 0.1 SE; condition 2 PASS under the 12-18 00:45 uniform bar.

## K2-Horizon-MoVA-36B-A4B-GGUF entry (2026-12-17)

This upstream row (`llamacpp-hrx` assigned by #116, listed PENDING since) was proven by a direct `lemond`
proof on the package of 2026-12-16 20:18Z (engine `a6c9f5e5`, llama.cpp `ba31314c12fb`, hrx-system
`aa5d8466f50f`) under one `box-hold gpu` ticket. The row is text (labels `chat`, `reasoning`,
`tool-calling`; no `mmproj`). The re-proof ran on fork main `f2806740f` on the llama.cpp HRX-server route;
the catalogue `checkpoint` is the row proven below.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| K2-Horizon-MoVA-36B-A4B-GGUF | `IFM/K2-Horizon-MoVA-36B-A4B-GGUF@ee39be74ac2cfe841af7895b5a420a105ad1b9a8 : K2-Horizon-MoVA-36B-A4B-Q4_K_M.gguf` | `513dd78590ac29135a7cea5a99865d57d65291b1f857a8904fb9b1878d4f4cbd` | 3.2 s | 169 → 22,167 (21,332) | Paris / 17 * 23 = 391 | 51.4, 51.5, 50.9 | PASS 10, 0.346 (with BOS, 12-19 re-run; BOS-less was PASS 10, 0.48; see the BOS note) |

`dmesg` amdgpu fault/timeout/reset lines: 0. GPU growth at ready is 21,998 MiB, 666 MiB over the 21,332 MiB
model file (weights, KV/state and compute workspace). The proof exercises load, two chat answers, decode and
the 20-prompt golden against b1404; the other 10 golden prompts are near-tie swaps (max gap 0.48 nat), none
a full mismatch (`FAIL 0`).

**Condition 2: distribution against the same CPU f32 base logits (2026-12-19).** Windows: 512 tokens × 8
chunks of wiki.test.raw; the base was recorded by the package `llama-perplexity` on the CPU (`--device
none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 9.5211 ± 0.56876) on the post-clamp package `1bit 0.0.1 (engine f02aef4e5519 llama.cpp f8c98e95ae6a hrx-system aa5d8466f50f built 2026-12-19T02:00:01Z)`;
the arm logs read the base back as `Mean PPL(base) = 9.521129 ± 0.568762`, the base's own Final estimate
at the four decimals it prints.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.010581 ± 0.001395 | 0.003769 | 0.090278 | 2.114934 | 95.539 ± 0.457 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.009552 ± 0.000633 | 0.004314 | 0.082505 | 0.665230 | 95.147 ± 0.476 % |

HRX mean KLD is 0.010581 ± 0.001395 vs b1404 0.009552 ± 0.000633 (delta +0.001029, combined SE 0.001532
= +0.67 SE); same top-1 is 95.539 ± 0.457 % vs 95.147 ± 0.476 % (delta +0.392 %, combined SE
0.660 % = +0.59 SE). HRX is slightly higher on mean KLD (+0.001029) and on 99 % (0.090278 vs 0.082505), lower on the median (0.003769 vs 0.004314), higher on the maximum (2.114934 vs 0.665230), and higher on same top-1 (+0.392 %); both deltas are inside the 2-combined-SE bar; condition 2 PASS under the 12-18 00:45 uniform bar.

## Pre-#116 rows given their proof entries (2026-12-17)

These seven `-HRX` rows have carried `llamacpp-hrx` since before #116 with no proof entry (LEGACY in
`test/test_hrx_recipe_proof.py`). Each file was already on the box, in the appliance's Hugging Face cache, at the repo's current
`main`, and was hardlinked, not downloaded. Its sha256 equals Hugging Face's LFS etag. Each row was proven with steps 1-6 above, through
a `lemond` built from fork main on the engine's HRX llama-server at the engine pin (llama.cpp `ba31314c`), with
`GGML_HRX_STRICT=1`, in one `box-hold gpu` ticket.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| gemma-3-270m-it-HRX | `unsloth/gemma-3-270m-it-GGUF@c90975dbd40c0c7b275fefaae758c3415c906238 : gemma-3-270m-it-UD-IQ2_M.gguf` | `08b4c8b88efb38ea0b59aa0dd4c8259ada515fd66448136df737a273b7da2d47` | 3.3 s | 169 → 502 (174) | Paris / 17 * 23 = 369 | 186.0, 194.3, 201.5 | PASS 8, 0.917 (with BOS, 12-19 re-run; BOS-less was PASS 20, 0.0; see the BOS note) |
| PromptBridge-0.6b-Alpha-HRX | `mradermacher/PromptBridge-0.6b-Alpha-GGUF@76bde20ec8a89895e94dfc528b49b1bf494d3241 : PromptBridge-0.6b-Alpha.Q4_K_M.gguf` | `35032c422dd565a192ce3600db179963126e77279cc72cdcc22a201bd6059cf4` | 4.3 s | 169 → 1,139 (378) | Seineau / 17 × 23 = 391 | 354.0, 374.7, 380.0 | PASS 7, 0.261 |
| Bonsai-4B-HRX | `prism-ml/Bonsai-4B-gguf@78f2c2bacd0904ffaba24b4873ed975e5818354a : Bonsai-4B-Q1_0.gguf` | `4524b3f997f0f06444e568d1f26e2efd69effa3218c7ad3047432fb171e42168` | 3.0 s | 169 → 1,501 (545) | Paris / 17 * 23 = 391 | 114.2, 123.0, 126.3 | PASS 18, 0.011 |
| MiniCPM5-1B-HRX | `OpenBMB/MiniCPM5-1B-GGUF@5385560dd3e232bcc3577fd9442c332cad2facbd : MiniCPM5-1B-Q4_K_M.gguf` | `81b64d05a23b17b34c475f42b3e72fbde62d4b92cc34541f7a8031d0752deafa` | 3.2 s | 169 → 976 (656) | Paris / 21 | 300.6, 307.0, 303.1 | PASS 10, 0.182 |
| LFM2-1.2B-HRX | `LiquidAI/LFM2-1.2B-GGUF@5399e76c648f4eb8c053feb1ab747277dea5bf8b : LFM2-1.2B-Q4_K_M.gguf` | `55175400e3f509a9616227afeffd58d87e80b9f628a5d3d54ada884d85221fed` | 2.9 s | 169 → 1,098 (697) | Paris / 391 | 241.0, 247.7, 249.1 | PASS 13, 0.188 (with BOS, 12-19 re-run; BOS-less was PASS 13, 0.093; see the BOS note) |
| Llama-3.2-1B-Instruct-HRX | `unsloth/Llama-3.2-1B-Instruct-GGUF@b69aef112e9f895e6f98d7ae0949f72ff09aa401 : Llama-3.2-1B-Instruct-UD-Q4_K_XL.gguf` | `bb1e301352132cc8e804ccde1c024f78c060d2da64e260e2123e057cb0540094` | 3.2 s | 169 → 1,280 (795) | Paris / 391 | 219.7, 219.6, 216.3 | PASS 15, 0.074 (with BOS, 12-19 re-run; BOS-less was PASS 15, 0.07; see the BOS note) |
| MiniCPM-V-4.6-HRX | `OpenBMB/MiniCPM-V-4.6-gguf@ac0c3e0252360919973176bf63a2dbffdc67d6bd : MiniCPM-V-4_6-Q4_K_M.gguf` | `6b0c74962c44bc6bf4b655b9b02c13eda9d5a0491543ae976d1ac18e4b7892e2` | 3.5 s | 169 → 899 (504) | Paris / 391 | 258.1, 272.4, 269.7 | PASS 11, 0.401 |

`dmesg` amdgpu fault/timeout/reset line count: unchanged (3 → 3).

Three of the answers are wrong: gemma-3-270m says 369, PromptBridge-0.6b says "Seineau", and MiniCPM5-1B says 21. In each case
the wrong answer comes from the model, not the route. On the golden set's own capital and 17 × 23 prompts the route matches b1404
token for token, except MiniCPM5-1B's 17 × 23 reply, which first diverges at token 63 on a 0.049-nat tie.

**Condition 2: distribution against the same CPU f32 base logits (2026-12-18).** Windows: 512 tokens × 8
chunks of wiki.test.raw; bases recorded by the package `llama-perplexity` on the CPU (`--device none -ngl 0
-t 4` under `~/lb/thermal-run.sh`) with the installed package `1bit 0.0.1 (engine e4957ae2666e llama.cpp
e73d0230d8db hrx-system aa5d8466f50f built 2026-12-18T06:36:04Z)`. All seven rows are measured: the first four
files were on the box, and the three remaining ones (`PromptBridge-0.6b-Alpha-HRX`, `Bonsai-4B-HRX`,
`Llama-3.2-1B-Instruct-HRX`) were pulled on 2026-12-18 and measured with the same package.

| row | base PPL | arm | mean KLD | median | 99 % | max | same top-1 | 2-SE verdict |
|---|---|---|---|---|---|---|---|---|
| gemma-3-270m-it-HRX | 71.6094 ± 6.46698 | HRX (strict) | 0.00978 ± 0.00035 | 0.00609 | 0.0702 | 0.253 | 95.05 ± 0.48 % | **PASS** (KLD −2.86 SE, top +1.31 SE) |
|  |  | b1404 ROCm | 0.01120 ± 0.00036 | 0.00749 | 0.0644 | 0.279 | 94.12 ± 0.52 % | — |
| LFM2-1.2B-HRX | 15.4429 ± 0.97816 | HRX (strict) | 0.00202 ± 0.00007 | 0.00134 | 0.0122 | 0.064 | 97.70 ± 0.33 % | **PASS** (KLD −4.12 SE, top +0.70 SE) |
|  |  | b1404 ROCm | 0.00243 ± 0.00007 | 0.00163 | 0.0162 | 0.045 | 97.35 ± 0.36 % | — |
| MiniCPM5-1B-HRX | 30.2715 ± 2.18581 | HRX (strict) | 0.00507 ± 0.00017 | 0.00424 | 0.0208 | 0.294 | 94.71 ± 0.50 % | **PASS** (KLD −3.41 SE, top +0.62 SE) |
|  |  | b1404 ROCm | 0.00577 ± 0.00011 | 0.00494 | 0.0239 | 0.078 | 94.27 ± 0.52 % | — |
| MiniCPM-V-4.6-HRX | 17.0754 ± 1.20064 | HRX (strict) | 0.00474 ± 0.00036 | 0.00240 | 0.0420 | 0.628 | 96.52 ± 0.41 % | **PASS** (KLD −1.48 SE, top +0.67 SE) |
|  |  | b1404 ROCm | 0.00552 ± 0.00039 | 0.00284 | 0.0505 | 0.622 | 96.13 ± 0.43 % | — |
| PromptBridge-0.6b-Alpha-HRX | 28.3674 ± 2.04153 | HRX (strict) | 0.01134 ± 0.00027 | 0.00860 | 0.0553 | 0.199 | 93.19 ± 0.56 % | **PASS** (KLD −2.27 SE, top +0.67 SE) |
|  |  | b1404 ROCm | 0.01230 ± 0.00032 | 0.00937 | 0.0596 | 0.365 | 92.65 ± 0.58 % | — |
| Bonsai-4B-HRX | 16.5100 ± 1.17434 | HRX (strict) | 0.00014 ± 0.00001 | 0.00010 | 0.0008 | 0.004 | 99.46 ± 0.16 % | **PASS** (KLD −9.90 SE, top +0.60 SE) |
|  |  | b1404 ROCm | 0.00021 ± 0.00001 | 0.00015 | 0.0011 | 0.003 | 99.31 ± 0.18 % | — |
| Llama-3.2-1B-Instruct-HRX | 14.7350 ± 0.92788 | HRX (strict) | 0.00174 ± 0.00007 | 0.00115 | 0.0112 | 0.090 | 98.82 ± 0.24 % | **PASS** (KLD −4.37 SE, top +0.69 SE) |
|  |  | b1404 ROCm | 0.00226 ± 0.00009 | 0.00151 | 0.0151 | 0.124 | 98.58 ± 0.26 % | — |

HRX is lower on mean KLD and median for all seven; the 99 % tail is lower for LFM2-1.2B, MiniCPM5-1B,
MiniCPM-V-4.6, PromptBridge-0.6b-Alpha, Bonsai-4B and Llama-3.2-1B (higher for gemma-3-270m), the maximum is
higher for LFM2-1.2B, MiniCPM5-1B and Bonsai-4B (lower for gemma-3-270m, PromptBridge-0.6b-Alpha and
Llama-3.2-1B, equal for MiniCPM-V-4.6), and same top-1 is higher for all seven. All seven pass under the
12-18 00:45 uniform 2-SE bar.

## Nemotron-3-Nano-30B-A3B-GGUF entry (2026-12-17)

This upstream row (`llamacpp-hrx` assigned by #116, listed PENDING since) was proven by a direct `lemond`
proof on the package of 2026-12-16 20:18Z (engine `a6c9f5e5`, llama.cpp `ba31314c12fb`, hrx-system
`aa5d8466f50f`) under one `box-hold gpu` ticket. The row is text (no `mmproj`). The re-proof ran on fork
main `13962f900` on the llama.cpp HRX-server route; the catalogue `checkpoint` is the row proven below.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Nemotron-3-Nano-30B-A3B-GGUF | `unsloth/Nemotron-3-Nano-30B-A3B-GGUF@9ad8b366c308f931b2a96b9306f0b41aef9cd405 : Nemotron-3-Nano-30B-A3B-UD-Q4_K_XL.gguf` | `627f5b04aedc97f967332f331bd75b7a4ed2f33ca83e6ee74b44235cc1887890` | 3.5 s | 350 → 21,994 (21,776) | Paris / 391 | 67.3, 67.2, 66.4 | PASS 13, 0.508 (with BOS, 12-19 re-run; BOS-less was PASS 12, 0.67; see the BOS note) |

`dmesg` amdgpu fault/timeout/reset lines: 0. The ticket started with 350 MiB already in use on the device
(another process's residual), so the growth measured is 21,644 MiB, 132 MiB under the 21,776 MiB model file;
from the usual 169 MiB idle it would be 21,825 MiB. No host-side tensor is involved. The proof exercises
load, two chat answers, decode and the 20-prompt golden against b1404; the other 8 golden prompts are
near-tie swaps (max gap 0.67 nat), none a full mismatch (`FAIL 0`).

**Condition 2: distribution against the same CPU f32 base logits (2026-12-19).** Windows: 512 tokens × 8
chunks of wiki.test.raw; the base was recorded by the package `llama-perplexity` on the CPU (`--device
none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 8.5307 ± 0.50929) on the post-clamp package `1bit 0.0.1 (engine f02aef4e5519 llama.cpp f8c98e95ae6a hrx-system aa5d8466f50f built 2026-12-19T02:00:01Z)`;
the arm logs read the base back as `Mean PPL(base) = 8.530712 ± 0.509293`, the base's own Final estimate
at the four decimals it prints.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.030413 ± 0.002569 | 0.005388 | 0.433417 | 3.516306 | 94.167 ± 0.519 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.069646 ± 0.005967 | 0.005844 | 1.282455 | 5.122165 | 92.402 ± 0.587 % |

HRX mean KLD is 0.030413 ± 0.002569 vs b1404 0.069646 ± 0.005967 (delta -0.039233, combined SE 0.006497
= -6.04 SE); same top-1 is 94.167 ± 0.519 % vs 92.402 ± 0.587 % (delta +1.765 %, combined SE
0.784 % = +2.25 SE). HRX is lower on mean KLD, median (0.005388 vs 0.005844), 99 % (0.433417 vs 1.282455) and maximum (3.516306 vs 5.122165), higher on same top-1 (+1.765 %); condition 2 PASS under the 12-18 00:45 uniform bar.

## Qwen3.6-27B-MTP-GGUF entry (2026-12-17)

This upstream row was assigned `llamacpp-hrx` by #116 and has been listed PENDING since. It is a vision row: it carries
`mmproj-F16.gguf` and its GGUF holds an MTP head. A direct `lemond` proof in one `box-hold gpu` ticket proves it, run on:
- fork main `6aafd2909`;
- our HRX llama-server built at the engine pin (llama.cpp `ba31314c`, the cl-3741 build);
- `GGML_HRX_STRICT=1`.

No download: the GGUF was already on the box at the repo's current `main`, and was copied into the proof cache. Its sha256
equals HF's LFS etag. `lemond` started the child with `--mmproj … --spec-type draft-mtp`, so the proof includes MTP drafting.
Every measured request logged a draft acceptance rate (the last five: 0.65–0.89).

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen3.6-27B-MTP-GGUF | `unsloth/Qwen3.6-27B-MTP-GGUF@5cb35eb3dcbf52dbce5f87dbc64df6aaffadcace : Qwen3.6-27B-UD-Q4_K_XL.gguf` | `4085665ee36d82a672a238a43f0e5643f2f0e39f2d7bd5d373f0ef10ecf53095` | 6.6 s | 169 → 24,451 (17,079 + mmproj 885) | Paris / 391 | 19.8, 19.1, 19.8 (MTP drafted) | PASS 17, 0.089 |

Placement under strict: 4,329 nodes, 1 off HRX (`GET_ROWS` x 1, by design), 0 unexplained, 2 graph splits.

`dmesg` amdgpu fault/timeout/reset line count: unchanged (3 → 3).

The GPU growth at ready is 24,282 MiB: 6,318 MiB over the model and mmproj files. `1bit serve` prices
17.58 GiB (weights 16.68, KV/state 0.40, compute 0.50). That figure leaves out the mmproj and the MTP draft context. The
6.3 GiB is stated as measured; it is not split here.

The b1404 reference ran without drafting. Greedy drafting is lossless, so the 64-token goldens compare like for like.
The proof exercises the text path: load, two chat answers, drafted decode and the golden. The `vision` path is not
claimed by this entry.
**Condition 2: distribution against the same CPU f32 base logits (2026-12-18).** Windows: 512 tokens × 8
chunks of wiki.test.raw; the base was recorded by the package `llama-perplexity` on the CPU (`--device
none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 6.4627 ± 0.35377) with the installed package `1bit 0.0.1
(engine e4957ae2666e llama.cpp e73d0230d8db hrx-system aa5d8466f50f built 2026-12-18T06:36:04Z)`.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.00203 ± 0.00011 | 0.00093 | 0.0225 | 0.114 | 97.60 ± 0.34 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.00226 ± 0.00012 | 0.00106 | 0.0219 | 0.113 | 97.26 ± 0.36 % |

HRX mean KLD is 0.002033 ± 0.000107 vs b1404 0.002259 ± 0.000117 (delta −0.000226, combined SE 0.000159
= −1.43 SE); same top-1 is 97.60 ± 0.34 % vs 97.26 ± 0.36 % (delta +0.343 %, combined SE 0.496 % = +0.69
SE). HRX is lower on mean KLD and median (0.00093 vs 0.00106), higher on same top-1, the 99 % tail
(0.0225 vs 0.0219) and the maximum (0.114 vs 0.113); condition 2 PASS under the 12-18 00:45 uniform bar.


## Qwen3.5-4B-GGUF entry (2026-12-17)

This upstream row is a vision row: it carries `mmproj-F16.gguf` and the `vision` label. #116 switched it, #117 reverted
it, and it is now returned to `llamacpp-hrx` after its direct `lemond` re-proof passed.

Its earlier failure was a route redirect, not a kernel. The file's sha256 is listed in `config/loom-routes.json`, so
`1bit serve --device hrx` sent it to its Loom card and `lemonade-hrx` exited 5 ("--device loom is not a llama-server").
Engine #4623 makes `lemonade-hrx` pass `--no-loom`, so a `llamacpp-hrx` row gets the llama.cpp HRX route.

**Package identity:** the re-proof ran on the installed package of 2026-12-17 11:24Z, `1bit 0.0.1 (engine
1b02c13a3792 llama.cpp 0d405c598414 hrx-system aa5d8466f50f)`.
- **Route:** a private `lemond` (build `2026.53.0~2091.f2806740`) whose catalogue had this PR's row change
  (`Qwen3.5-4B-GGUF` on `llamacpp-hrx`) applied locally for the run. It started `lemonade-hrx` from a package view
  whose `lemonade-hrx` is byte-identical to the installed one (engine #4623) and whose other entries link to
  `/opt/1bit-package/1bit`. That started the package's HRX llama-server
  (`/opt/1bit-package/1bit/hrx/llama/bin/llama-server`, as recorded from `/proc`), under `GGML_HRX_STRICT=1`.
- **Ticket:** one `box-hold gpu`.
- **File:** already on the box, at the repo's current `main`, hardlinked; sha256 = HF's LFS etag.
- **Catalogue:** the `checkpoint` is the row proven below.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen3.5-4B-GGUF | `unsloth/Qwen3.5-4B-GGUF@e87f176479d0855a907a41277aca2f8ee7a09523 : Qwen3.5-4B-UD-Q4_K_XL.gguf` | `b252c5610a42ca82d20fe2a12813e9d069eed89292907e26c783eeb0bc961bc7` | 2.0 s | 169 → 8,624 (2,777 + mmproj 641) | Paris / 391 | 61.3, 60.9, 58.7 | PASS 15, 0.076 |

**Placement under strict:** 1,953 nodes, 1 off HRX (`GET_ROWS`, by design), 0 unexplained, 2 graph splits. That
line is logged by the load child and again by the golden's route child. The child ran with `--mmproj`.

**dmesg:** the amdgpu fault/timeout/reset line count is unchanged (3 → 3).

**Memory:** GPU growth at ready is 8,455 MiB, 5,037 MiB over the model and mmproj files. `1bit serve` prices
3.39 GiB (weights 2.71, KV/state 0.17, compute 0.50), with no mmproj and no image-encoder workspace. The excess is
stated as measured; it is not split here.

**Scope:** the proof exercises the text path (load, two chat answers, decode, golden). The `vision` path is not claimed.

**Condition 2: distribution against the same CPU f32 base logits (2026-12-18).** Windows: 512 tokens × 8 chunks of `wiki.test.raw`; the base was recorded by the package `llama-perplexity` on the CPU (`--device none -ngl 0 -t 4`, thermal-run) — PPL 10.1155 ± 0.61394. 2-combined-SE bar (engine#3741 orchestrator 00:45): HRX passes when not worse than the b1404 reference arm by more than 2 combined SE on mean KLD and same-top-1.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.00169 ± 0.00005 | 0.00112 | 0.0108 | 0.044 | 97.79 ± 0.33 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.00193 ± 0.00006 | 0.00131 | 0.0124 | 0.042 | 97.84 ± 0.32 % |

Verdict: HRX mean KLD delta -0.00024 (combined SE 0.00008; -3.02 SE); same top-1 delta -0.049 % (combined SE 0.458 %; -0.11 SE); **PASS** under the 2-combined-SE bar.

## Qwen3-Coder-30B-A3B-Instruct-GGUF entry (2026-12-17)

This upstream text row (no `mmproj`) was switched by #116 and reverted by #117. It now returns to `llamacpp-hrx`
under the **dual-reference rule** that the engine#3741 orchestrator ruled on 2026-12-17 (11:20 and 13:45 AST, under
the owner's delegation). The row places fully on HRX. It failed only the single-reference golden against b1404,
which is 128-expert top-8 MoE reference noise, so it passes when all three conditions below hold:
1. **Each prompt follows a reference:** at its first divergence, the route stays within the 1.0-nat near-tie of
   b1404 **or** of the same-binary CPU f32. Each prompt says which reference it followed.
2. **Distribution is no worse than b1404's:** HRX's KLD and same-top-1 against same-binary CPU f32 are no worse
   than b1404's against the same CPU logits, within the standard error.
3. **A prompt that follows neither reference** passes only if, at one shared prefix, HRX's gap to its nearest
   reference is ≤ the gap between the two references.

**Package identity:** the installed package `1bit 0.0.1 (engine 1b02c13a3792 llama.cpp 0d405c598414 hrx-system
aa5d8466f50f, built 2026-12-17T11:24:24Z)`.
- **Route:** a private `lemond` (build `f2806740`) whose catalogue had this PR's row change applied locally for the
  run, then the package's `lemonade-hrx`, then the package's HRX llama-server
  (`/opt/1bit-package/1bit/hrx/llama/bin/llama-server`, as read from `/proc`), under `GGML_HRX_STRICT=1`.
- **CPU f32 reference:** the same package `llama-server` / `llama-perplexity` run with `--device none -t 4`
  under `thermal-run.sh`.
- **File:** already on the box (kept for this check), sha256 = HF's LFS etag; no download.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden (followed: both / b1404 / CPU f32 / neither) |
|---|---|---|---|---|---|---|---|
| Qwen3-Coder-30B-A3B-Instruct-GGUF | `unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF@b17cb02dd882d5b6ab62fc777ad2995f19668350 : Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf` | `fadc3e5f8d42bf7e894a785b05082e47daee4df26680389817e2093056f088ad` | 2.6 s | 262 → 18,398 (17,697) | Paris / 391 | 88.1, 87.8, 90.8 | 16 / 2 / 1 / 1 (condition 3 below) |

**Placement under strict:** 3,033 nodes, 1 off HRX (`GET_ROWS`, by design), 0 unexplained, 2 graph splits. This
was read only from the run's own window of the `lemond` log.

**dmesg:** the amdgpu fault/timeout/reset line count is unchanged (3 → 3).

**Memory:** the ticket started with 262 MiB in use. `1bit serve` prices 18.16 GiB (weights 17.28, KV/state 0.38,
compute 0.50).

**Condition 1: golden, 64 greedy tokens per prompt.** "Full" means all 64 tokens match. "Pos N, g" is the first
divergence and its gap in nat.

| prompt | vs b1404 | vs CPU f32 | followed |
|---|---|---|---|
| What is the capital of France? | full | full | both |
| Write a Python function that returns t… | full | pos 45, 0.822 | both |
| Explain what a hash map is in two sent… | full | pos 53, 0.001 | both |
| What is 17 * 23? | pos 11, 0.263 | pos 11, 0.780 | both |
| List three prime numbers greater than… | full | pos 17, 0.281 | both |
| Translate 'good morning' into Spanish… | full | pos 5, 1.525 | b1404 |
| Write a haiku about compilers. | pos 2, 3.819 | pos 1, 2.762 | neither (condition 3) |
| What does the Unix command `grep -r` d… | pos 39, 0.110 | full | both |
| Why is the sky blue? Keep it short. | full | full | both |
| Give me a SQL query that counts rows i… | pos 36, 0.232 | pos 3, 0.246 | both |
| What is the difference between a proce… | pos 38, 0.066 | full | both |
| Name the planets of the solar system i… | pos 46, 5.565 | full | CPU f32 |
| Fix the bug: def add(a, b): return a -… | full | pos 2, 0.802 | both |
| What is the time complexity of binary… | pos 60, 0.149 | pos 44, 0.104 | both |
| Summarize the plot of Romeo and Juliet… | pos 13, 0.414 | pos 13, 0.471 | both |
| Write a bash one-liner to count lines… | pos 45, 0.568 | full | both |
| What year did the first moon landing h… | pos 41, 0.858 | pos 41, 3.294 | b1404 |
| Convert 100 degrees Fahrenheit to Cels… | full | full | both |
| What is a mixture-of-experts language… | full | full | both |
| Write a regular expression that matche… | full | full | both |

**Condition 2: distribution against the same CPU f32 base logits.** Windows: 512 tokens × 8 chunks of
wiki.test.raw; the base was recorded by the package `llama-perplexity` on the CPU.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.00563 ± 0.00033 | 0.00244 | 0.0498 | 0.326 | 96.81 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.00599 ± 0.00035 | 0.00266 | 0.0561 | 0.379 | 96.81 % |

HRX is no worse than b1404 on either number.

**Condition 3: the haiku prompt, read from one-token prefill views.** All three arms got the same prefix: the
prompt plus HRX's own greedy tokens. gap(R, t) = logp_R(R's top) − logp_R(t). The references' gap is the smaller of
its two directions.

| pos | HRX / b1404 / CPU top | HRX → b1404 | HRX → CPU | b1404 gap of CPU's top | CPU gap of b1404's top | HRX → nearest | refs gap |
|---|---|---|---|---|---|---|---|
| 0 | 3608 / 3608 / 3608 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 23507 / 23507 / 311 | 0 | 6.715 | 5.671 | 6.715 | 0 | 5.671 |
| 2 | 311 / 2293 / 198 | 0.606 | 2.903 | 2.436 | 1.504 | 0.606 | 1.504 |
| 3 | 5662 / 5662 / 5662 | 0 | 0 | 0 | 0 | 0 | 0 |

At every position, HRX's gap to its nearest reference is ≤ the references' gap to each other. The golden's
3.819 at pos 2 is b1404's *decode-time* logprob gap to the route's decode-time token. Decode and prefill
numerics differ by whole nats on this model, and only the prefill view puts the three arms at one position on
one prefix, so both figures are stated.

**Scope:** the proof exercises load, two chat answers, decode, the dual-reference golden and the distribution
check. The single-reference golden against b1404 alone stays FAIL (10/20 full, 2 prompts outside the near-tie:
the haiku and planets prompts above).

## Qwen3.6-27B-GGUF entry (2026-12-17)

This upstream row was assigned `llamacpp-hrx` by #116 and has been listed PENDING since. It is a vision row: it carries
`mmproj-F16.gguf` and the `vision` label. A direct `lemond` proof in one `box-hold gpu` ticket proves it.

**Package identity:** the installed package `1bit 0.0.1 (engine 1b02c13a3792 llama.cpp 0d405c598414 hrx-system
aa5d8466f50f, built 2026-12-17T11:24:24Z)`.
- **Route:** a private `lemond` (build `f2806740`; its catalogue already has the row on `llamacpp-hrx`), then the
  package's `lemonade-hrx`, then the package's HRX llama-server (`/opt/1bit-package/1bit/hrx/llama/bin/llama-server`,
  as read from `/proc`), under `GGML_HRX_STRICT=1`, with `--mmproj`.
- **Main GGUF:** already on the box at the repo's current `main`, copied into the proof cache; sha256 = HF's LFS
  etag. `lemond` pulled the 0.9 GB `mmproj-F16.gguf` itself (sha256 `eacf610d…`).

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen3.6-27B-GGUF | `unsloth/Qwen3.6-27B-GGUF@82d411acf4a06cfb8d9b073a5211bf410bfc29bf : Qwen3.6-27B-UD-Q4_K_XL.gguf` | `ff6941ded525b34eb159496762c29dd0ec6e71dc31b74d57e75d871a03eec259` | 6.6 s | 169 → 22,567 (16,797 + mmproj 885) | Paris / 391 | 12.2, 12.2, 12.2 | PASS 17, 0.042 |

**Placement under strict:** 3,897 nodes, 1 off HRX (`GET_ROWS`, by design), 0 unexplained, 2 graph splits. This
was read from the run's own window of the `lemond` log.

**dmesg:** the amdgpu fault/timeout/reset line count is unchanged (3 → 3).

**Memory:** GPU growth at ready is 22,398 MiB, 4,716 MiB over the model and mmproj files. `1bit serve` prices
17.30 GiB (weights 16.40, KV/state 0.40, compute 0.50), with no mmproj or image-encoder workspace. The excess is
stated as measured.

**Decode:** this is the undrafted sibling of `Qwen3.6-27B-MTP-GGUF`. Its 12.2 tok/s is plain decode.

**Scope:** the `vision` path is not claimed.
**Condition 2: distribution against the same CPU f32 base logits (2026-12-18).** Windows: 512 tokens × 8
chunks of wiki.test.raw; the base was recorded by the package `llama-perplexity` on the CPU (`--device
none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 6.4478 ± 0.35248) with the installed package `1bit 0.0.1
(engine e4957ae2666e llama.cpp e73d0230d8db hrx-system aa5d8466f50f built 2026-12-18T06:36:04Z)`.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.00231 ± 0.00017 | 0.00101 | 0.0228 | 0.269 | 97.75 ± 0.33 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.00263 ± 0.00019 | 0.00115 | 0.0239 | 0.280 | 97.70 ± 0.33 % |

HRX mean KLD is 0.002312 ± 0.000174 vs b1404 0.002629 ± 0.000188 (delta −0.000317, combined SE 0.000256
= −1.24 SE); same top-1 is 97.75 ± 0.33 % vs 97.70 ± 0.33 % (delta +0.049 %, combined SE 0.467 % = +0.10
SE). HRX is lower on mean KLD, median (0.00101 vs 0.00115), 99 % (0.0228 vs 0.0239) and max (0.269 vs
0.280) and equal on same top-1; condition 2 PASS under the 12-18 00:45 uniform bar.


## Gemma-4-12B-it-GGUF entry (2026-12-17)

This upstream vision row was switched to `llamacpp-hrx` by #116 and was listed PENDING. A direct `lemond` proof on
the installed package passes.

**Package identity:** `1bit 0.0.1 (engine 1b02c13a3792 llama.cpp 0d405c598414 hrx-system aa5d8466f50f, built
2026-12-17T11:24:24Z)`.
- **Route:** a private `lemond` (build `f2806740`; its catalogue already has this row on `llamacpp-hrx`), then the
  package's `lemonade-hrx`, then the package's HRX llama-server, as read from `/proc`. It runs under
  `GGML_HRX_STRICT=1`, with `--mmproj`.
- **Files:** downloaded at the repo's `main`. The sha256 of each file equals HF's LFS etag: mmproj
  `91f08697…`, 167 MiB.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Gemma-4-12B-it-GGUF | `unsloth/gemma-4-12b-it-GGUF@fc034cfff751157913579611efad8462ac1be606 : gemma-4-12b-it-Q4_K_M.gguf` | `0a270ec9fe6b34f4a0d33992b6135117b484ebc4766ab76b51d4ae8c457e4c42` | 2.6 s | 169 → 8,189 (6,792 + mmproj 167) | Paris / 391 | 27.4, 27.4, 27.4 | PASS 14, 0.287 (with BOS) |

**Placement under strict:** 1,973 nodes, 1 off HRX (`GET_ROWS`, by design), 0 unexplained, 3 graph splits. This
was read from the run's own window of the `lemond` log.

**dmesg:** the amdgpu fault/timeout/reset line count is unchanged (3 → 3).

**Memory:** `1bit serve` prices 8.36 GiB (weights 6.63, KV/state 1.23, compute 0.50), which covers the measured
growth of 7.83 GiB.

**Golden:** the golden ran in a second ticket on the same package and files. The first ticket's golden stalled
once: the route's `/completion` was silent for 10 min on prompt 9, with no amdgpu fault. That run used BOS-less
ids (see the BOS note). A repro on the same package (prompt 9 alone twice, then prompts 0–9 in golden order)
completed all 12 requests in about 2.7 s each. The stall is recorded here and was not reproduced.

**Scope:** the `vision` path is not claimed.

**Condition 2: distribution against the same CPU f32 base logits (2026-12-18).** Windows: 512 tokens × 8
chunks of wiki.test.raw; the base was recorded by the package `llama-perplexity` on the CPU (`--device
none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 539.4608 ± 66.13444) with the installed package
`1bit 0.0.1 (engine e4957ae2666e llama.cpp e73d0230d8db hrx-system aa5d8466f50f built 2026-12-18T06:36:04Z)`.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.24928 ± 0.01998 | 0.05102 | 4.696 | 13.346 | 81.67 ± 0.86 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.27824 ± 0.02059 | 0.05975 | 3.878 | 13.822 | 80.64 ± 0.88 % |

HRX mean KLD is 0.249278 ± 0.019979 vs b1404 0.278237 ± 0.020593 (delta −0.028959, combined SE 0.028692
= −1.01 SE); same top-1 is 81.67 ± 0.86 % vs 80.64 ± 0.88 % (delta +1.030 %, combined SE 1.225 % = +0.84
SE). HRX is lower on mean KLD, median (0.0510 vs 0.0597) and max (13.346 vs 13.822), higher on same top-1
and the 99 % tail (4.696 vs 3.878). Both headline deltas are inside 2 combined SE (KLD −1.01 SE,
same-top-1 +0.84 SE); condition 2 PASS under the 12-18 00:45 uniform bar.

## llama-perplexity KL base file: Mean PPL(base) exact from fork llama.cpp c5a5e723 (2026-12-18)

**From fork commit `c5a5e72350edd10e1013f5a35e6e0e17c832e5f5`** (llama.cpp #695, on `1bit/hrx-vulkan-patched`),
`llama-perplexity --kl-divergence` reads back a `Mean PPL(base)` equal to the base run's own `Final estimate`.
Before it, the base `.kld` file stored each row's log-probs in a 16-nat window below the row max, and a scored
token whose logit fell below the window was stored at the floor. Its base NLL then read low, `Mean PPL(base)` read
low, and `PPL(Q)/PPL(base)` read high. This happens in the normal regime too, not only at nll ≈ 10: Qwen3-1.7B
Q4_K_M reads 20.17 against a true 20.82, a phantom +3.2 %.

**Exact only when the base file was written by a binary at or after `c5a5e723`.** The fix is on the write path. A
base file written before it keeps the low PPL(base) whichever binary reads it. The file format is unchanged, so
nothing in a file says which side wrote it: record the writing binary's commit with the file.

**Mean KLD, the KLD percentiles, Δp and same-top-1 posted before `c5a5e723` are unaffected.** Control (CPU,
`-DGGML_HRX=OFF`, `-t 4`, Qwen3-1.7B Q4_K_M, `wiki.test.raw`, `-c 512 --chunks 20 -b 512`): two base files written
by `c5a5e723^1` and by `c5a5e723`, both read by the `c5a5e723` binary:

| arm, base file written by | Mean PPL(Q) | Mean PPL(base) | PPL(Q)/PPL(base) | Mean KLD | Same top-1 |
|---|---|---|---|---|---|
| Q4_K_M vs itself, before | 20.815279 | 20.172795 | 1.031849 ± 0.006993 | -0.000000 | 100.000 % |
| Q4_K_M vs itself, after | 20.815279 | 20.815265 | 1.000001 ± 0.000000 | -0.000000 | 100.000 % |
| Q3_K_M (requantized) vs Q4_K_M, before | 27.818826 | 20.172795 | 1.379027 ± 0.030061 | 0.501464 ± 0.012450 | 71.882 ± 0.630 % |
| Q3_K_M vs Q4_K_M, after | 27.818826 | 20.815265 | 1.336463 ± 0.029457 | 0.501464 ± 0.012450 | 71.882 ± 0.630 % |

The base run's own `Final estimate` is 20.8153 from both binaries. Across all 20 chunks, PPL(Q), mean KLD, Δp RMS
and same-top-1 are identical between the before and after files at the printed precision; only the
`ln(PPL(Q)/PPL(base))` column moves. The pre-fix binary reading the pre-fix file gives the same KLD and same-top-1
as well (0.501464, 71.882 %). The two base files are the same size and differ in 448,881 of 1,549,828,980 bytes.

**Rules from here:**
- Compare `PPL(Q)/PPL(base)` and `Mean ln(PPL(Q)/PPL(base))` only between runs whose base files were both written
  at or after `c5a5e723`, or both before. Never compare a ratio across that commit.
- A PPL headline taken from a base run's own `Final estimate` was never affected: that is the PPL figure the proof
  entries in this page report.
- KLD and same-top-1 numbers from before `c5a5e723` stand as posted, and stay comparable with later ones.

## Golden prompts and BOS: corrected numbers (2026-12-17)

Before 2026-12-17 16:50Z, the golden harness behind the entries in this page tokenized the rendered prompts with
`add_special=false`. A model whose tokenizer adds BOS — explicitly (`tokenizer.ggml.add_bos_token = true`) or through
llama.cpp's default for its `tokenizer.ggml.pre` / `tokenizer.ggml.model` — therefore got **no BOS** in its golden
prompts.

**What it did and did not affect:**
- The route and b1404 always got identical ids, so each comparison was like-for-like, but on degenerate input.
  For example, without BOS, Gemma-4-12B answers the France prompt with "The correct answer is **"The"**"; with
  BOS it answers "Paris".
- The load, answers and decode steps go through chat, which adds BOS, and are unaffected.
- Rows whose effective `add_bos` is false are unaffected — that includes all Qwen rows (key absent, default false).
  The vocabulary family does not decide it: 14 of the 24 affected entries below use `tokenizer.ggml.model = gpt2`
  (BPE); the explicit key or the pre-tokenizer default does.

**The fix:** the harness now lets the server add BOS when the vocab asks for it, and drops a duplicate when the
template already rendered one.

**The 24 pre-existing affected entries whose GGUFs set `tokenizer.ggml.add_bos_token = true`**, read from the
pinned GGUF header of every proof-row file on 2026-12-17 (the new `Gemma-4-12B-it-GGUF` entry is not counted here:
it was recorded after the fix). All **19 chat rows** have now been re-run with the fixed harness, and every one passes. LFM2.5-1.2B-Instruct-HRX
and Ministral-3-3B-Instruct-2512-HRX were re-run on 2026-12-17; the other 17, plus the three implicit-BOS rows
below, were re-run on 2026-12-19. The five endpoint checks do not use the 20-prompt chat golden at all.

**How the 2026-12-19 re-runs were done (golden step only):**
- **Package:** the installed package `1bit 0.0.1 (engine f02aef4e5519 llama.cpp f8c98e95ae6a hrx-system
  aa5d8466f50f, built 2026-12-19T02:00:01Z)`, child `/opt/1bit-package/1bit/hrx/llama/bin/llama-server` under
  `GGML_HRX_STRICT=1`, as read from `/proc` on every child (638 observations, all strict).
- **Route:** a private `lemond` loaded with this page's fork-main catalogue.
- **Reference:** b1404, the same as every golden here.
- **Files:** each downloaded at HF `main`, whose file sha256 equals the proof row's sha256. For the K2-Horizon
  repos only the repo revision has moved; the file is the same.
- **BOS:** where this lane still had the BOS-less result to compare (gemma-3-270m, LFM2-1.2B, Llama-3.2-1B,
  MiniCPM-V-4, MiniCPM3-4B, Gemma-3-4b, K2-MoVA), every prompt is exactly one token longer, which is the BOS.
- **Load, answers and decode** were not re-run; they never depended on BOS.
- **gemma-3-270m-it-HRX:** its BOS-less 20/20 was an artifact of the BOS-less input. With BOS it is 8/20, max gap
  0.917, still inside the 1.0-nat near-tie.

| row | proof check | golden without BOS (as first entered) | golden with fixed harness |
|---|---|---|---|
| LFM2.5-1.2B-Instruct-HRX | 20-prompt chat golden | PASS 9, 0.142 | **PASS 16, 0.152** (re-run; corrected above) |
| Ministral-3-3B-Instruct-2512-HRX | 20-prompt chat golden | PASS 12, 0.095 | **PASS 15, 0.079** (re-run; corrected above) |
| MiniCPM3-4B-HRX | 20-prompt chat golden | PASS 14, 0.208 | **PASS 14, 0.313** (re-run 12-19) |
| LFM2-1.2B-HRX | 20-prompt chat golden | PASS 13, 0.093 | **PASS 13, 0.188** (re-run 12-19) |
| Llama-3.2-1B-Instruct-HRX | 20-prompt chat golden | PASS 15, 0.07 | **PASS 15, 0.074** (re-run 12-19) |
| gemma-3-270m-it-HRX | 20-prompt chat golden | PASS 20, 0.0 | **PASS 8, 0.917** (re-run 12-19) |
| Gemma-3-4b-it-HRX | 20-prompt chat golden | PASS 17, 0.435 | **PASS 14, 0.591** (re-run 12-19) |
| MiniCPM-V-4-HRX | 20-prompt chat golden | PASS 14, 0.287 | **PASS 15, 0.1** (re-run 12-19) |
| K2-Horizon-MoVA-36B-A4B-GGUF | 20-prompt chat golden | PASS 10, 0.48 | **PASS 10, 0.346** (re-run 12-19) |
| K2-Horizon-3.7B-HRX | 20-prompt chat golden | PASS 7, 0.183 | **PASS 11, 0.211** (re-run 12-19) |
| K2-Horizon-7B-HRX | 20-prompt chat golden | PASS 9, 0.13 | **PASS 16, 0.062** (re-run 12-19) |
| MiniCPM4-8B-HRX | 20-prompt chat golden | PASS 9, 0.255 | **PASS 12, 0.09** (re-run 12-19) |
| MiniCPM4.1-8B-HRX | 20-prompt chat golden | PASS 13, 0.157 | **PASS 19, 0.157** (re-run 12-19) |
| LFM2-8B-A1B-HRX | 20-prompt chat golden | PASS 13, 0.474 | **PASS 13, 0.474** (re-run 12-19) |
| LFM2-24B-A2B-HRX | 20-prompt chat golden | PASS 11, 0.708 | **PASS 6, 0.81** (re-run 12-19) |
| Devstral-Small-2507-HRX | 20-prompt chat golden | PASS 14, 0.085 | **PASS 14, 0.145** (re-run 12-19) |
| K2-Horizon-32B-HRX | 20-prompt chat golden | PASS 18, 0.041 | **PASS 16, 0.041** (re-run 12-19) |
| Gemma-4-E2B-it-HRX | 20-prompt chat golden | PASS 14, 0.141 | **PASS 11, 0.744** (re-run 12-19) |
| Gemma-4-E4B-it-HRX | 20-prompt chat golden | PASS 13, 0.126 | **PASS 13, 0.122** (re-run 12-19) |
| nomic-embed-text-v2-moe-HRX | embedding (`/embeddings`) | n/a — endpoint check, not the 20-prompt golden | not applicable (endpoint check) |
| Laya-HRX | SystemOne (`/systemone` or `/v1/systemone`, `/classify`) | n/a — endpoint check, not the 20-prompt golden | not applicable (endpoint check) |
| Julia-1-HRX | SystemOne (`/systemone` or `/v1/systemone`, `/classify`) | n/a — endpoint check, not the 20-prompt golden | not applicable (endpoint check) |
| bge-reranker-v2-m3-HRX | reranking (`/v1/rerank`) | n/a — endpoint check, not the 20-prompt golden | not applicable (endpoint check) |
| jina-reranker-v1-tiny-en-HRX | reranking (`/v1/rerank`) | n/a — endpoint check, not the 20-prompt golden | not applicable (endpoint check) |

For a row not yet re-run, its golden column in the proof tables reads as a BOS-less comparison until its re-run
lands here.

**Four further pre-existing rows omit the key but still have effective `add_bos = true`** (llama.cpp's `add_bos`
default for the tokenizer type/pre-tokenizer; `src/llama-vocab.cpp`):

| row | effective add_bos source | golden without BOS (as first entered) | golden with fixed harness |
|---|---|---|---|
| LFM2.5-24B-A2B-HRX | `tokenizer.ggml.pre = lfm2` default | PASS 5, 0.356 | **PASS 9, 0.356** (re-run 12-19) |
| LFM2.5-8B-A1B-HRX | `tokenizer.ggml.pre = lfm2` default | PASS 11, 0.455 | **PASS 13, 0.504** (re-run 12-19) |
| Nemotron-3-Nano-30B-A3B-GGUF | `tokenizer.ggml.pre = pixtral` default | PASS 12, 0.67 | **PASS 13, 0.508** (re-run 12-19) |
| nomic-embed-text-v1-HRX | `tokenizer.ggml.model = bert` (WPM) default | n/a — endpoint check, not the 20-prompt golden | not applicable (endpoint check) |

The fixed harness asks the server tokenizer (`add_special=true`), so these three chat rows also had BOS-less goldens;
the four rows above are not part of the 24 explicit-key count.

## AMD-playbook legacy rows given their proof entries (2026-12-17)

The engine#3741 orchestrator ruled on 2026-12-17 (16:00) that the LEGACY `llamacpp-hrx` rows the AMD Strix Halo
playbooks run are proven first. Each row below is a direct `lemond` proof in one `box-hold gpu` ticket.

**Package identity:** the installed package `1bit 0.0.1 (engine 1b02c13a3792 llama.cpp 0d405c598414 hrx-system
aa5d8466f50f, built 2026-12-17T11:24:24Z)`.
- **Route:** a private `lemond` (build `f2806740`), then the package's `lemonade-hrx`, then the package's HRX
  llama-server, as read from `/proc`. It runs under `GGML_HRX_STRICT=1`.
- **Golden:** the fixed harness (BOS per the server tokenizer).
- **File:** already on the box at the repo's current `main` (sha256 = HF's LFS etag), hardlinked into the proof
  cache; no download.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507-HRX | `unsloth/Qwen3-4B-Instruct-2507-GGUF@a06e946bb6b655725eafa393f4a9745d460374c9 : Qwen3-4B-Instruct-2507-Q4_K_M.gguf` | `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597` | 1.2 s | 169 → 3,347 (2,382) | Paris / 401 | 76.0, 75.9, 74.3 | PASS 16, 0.341 |

**Placement under strict:** 1,269 nodes, 1 off HRX (`GET_ROWS`, by design), 0 unexplained, 2 graph splits.

**dmesg:** the amdgpu fault/timeout/reset line count is unchanged (3 → 3).

**Memory:** `1bit serve` prices 3.39 GiB (weights 2.33, KV/state 0.56, compute 0.50).

**`17 * 23` = 401 is the model's own answer, not the route's.** The same package llama-server on CPU f32 (`--device
none -t 4`, `thermal-run.sh`) answers the same chat request with `401`. The golden's "What is 17 * 23?" prompt
matches b1404 for all 64 tokens.

**Condition 2: distribution against the same CPU f32 base logits (2026-12-18).** Windows: 512 tokens × 8 chunks of `wiki.test.raw`; the base was recorded by the package `llama-perplexity` on the CPU (`--device none -ngl 0 -t 4`, thermal-run) — PPL 11.1472 ± 0.75954. 2-combined-SE bar (engine#3741 orchestrator 00:45): HRX passes when not worse than the b1404 reference arm by more than 2 combined SE on mean KLD and same-top-1.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.00428 ± 0.00014 | 0.00260 | 0.0256 | 0.121 | 96.62 ± 0.40 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.00515 ± 0.00028 | 0.00285 | 0.0284 | 0.440 | 96.72 ± 0.40 % |

Verdict: HRX mean KLD delta -0.00087 (combined SE 0.00032; -2.73 SE); same top-1 delta -0.098 % (combined SE 0.562 %; -0.17 SE); **PASS** under the 2-combined-SE bar.

## Rows reverted to `llamacpp` after a failing proof (2026-12-17)

`Gemma-4-12B-it-MTP-GGUF` (#116 → `llamacpp-hrx`, PENDING) **fails at load** on the installed package above. The
package llama-server exits with:

```
llama_init_from_model: context type MTP requested but model doesn't contain MTP layers
common_speculative_init_result: failed to create MTP context
```

This is three load attempts in one ticket, with no amdgpu fault. The row's draft is the **separate**
`mtp-gemma-4-12b-it.gguf` (sha256 `145db909…`). The `llamacpp-hrx` launch passes `--spec-type draft-mtp` for an
`mtp` row but, by design, no separate draft checkpoint: see `hrx_server.cpp`, "HF loading, separate draft
checkpoints … stay omitted". So the server looks for MTP layers inside the main GGUF. Gemma-4 ships its MTP head
as a separate file, so this is a launch-shape refusal, not a kernel gap. The row is moved back to `llamacpp` (its
upstream recipe) and listed in REVERTED. (Returned to `llamacpp-hrx` on 2026-12-20 after Lemonade #173 passes the
separate MTP draft checkpoint to llama-server; proof entry below.) The plain `Gemma-4-12B-it-GGUF` row above is proven.
`Gemma-4-31B-it-MTP-GGUF` has the same separate-draft shape; measured on 2026-12-19 without a pull (main GGUF
833 tensors, blocks 0-59, no `mtp`/`nextn`/`draft` tensors), it is refused and parked below.


`Inkling-2-Mini-GGUF` (also switched to `llamacpp-hrx` by #116 and listed `PENDING`) fails its direct
`lemond` proof on the installed DL=ON package of 2026-12-17 (`1bit 0.0.1`, engine `1b02c13a3792`, llama.cpp
`0d405c598414`, hrx-system aa5d8466f50f): pull http 200, **load http 500 in 3.4 s**, `lemonade-hrx` exit
134 (`ggml_abort`) under `GGML_HRX_STRICT=1`. Placement detail (`GGML_HRX_PLACEMENT_DETAIL=1`):
`48 CONT f16[256,128,8,1] claimed=0 why=no-matcher`, `48 SOFT_MAX f32[256,1,24,1] src1=f16[256,1,1,1]
src2=f32[24,1,1,1] claimed=0 why=no-matcher`, `1 GET_ROWS ... by_design=1` (97 of 12370 nodes off HRX, 194
splits). Both are HRX matcher gaps, not the model: every CONT matcher accepts only F32 (or the I32 word
image), and `common.softmax_mask_sink_rows_f32` (engine#3709) requires an F32 mask while this graph's mask
is F16; non-strict placement runs the 96 nodes on the CPU. The row is moved back to `llamacpp` and listed
in REVERTED until those two HRX paths exist (log `lemonproof/lemond-Inkling-2-Mini-GGUF.log`; BACKLOG line
for cl-qkern/cl-3741).

## Rows refused on HRX and parked (2026-12-19, engine#3741)

Two remaining PENDING rows were closed as measured refusals and parked under the engine#3741 owner decision of
2026-12-19. Both are back on upstream `llamacpp` (no `llamacpp-hrx` recipe), carry catalogue status
`refused (parked)` and the measured reason on the catalogue row (`hrx_status`/`hrx_reason`), have no proof
entry, and no longer count as PENDING against engine#3741; they return in a later release only with a new
measurement or route change.

| row | catalogue status | measured reason |
|---|---|---|
| `gpt-oss-120b-mxfp-GGUF` | refused (parked) | golden 1/20 FAIL at 1.117 nat (HRX vs b1404); the exact-F32 tie-break arm needs 435 GiB (116,829,156,672 params -> 467,316,626,688 B), above this box's 124 GiB RAM and the 150 GiB disk floor, so it cannot be run here. |
| `Gemma-4-31B-it-MTP-GGUF` | refused (parked) | launch-refused: the main GGUF (833 tensors, blocks 0-59) has no MTP tensors (`mtp`/`nextn`/`draft`) and the `llamacpp-hrx` server omits separate draft checkpoints (`mtp-gemma-4-31B-it.gguf`), so the MTP context cannot be created; measured without a pull. |

## Qwen3-Next-80B-A3B-Instruct-GGUF entry (2026-12-17)

This upstream row (`llamacpp-hrx` assigned by #116, listed PENDING since) was proven by a direct `lemond`
proof on the package of 2026-12-16 20:18Z (engine `a6c9f5e5`, llama.cpp `ba31314c12fb`, hrx-system
`aa5d8466f50f`) under one `box-hold gpu` ticket. The row is text (labels `chat`, `tool-calling`; no `mmproj`). The re-proof
ran on fork main `acf0e475b` on the llama.cpp HRX-server route; the catalogue `checkpoint` is the row proven
below.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen3-Next-80B-A3B-Instruct-GGUF | `unsloth/Qwen3-Next-80B-A3B-Instruct-GGUF@6688872b7a4e5eb8a121ceea08009530a024ba1d : Qwen3-Next-80B-A3B-Instruct-UD-Q4_K_XL.gguf` | `49e554f954afbfc9f627b8be236adf16c1e51d8e5ecaa0e65ac8ede4e2c41a56` | 7.8 s | 169 → 44,342 (43,933) | Paris / 391 | 62.2, 63.4, 63.5 | PASS 15, 0.427 |

`dmesg` amdgpu fault/timeout/reset lines: 0. GPU growth at ready is 44,173 MiB, 240 MiB over the 43,933 MiB
model file. The proof exercises load, two chat answers, decode and the 20-prompt golden against b1404; the
other 5 golden prompts are near-tie swaps (max gap 0.427 nat), none a full mismatch (`FAIL 0`).

**Condition 2: distribution against the same CPU f32 base logits (2026-12-19).** Windows: 512 tokens × 8
chunks of wiki.test.raw; the base was recorded by the package `llama-perplexity` on the CPU (`--device
none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 3.5347 ± 0.17298) on the post-clamp package `1bit 0.0.1 (engine f02aef4e5519 llama.cpp f8c98e95ae6a hrx-system aa5d8466f50f built 2026-12-19T02:00:01Z)`;
the arm logs read the base back as `Mean PPL(base) = 3.534683 ± 0.172975`, matching the base's own Final estimate at the four decimals it prints.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.006851 ± 0.000371 | 0.001527 | 0.086743 | 0.206548 | 97.206 ± 0.365 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.007607 ± 0.000444 | 0.001658 | 0.100753 | 0.318351 | 96.961 ± 0.380 % |

HRX mean KLD is 0.006851 ± 0.000371 vs b1404 0.007607 ± 0.000444 (delta -0.000756, combined SE 0.000579
= -1.31 SE); same top-1 is 97.206 ± 0.365 % vs 96.961 ± 0.380 % (delta +0.245 %, combined SE
0.527 % = +0.46 SE). HRX is lower on mean KLD, median (0.001527 vs 0.001658), 99 % (0.086743 vs 0.100753) and maximum (0.206548 vs 0.318351), higher on same top-1 (+0.245 %); condition 2 PASS under the 12-18 00:45 uniform bar.

## Pre-#116 rows given their proof entries — batch 2 (2026-12-17)

These eight further `-HRX` rows carried `llamacpp-hrx` before #116 with no proof entry (LEGACY in
`test/test_hrx_recipe_proof.py`). Each file was downloaded from its Hugging Face repo's current `main`
(sha256 = the LFS etag), then proven in one `box-hold gpu` ticket through the private `lemond` on the engine's HRX
`llama-server` (llama.cpp `ba31314c`) with `GGML_HRX_STRICT=1`, plus the 20-prompt golden against llama.cpp ROCm
`b1404`. `dmesg` amdgpu fault/timeout/reset lines were unchanged (3 → 3) across the batch.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Bonsai-1.7B-HRX | `prism-ml/Bonsai-1.7B-gguf@210a9e99f79cb184909d49595906526eb2b3dd9a : Bonsai-1.7B-Q1_0.gguf` | `3d7c6c90dd98717a203adb22d5eacd2581850e40aa5327e144b97766cae5f7e3` | 1.0 s | 169 → 1,031 (237) | Paris / 17 * 23 = 391 | 237.2, 253.3, 256.6 | PASS 14, 0.107 |
| LFM2.5-1.2B-Instruct-HRX | `LiquidAI/LFM2.5-1.2B-Instruct-GGUF@8ed288026e23958ad9dfa92d53ed773a8eee7125 : LFM2.5-1.2B-Instruct-Q4_K_M.gguf` | `b1b3de114215d9507409a662a501a631095a479a419584e8a2ded6304b19b4f5` | 0.8 s | 169 → 1,098 (697) | Paris / 391 | 215.3, 223.7, 235.5 | PASS 16, 0.152 (with BOS; see the BOS note) |
| MiniCPM-V-4.6-Thinking-HRX | `OpenBMB/MiniCPM-V-4.6-Thinking-gguf@ef64beeeb2ef60d841a8a16a258fcbcccdeebace : MiniCPM-V-4_6-Thinking-Q4_K_M.gguf` | `2d15cea059289533a4e51cff895888a2afaf8ed0c88bcc11ba590d2a45c6f174` | 1.1 s | 169 → 899 (505) | Paris / 391 | 276.0, 279.8, 276.4 | PASS 12, 0.529 |
| SmolLM3-3B-128K-HRX | `unsloth/SmolLM3-3B-128K-GGUF@3d9d3591996644952b74d2efb7b433450fd3da82 : SmolLM3-3B-128K-UD-Q4_K_XL.gguf` | `0e4e576593099b672b02ee5b516983d35db56ed29eeef5f9135633d339bf1e74` | 1.6 s | 169 → 2,512 (1,851) | Paris / 391 | 95.7, 96.6, 96.1 | PASS 17, 0.028 |
| MiniCPM3-4B-HRX | `OpenBMB/MiniCPM3-4B-GGUF@816dc79b35f92827e0d2d87aacea3567e49661a8 : minicpm3-4b-q4_k_m.gguf` | `64913247e927414ecf47fd3e9ea8e3f0c9acae293f583dfa7e24b8872e20fa4c` | 1.9 s | 169 → 5,824 (2,355) | Paris / 391 | 67.0, 67.3, 66.7 | PASS 14, 0.313 (with BOS, 12-19 re-run; BOS-less was PASS 14, 0.208; see the BOS note) |
| Phi-4-mini-instruct-HRX | `unsloth/Phi-4-mini-instruct-GGUF@78eb92a46fc37e6b524df991ed9aca9bc6aa7b80 : Phi-4-mini-instruct-Q4_K_M.gguf` | `88c00229914083cd112853aab84ed51b87bdf6b9ce42f532d8c85c7c63b1730a` | 1.7 s | 169 → 3,256 (2,376) | Paris / 391 | 75.1, 76.2, 75.8 | PASS 14, 0.275 |
| Jan-nano-128k-HRX | `Menlo/Jan-nano-128k-gguf@128a8feab200a0426abb8bd64da1a861683815fe : jan-nano-128k-Q4_K_M.gguf` | `78204c1789849875b2382fe10c73bc36e95ecffa6c45e5edc49548be9a79f367` | 1.8 s | 169 → 3,337 (2,382) | Paris / 391 | 76.7, 77.7, 77.3 | PASS 14, 0.454 |
| Ministral-3-3B-Instruct-2512-HRX | `mistralai/Ministral-3-3B-Instruct-2512-GGUF@eb599d408350ea2bb60452cb86be7c7b2fc28227 : Ministral-3-3B-Instruct-2512-Q4_K_M.gguf` | `9ed150d4367e68df0ac8e1540f6ddc65b42d0ee26378329d1ecbca60f93fc5f8` | 1.7 s | 169 → 2,844 (2,048) | Paris / 411 | 71.8, 72.1, 71.5 | PASS 15, 0.079 (with BOS; see the BOS note) |

Two further LEGACY rows were run in the same ticket but are **not** claimed proven and remain in `LEGACY`:
`Bonsai-8B-HRX` loads and answers Paris / 391, but its golden is FAIL 16/20 (two prompts first diverge at token 61
with the route token outside b1404's top-5; a prefill-view check is still needed); `Jan-v1-4B-HRX` has golden PASS
12/20 (max gap 0.24) with full matches on the capital/arithmetic prompts, but its chat response content is empty
on the route, so it does not meet the two-answer step yet. Ministral's arithmetic answer 411 is the model's own
(route matches b1404 full on the 17 * 23 golden prompt).

**Condition 2: distribution against the same CPU f32 base logits (2026-12-18).** For each of the eight batch-2 rows below, the same installed package `llama-perplexity` (`1bit 0.0.1`, engine `1b02c13a3792`, llama.cpp `0d405c598414`, `--device none -ngl 0 -t 4` under thermal-run) recorded the CPU f32 base logits; then HRX (package binary, `HRX0`, strict) and llama.cpp ROCm `b1404` (`-ngl 99`) were scored against that same base over 512 tokens × 8 chunks of `wiki.test.raw`. 2-combined-SE bar (engine#3741 orchestrator 00:45): HRX passes when not worse than the b1404 reference arm by more than 2 combined SE on mean KLD and same-top-1.

| row | base PPL | arm | mean KLD | median | 99 % | max | same top-1 | 2-SE verdict |
|---|---|---|---|---|---|---|---|---|
| Bonsai-1.7B-HRX | 23.1792 ± 1.80310 | HRX (strict) | 0.00021 ± 0.00001 | 0.00014 | 0.0013 | 0.005 | 99.46 ± 0.16 % | **PASS** (KLD -6.67 SE, top +0.97 SE) |
|  |  | b1404 ROCm | 0.00027 ± 0.00001 | 0.00019 | 0.0014 | 0.005 | 99.22 ± 0.20 % | — |
| LFM2.5-1.2B-Instruct-HRX | 20.5426 ± 1.43657 | HRX (strict) | 0.00505 ± 0.00021 | 0.00257 | 0.0459 | 0.212 | 95.98 ± 0.43 % | **PASS** (KLD -1.76 SE, top +0.62 SE) |
|  |  | b1404 ROCm | 0.00556 ± 0.00020 | 0.00307 | 0.0431 | 0.134 | 95.59 ± 0.46 % | — |
| MiniCPM-V-4.6-Thinking-HRX | 17.0158 ± 1.19281 | HRX (strict) | 0.00381 ± 0.00014 | 0.00238 | 0.0293 | 0.143 | 96.42 ± 0.41 % | **PASS** (KLD -2.28 SE, top +0.66 SE) |
|  |  | b1404 ROCm | 0.00441 ± 0.00022 | 0.00266 | 0.0323 | 0.336 | 96.03 ± 0.43 % | — |
| SmolLM3-3B-128K-HRX | 9.1951 ± 0.54143 | HRX (strict) | 0.00309 ± 0.00010 | 0.00216 | 0.0174 | 0.100 | 96.62 ± 0.40 % | **PASS** (KLD -3.96 SE, top +0.17 SE) |
|  |  | b1404 ROCm | 0.00367 ± 0.00011 | 0.00250 | 0.0235 | 0.067 | 96.52 ± 0.41 % | — |
| MiniCPM3-4B-HRX | 19.3932 ± 1.55140 | HRX (strict) | 0.01337 ± 0.00053 | 0.00742 | 0.1019 | 0.471 | 94.12 ± 0.52 % | **PASS** (KLD +0.13 SE, top -0.34 SE) |
|  |  | b1404 ROCm | 0.01328 ± 0.00049 | 0.00751 | 0.1045 | 0.344 | 94.36 ± 0.51 % | — |
| Phi-4-mini-instruct-HRX | 10.3661 ± 0.61304 | HRX (strict) | 0.00372 ± 0.00014 | 0.00243 | 0.0227 | 0.172 | 96.22 ± 0.42 % | **PASS** (KLD -3.29 SE, top +0.80 SE) |
|  |  | b1404 ROCm | 0.00437 ± 0.00014 | 0.00297 | 0.0262 | 0.144 | 95.73 ± 0.45 % | — |
| Jan-nano-128k-HRX | 11.6410 ± 0.74029 | HRX (strict) | 0.00427 ± 0.00039 | 0.00224 | 0.0294 | 0.695 | 96.77 ± 0.39 % | **PASS** (KLD -1.93 SE, top +0.18 SE) |
|  |  | b1404 ROCm | 0.00534 ± 0.00040 | 0.00274 | 0.0401 | 0.504 | 96.67 ± 0.40 % | — |
| Ministral-3-3B-Instruct-2512-HRX | 9.0371 ± 0.50815 | HRX (strict) | 0.00188 ± 0.00015 | 0.00091 | 0.0164 | 0.215 | 97.94 ± 0.31 % | **PASS** (KLD -1.10 SE, top +0.54 SE) |
|  |  | b1404 ROCm | 0.00212 ± 0.00015 | 0.00106 | 0.0189 | 0.211 | 97.70 ± 0.33 % | — |

## Qwen3-Coder-Next-GGUF entry (2026-12-17)

This upstream row (`llamacpp-hrx` assigned by #116, listed PENDING since) was proven by a direct `lemond`
proof on the installed DL=ON package of 2026-12-17: `1bit 0.0.1 (engine 1b02c13a3792 llama.cpp
0d405c598414 hrx-system aa5d8466f50f built 2026-12-17T11:24:24Z)`, llama-server `0.8.0-dev commit
0d405c5`, under one `box-hold gpu` ticket. The row is text (labels `chat`, `coding`, `tool-calling`, `hot`; no `mmproj`).
The strict placement observer (in `lemond-Qwen3-Coder-Next-GGUF.log`) reports `placement: 5145 nodes, 1 off
HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 2 graph splits, 1 inactive-branch node(s) not counted
(GET_ROWS x 1)`. The re-proof ran on fork main `d75c1eb144` on the llama.cpp HRX-server route; the
catalogue `checkpoint` is the row proven below.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen3-Coder-Next-GGUF | `unsloth/Qwen3-Coder-Next-GGUF@ce09c67b53bc8739eef83fe67b2f5d293c270632 : Qwen3-Coder-Next-MXFP4_MOE.gguf` | `bf0d98f2100bae4de7f6fda5a3b215a23fcfa241de218a449b67db7330cfe2a8` | 38.5 s | 169 → 46,053 (45,809) | Paris / 391 | 50.1, 51.0, 50.7 | PASS 14, 0.553 |

`dmesg` amdgpu fault/timeout/reset lines: 0. GPU growth at ready is 45,884 MiB, 75 MiB over the 45,809 MiB
model file. The proof exercises load, two chat answers, decode and the 20-prompt golden against b1404; the
other 6 golden prompts are near-tie swaps (max gap 0.553 nat), none a full mismatch (`FAIL 0`).

**Condition 2: distribution against the same CPU f32 base logits (2026-12-19).** Windows: 512 tokens × 8
chunks of wiki.test.raw; the base was recorded by the package `llama-perplexity` on the CPU (`--device
none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 5.1913 ± 0.31350) on the post-clamp package `1bit 0.0.1 (engine f02aef4e5519 llama.cpp f8c98e95ae6a hrx-system aa5d8466f50f built 2026-12-19T02:00:01Z)`;
the arm logs read the base back as `Mean PPL(base) = 5.191323 ± 0.313503`, the base's own Final estimate
at the four decimals it prints.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.023165 ± 0.001235 | 0.003472 | 0.250843 | 1.257890 | 94.657 ± 0.498 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.025333 ± 0.001422 | 0.003356 | 0.285320 | 1.312196 | 94.510 ± 0.504 % |

HRX mean KLD is 0.023165 ± 0.001235 vs b1404 0.025333 ± 0.001422 (delta -0.002168, combined SE 0.001883
= -1.15 SE); same top-1 is 94.657 ± 0.498 % vs 94.510 ± 0.504 % (delta +0.147 %, combined SE
0.709 % = +0.21 SE). HRX is lower on mean KLD, 99 % (0.250843 vs 0.285320) and maximum (1.257890 vs 1.312196), slightly higher on the median (0.003472 vs 0.003356), and higher on same top-1 (+0.147 %); condition 2 PASS under the 12-18 00:45 uniform bar.

## gpt-oss-120b-GGUF entry (2026-12-17)

This upstream row (`llamacpp-hrx` assigned by #116, listed PENDING since) was proven by a direct `lemond`
proof on the installed DL=ON package of 2026-12-17: `1bit 0.0.1 (engine 1b02c13a3792 llama.cpp
0d405c598414 hrx-system aa5d8466f50f built 2026-12-17T11:24:24Z)`, llama-server `0.8.0-dev commit
0d405c5`, under one `box-hold gpu` ticket. The row is text (labels `chat`, `reasoning`, `tool-calling`;
no `mmproj`). The strict placement observer (in `lemond-gpt-oss-120b-GGUF.log`) reports `placement: 2025
nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 2 graph splits, 1 inactive-branch node(s) not
counted (GET_ROWS x 1)`. The re-proof ran on fork main `7c240af242` on the llama.cpp HRX-server route; the
catalogue `checkpoint` is the row proven below. The model is a two-shard Q4_K_M split.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| gpt-oss-120b-GGUF | `unsloth/gpt-oss-120b-GGUF@ff1a82da6ad466e32284fa3d2b86694db3204789 : Q4_K_M/gpt-oss-120b-Q4_K_M-00001-of-00002.gguf` (+ `…-00002-of-00002.gguf`) | `b1d7474caa92717b8a7f75e3c1d1006eb40f3bd3591522e5a2b095f36b12757d` (shard 1), `b7cc4f7dd8dfd252900d79ab462abc0ad4bf06e4bcf0e59e491b6625bfee36e6` (shard 2) | 209.7 s | 169 → 60,069 (59,861) | Paris / 391 | 55.3, 55.9, 55.5 | PASS 7, 0.428 |

`dmesg` amdgpu fault/timeout/reset lines: 0. The two shards total 62,768,723,552 B (59,861 MiB); GPU growth
at ready is 59,900 MiB, 39 MiB over the file. The proof exercises load, two chat answers, decode and the
20-prompt golden against b1404; the other 13 golden prompts are near-tie swaps (max gap 0.428 nat), none a
full mismatch (`FAIL 0`).

**Condition 2: distribution against the same CPU f32 base logits (2026-12-18).** Windows: 512 tokens × 8
chunks of wiki.test.raw; the base was recorded by the package `llama-perplexity` on the CPU (`--device
none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 293.4175 ± 18.68344; the split model loaded from shard
`00001-of-00002`).

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.03993 ± 0.00359 | 0.00828 | 0.527 | 4.003 | 86.08 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.03681 ± 0.00311 | 0.00946 | 0.545 | 2.684 | 85.98 % |

Mean KLD delta +0.003116 (combined SE 0.004746 = 0.66 SE); same top-1 delta +0.098 % (combined SE
1.086 % = 0.09 SE). Median is lower for HRX (0.00828 vs 0.00946) and the 99 % tail slightly lower (0.527
vs 0.545); the maximum is higher for HRX (4.003 vs 2.684). Both headline deltas are inside 2 combined SE
(KLD +0.66 SE, same-top-1 +0.09 SE): condition 2 PASS under the 12-18 00:45 uniform bar.

## Muse-Glimmer-30B-GGUF entry (2026-12-17)

This upstream row (`llamacpp-hrx` assigned by #116, listed PENDING since) was proven by a direct `lemond`
proof on the installed DL=ON package of 2026-12-17: `1bit 0.0.1 (engine 1b02c13a3792 llama.cpp
0d405c598414 hrx-system aa5d8466f50f built 2026-12-17T11:24:24Z)`, llama-server `0.8.0-dev commit
0d405c5`, under one `box-hold gpu` ticket. The row is a vision + separate-dflash row: its catalogue
`checkpoints` name `main`, `draft` (`dflash-kquant.gguf`) and `mmproj`
(`mmproj-Muse-Glimmer-30B-BF16.gguf`). `lemond` pulled and hash-verified all three. The HRX launch started
the package's HRX llama-server (`/opt/1bit-package/1bit/hrx/llama/bin/llama-server`, as read from `/proc`)
under `GGML_HRX_STRICT=1` with `--mmproj`; it does not pass separate draft checkpoints (`hrx_server.cpp`),
and the row carries `dflash`, not `mtp`, so the child ran without drafting. Strict placement (in
`lemond-Muse-Glimmer-30B-GGUF.log`) reports `placement: 2172 nodes, 1 off HRX (GET_ROWS x 1), 1 by design,
0 unexplained, 2 graph splits, 1 inactive-branch node(s) not counted (GET_ROWS x 1)`. The proof ran with
private lemond `2026.53.0~2091.f2806740` (catalogue already has this row on `llamacpp-hrx`); the catalogue
`checkpoints` are the files proven below.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Muse-Glimmer-30B-GGUF | `unsloth/Muse-Glimmer-30B-GGUF@faa5b025c584459c13febfa5c59883516710ae39 : Muse-Glimmer-30B-UD-Q4_K_XL.gguf` | `82bece304887a313ece08400bc030f6066c7bff5b906b0cd40308ec8a409fd38` | 8.7 s | 169 → 20,009 (15,143 + mmproj 3,671) | Paris / 391 (105 / 58 tok, reasoning; 64-token capital call ends length with reasoning_content only) | 13.7, 13.7, 13.7 | PASS 9, 0.245 |

`dmesg` amdgpu fault/timeout/reset lines: unchanged (3 → 3). The main file is 15,878,222,368 B
(15,143 MiB); the `mmproj` is 3,849,173,728 B (3,671 MiB, sha256 `d08cdcfa0b41d8e20554b52df404ba4f7b440d0bc502a90038508b6407df8ee1`);
the draft is 1,631,205,312 B (sha256 `27d9a805fa29b943cfb6ad4843367cd4eaaaf06bd452d8cc3e00a2cd18a677bc`).
GPU growth at ready is 19,840 MiB, 1,026 MiB over the main + mmproj files. `1bit serve` prices 15.41 GiB
(weights 14.79, KV/state 0.13, compute 0.50) at ctx 4096, with no mmproj or image-encoder workspace; the
excess is stated as measured. The 64-token capital chat call returned `content` empty, `finish_reason`
length, with the reasoning in `reasoning_content`; with a 1024-token budget it returned `Paris` stop
(105 predicted tokens, reasoning 431 chars). Arithmetic returned `391` stop at both budgets (56 / 58
predicted tokens, reasoning 169 / 181 chars). The proof exercises the text path, two chat answers, plain
decode and the 20-prompt golden against b1404; the `vision` path and the separate `dflash` draft are not
claimed by this entry.

**Condition 2: distribution against the same CPU f32 base logits (2026-12-19).** Windows: 512 tokens × 8
chunks of wiki.test.raw; the base was recorded by the package `llama-perplexity` on the CPU (`--device
none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 6.6503 ± 0.36948) on the post-clamp package `1bit 0.0.1
(engine f02aef4e5519 llama.cpp f8c98e95ae6a hrx-system aa5d8466f50f built 2026-12-19T02:00:01Z)`;
the arm logs read the base back as `Mean PPL(base) = 6.650305 ± 0.369478`, matching the base's own Final
estimate to six digits. The main GGUF alone was used (the `mmproj` and the draft are not part of a text
perplexity run).

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.00236 ± 0.00018 | 0.00078 | 0.03023 | 0.18139 | 98.33 ± 0.28 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.00264 ± 0.00021 | 0.00089 | 0.03133 | 0.19905 | 98.04 ± 0.31 % |

HRX mean KLD is 0.002360 ± 0.000176 vs b1404 0.002644 ± 0.000207 (delta −0.000284, combined SE 0.000272
= −1.05 SE); same top-1 is 98.33 ± 0.28 % vs 98.04 ± 0.31 % (delta +0.294 %, combined SE 0.418 % = +0.70
SE). HRX is lower on mean KLD, median (0.0008 vs 0.0009) and 99 % (0.0302 vs 0.0313), higher on same top-1,
and lower on the maximum (0.181 vs 0.199); condition 2 PASS under the 12-18 00:45 uniform bar.

## Flint-GGUF entry (2026-12-17)

This upstream row (`llamacpp-hrx` assigned by #116, listed PENDING since) was proven by a direct `lemond`
proof on the installed DL=ON package of 2026-12-17: `1bit 0.0.1 (engine 1b02c13a3792 llama.cpp
0d405c598414 hrx-system aa5d8466f50f built 2026-12-17T11:24:24Z)`, llama-server `0.8.0-dev commit
0d405c5`, under one `box-hold gpu` ticket. The row is text (labels `chat`, `coding`, `reasoning`,
`tool-calling`; no `mmproj`). The strict placement observer (in `lemond-Flint-GGUF.log`) reports
`placement: 3576 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 2 graph splits, 1
inactive-branch node(s) not counted (GET_ROWS x 1)`. The proof ran with private lemond
`2026.53.0~2091.f2806740` (catalogue already has this row on `llamacpp-hrx`); the catalogue `checkpoint`
is the row proven below.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Flint-GGUF | `unsloth/flint-GGUF@20468edfc38ab43d6914cc88b08cbecb05d0fc62 : flint-UD-Q4_K_XL.gguf` | `63c2ecc461ca545134b670c660e76fa20f47240f8d39b6510bfd21c4dd6e072f` | 26.7 s | 169 → 24,158 (23,894) | Paris / 391 (50 / 73 tok, reasoning; 64-token arith call ends length with reasoning_content only) | 50.3, 52.5, 56.1 | PASS 9, 0.344 |

`dmesg` amdgpu fault/timeout/reset lines: unchanged (3 → 3). The model file is 25,054,688,704 B
(23,894 MiB). GPU growth at ready is 23,989 MiB, 95 MiB over the model file. `1bit serve` prices
24.01 GiB (weights 23.33, KV/state 0.18, compute 0.50) at ctx 4096. The 64-token capital chat call
returned `Paris` stop (50 predicted tokens, reasoning 179 chars); the 64-token arithmetic call returned
empty `content`, finish length, with the reasoning in `reasoning_content`. With a 1024-token budget both
returned `Paris` / `391` stop (50 / 73 predicted tokens, reasoning 179 / 273 chars). The proof exercises
load, two chat answers, decode and the 20-prompt golden against b1404; the other 11 golden prompts are
near-tie swaps (max gap 0.344 nat), none a full mismatch (`FAIL 0`).

**Condition 2: distribution against the same CPU f32 base logits (2026-12-19).** Windows: 512 tokens × 8
chunks of wiki.test.raw; the base was recorded by the package `llama-perplexity` on the CPU (`--device
none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 25.4726 ± 2.34809) on the post-clamp package `1bit 0.0.1 (engine f02aef4e5519 llama.cpp f8c98e95ae6a hrx-system aa5d8466f50f built 2026-12-19T02:00:01Z)`;
the arm logs read the base back as `Mean PPL(base) = 25.472523 ± 2.348089`, agreeing with the base's own Final estimate to six significant digits.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.070670 ± 0.011381 | 0.008185 | 1.198525 | 16.148912 | 92.843 ± 0.571 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.073247 ± 0.011607 | 0.009830 | 0.978856 | 15.962740 | 92.304 ± 0.590 % |

HRX mean KLD is 0.070670 ± 0.011381 vs b1404 0.073247 ± 0.011607 (delta -0.002577, combined SE 0.016256
= -0.16 SE); same top-1 is 92.843 ± 0.571 % vs 92.304 ± 0.590 % (delta +0.539 %, combined SE
0.821 % = +0.66 SE). HRX is lower on mean KLD and on the median (0.008185 vs 0.009830), higher on 99 % (1.198525 vs 0.978856) and on the maximum (16.148912 vs 15.962740), and higher on same top-1 (+0.539 %); condition 2 PASS under the 12-18 00:45 uniform bar.

## Gemma-4-31B-it-GGUF entry (2026-12-18)

This upstream row (`llamacpp-hrx` assigned by #116, listed PENDING since; vision row, carries
`mmproj-F16.gguf` and the `vision` label) was proven by a direct `lemond` proof on the installed DL=ON
package of 2026-12-17: `1bit 0.0.1 (engine 1b02c13a3792 llama.cpp 0d405c598414 hrx-system
aa5d8466f50f built 2026-12-17T11:24:24Z)`, llama-server `0.8.0-dev commit 0d405c5`, under one
`box-hold gpu` ticket. The strict placement observer (in `lemond-Gemma-4-31B-it-GGUF.log`) reports
`placement: 2463 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 3 graph splits, 1
inactive-branch node(s) not counted (GET_ROWS x 1)`. The re-proof ran on fork main `f9fcebfb2` on the
llama.cpp HRX-server route; the catalogue `checkpoint` is the row proven below.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Gemma-4-31B-it-GGUF | `unsloth/gemma-4-31B-it-GGUF@c1ac76e99d5513b141e8adde7288b85c3f9c32ec : gemma-4-31B-it-Q4_K_M.gguf` | `38bd64c852c4b460434cc7162fa9bdcf242faf86502581a754cb72956bb17f84` (mmproj-F16 `6edcca228213c28d3567a35d22f849eea52d8360875093851959adf5d2f270eb`) | 3.7 s | 169 → 19,507 (17,475) | Paris / 391 | 11.3, 11.3, 11.3 | PASS 19, 0.085 |

`dmesg` amdgpu fault/timeout/reset lines: 0. Model file 18,323,733,440 B (17,475 MiB) plus mmproj-F16
1,198,957,024 B (1,143 MiB); GPU growth at ready is 19,338 MiB. The proof exercises the text path (load,
two chat answers, decode, golden); the row's `vision` path (mmproj) is not claimed by this entry. Decode is
11.3 tok/s: a dense 31B model, a speed fact not a defect.

**Condition 2: distribution against the same CPU f32 base logits (2026-12-19).** Windows: 512 tokens × 8
chunks of wiki.test.raw; the base was recorded by the package `llama-perplexity` on the CPU (`--device
none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 33022.0301 ± 5680.66937) with the post-clamp package
`1bit 0.0.1 (engine f02aef4e5519 llama.cpp f8c98e95ae6a hrx-system aa5d8466f50f built 2026-12-19T02:00:01Z)`
(its llama.cpp carries `c5a5e72350`; the arm logs read the base back as `Mean PPL(base) = 33022.006498 ±
5680.664749`, matching the base's own Final estimate to six digits). The first attempt, on the pre-clamp
package `e4957ae2666e` / `e73d0230d8db`, was discarded: its writer's 16-nat floor clipped the scored token's
logit and the readback read 10536.50 vs 33022.03 (3.1×).

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.28676 ± 0.02945 | 0.01361 | 6.997 | 21.842 | 88.19 ± 0.72 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.42777 ± 0.03298 | 0.04290 | 7.979 | 19.133 | 83.04 ± 0.83 % |

HRX mean KLD is 0.286756 ± 0.029452 vs b1404 0.427771 ± 0.032975 (delta −0.141015, combined SE 0.044213
= −3.19 SE); same top-1 is 88.19 ± 0.72 % vs 83.04 ± 0.83 % (delta +5.147 %, combined SE 1.096 % = +4.70
SE). HRX is lower on mean KLD, median (0.0136 vs 0.0429) and 99 % (6.997 vs 7.979), higher on same top-1,
and higher on the maximum (21.842 vs 19.133); condition 2 PASS under the 12-18 00:45 uniform bar (the
post-clamp re-run reproduces the pre-clamp arm statistics to six digits; only the base readback changed).

## Jan-v1-4B-HRX legacy row given its proof entry (2026-12-18)

This pre-#116 `llamacpp-hrx` row (`LEGACY` in `test/test_hrx_recipe_proof.py`) was proven without a
download: the file was already on the box under `/data/dev/cl-3741/hf` at the repo's current `main`
(sha256 = Hugging Face's LFS etag), along with st-media's CPU and GPU artifacts in
`~/briefs/3741-legacy-cpu/` and `~/briefs/3741-legacy-gpu/`. The GPU proof ran through a private
`lemond` (`/data/dev/cl-3741/pkg-emb/bin/lemond`) and the engine HRX `llama-server` build `hrx18`
(llama.cpp `ba31314c`) under `GGML_HRX_STRICT=1`; golden compares the route against llama.cpp ROCm
`b1404`. CPU checks used the installed package llama-server and `b1404`.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Jan-v1-4B-HRX | `janhq/Jan-v1-4B-GGUF@a567ac3bab9d26fc0ddce96c2c21439b1ea7d115 : Jan-v1-4B-Q4_K_M.gguf` | `5c083ee3b4b4b099e26299a34b6b9c4a90839aaade6ef35554197ce35dcfd83a` | 4.1 s | 169 → 3,337 (2,382) | 1024-token `Paris` / `391` (64-token content empty; answer in `reasoning_content`) | 77.8, 78.2, 78.2 | PASS 12/20 full, max gap 0.24 |

**Always-reasoning template.** The chat template has a `<think>` block but no `enable_thinking` switch:
`/apply-template` returns the same prompt with `chat_template_kwargs {"enable_thinking": false}`, a
top-level `enable_thinking: false`, or no kwargs. With the proof's 64-token budget the route returns
`content == ""`, `finish_reason == "length"`, with the answers in `reasoning_content` (capital/arithmetic/ocean
reasoning lengths 300/256/521; the installed package llama-server on CPU does the same). With a 1024-token
budget the lemond route returns content `Paris` stop (reasoning 959 chars) and arithmetic content ending
`$\boxed{391}$` stop (reasoning 1523 chars); the direct child with 1024 tokens returns content `391` stop.
The golden's capital and `What is 17 * 23?` prompts match b1404 token for token.

**Numbers.** Model file 2,497,281,632 B (2,382 MiB); GPU growth at ready is 3,168 MiB (169 → 3,337).
`dmesg` amdgpu fault/timeout/reset lines are unchanged (3 → 3). Golden: PASS 12/20 full match, max gap
0.24 nat, `FAIL 0`. No kernel gap and no template bug: this is the model's always-on reasoning plus the
token budget, not an HRX divergence.

**Condition 2: distribution against the same CPU f32 base logits (2026-12-18).** Windows: 512 tokens × 8 chunks of `wiki.test.raw`; the base was recorded by the package `llama-perplexity` on the CPU (`--device none -ngl 0 -t 4`, thermal-run) — PPL 12.1517 ± 0.81673. 2-combined-SE bar (engine#3741 orchestrator 00:45): HRX passes when not worse than the b1404 reference arm by more than 2 combined SE on mean KLD and same-top-1.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.00425 ± 0.00024 | 0.00242 | 0.0258 | 0.313 | 96.62 ± 0.40 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.00472 ± 0.00024 | 0.00280 | 0.0317 | 0.218 | 96.28 ± 0.42 % |

Verdict: HRX mean KLD delta -0.00047 (combined SE 0.00034; -1.40 SE); same top-1 delta +0.343 % (combined SE 0.579 %; +0.59 SE); **PASS** under the 2-combined-SE bar.

## Qwen3.6-35B-A3B-GGUF entry (2026-12-18)

This upstream vision row (`llamacpp-hrx` assigned by #116, listed PENDING since; carries `mmproj-F16.gguf`
and the `vision` label; labels `chat`, `vision`, `tool-calling`, `hot`) was proven by a direct `lemond`
proof on the installed DL=ON package of 2026-12-17: `1bit 0.0.1 (engine 1b02c13a3792 llama.cpp
0d405c598414 hrx-system aa5d8466f50f built 2026-12-17T11:24:24Z)`, llama-server `0.8.0-dev commit
0d405c5`, under one `box-hold gpu` ticket. The proof ran at both the default context (`--ctx-size 4096`)
and `--ctx-size 262144`, as requested for this row (engine#3741). The strict placement observer (in the
run's `lemond.log`) reports `placement: 3879 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0 unexplained,
2 graph splits, 1 inactive-branch node(s) not counted (GET_ROWS x 1)` at both contexts. The proof ran
with private lemond `2026.53.0~2091.f2806740` (catalogue already has this row on `llamacpp-hrx`); the
catalogue `checkpoints` are the files proven below.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden (followed: both / b1404 / CPU f32 / neither) |
|---|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B-GGUF | `unsloth/Qwen3.6-35B-A3B-GGUF@a483e9e6cbd595906af30beda3187c2663a1118c : Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` | `707a55a8a4397ecde44de0c499d3e68c1ad1d240d1da65826b4949d1043f4450` (mmproj-F16 `8971ee4f331ff0a4c609374f32984b3d4e6dc086c0aa35f1d637fad1829e887f`) | 3.7 s (ctx 4096) / 3.6 s (ctx 262144) | 169 → 26,851 (21,325 + mmproj 858) at ctx 4096; 169 → 32,143 at ctx 262144 | Paris / 391 | 60.2, 60.2, 59.9 (ctx 4096); 60.4, 59.2, 59.8 (ctx 262144) | 19 / 0 / 1 / 0 (dual-reference PASS; 9 full match vs b1404) |

`dmesg` amdgpu fault/timeout/reset lines: unchanged (3 → 3). The model file is 22,360,456,160 B
(21,325 MiB); the `mmproj` is 899,283,680 B (858 MiB, sha256 `8971ee4f…`). GPU growth at ready is
26,682 MiB at ctx 4096 and 31,974 MiB at ctx 262144. `1bit serve` prices 21.46 GiB (weights 20.82,
KV/state 0.14, compute 0.50) at ctx 4096 and 26.39 GiB (weights 20.82, KV/state 5.06, compute 0.50) at
ctx 262144, with no mmproj or image-encoder workspace; the excess is stated as measured. The proof
exercises the text path (load, two chat answers, plain decode, dual-reference golden, distribution);
the row's `vision` path (mmproj) is not claimed by this entry.

**Dual-reference rule (orchestrator 11:20 / 13:45 12-17, engine#3741).** Against b1404 alone the golden
is FAIL 1/20 = 9 full matches plus one prompt outside the near-tie: `Name the planets of the solar
system in order.` first diverges at pos 17 (b1404 token id 25 vs route token id 11, gap 1.057 nat).
Against the second reference — the same engine llama-server on the CPU (f32, `--device none -ngl 0 -t 4`,
under `~/lb/thermal-run.sh`) — that prompt is a near-tie at pos 9 (gap 0.152 nat), and all 20 prompts pass
at least one reference (full / near-tie). Followed: both 19, cpu-f32 1, b1404 0, neither 0. No prompt
followed neither reference, so condition 3 is not invoked. Condition 1 PASS.

**Condition 1: golden, 64 greedy tokens per prompt (same at ctx 4096 and ctx 262144).** "Full" means all
64 tokens match. "Pos N, g" is the first divergence and its gap in nat.

| prompt | vs b1404 | vs CPU f32 | followed |
|---|---|---|---|
| What is the capital of France? Answer in | full | full | both |
| Write a Python function that returns the | pos 43, 0.035 | pos 43, 0.308 | both |
| Explain what a hash map is in two senten | full | full | both |
| What is 17 * 23? | full | pos 29, 0.065 | both |
| List three prime numbers greater than 50 | full | full | both |
| Translate 'good morning' into Spanish an | full | full | both |
| Write a haiku about compilers. | full | full | both |
| What does the Unix command `grep -r` do? | pos 33, 0.098 | pos 33, 0.124 | both |
| Why is the sky blue? Keep it short. | pos 47, 0.634 | full | both |
| Give me a SQL query that counts rows in  | full | full | both |
| What is the difference between a process | pos 19, 0.025 | pos 19, 0.019 | both |
| Name the planets of the solar system in  | pos 17, 1.057 | pos 9, 0.152 | cpu-f32 |
| Fix the bug: def add(a, b): return a - b | pos 26, 0.131 | pos 1, 0.289 | both |
| What is the time complexity of binary se | pos 30, 0.173 | pos 30, 0.195 | both |
| Summarize the plot of Romeo and Juliet i | pos 29, 0.032 | full | both |
| Write a bash one-liner to count lines in | full | full | both |
| What year did the first moon landing hap | pos 23, 0.050 | pos 23, 0.051 | both |
| Convert 100 degrees Fahrenheit to Celsiu | pos 8, 0.145 | pos 8, 0.037 | both |
| What is a mixture-of-experts language mo | pos 15, 0.234 | pos 15, 0.507 | both |
| Write a regular expression that matches  | full | full | both |

**Condition 2: distribution against the same CPU f32 base logits.** Windows: 512 tokens × 8 chunks of
wiki.test.raw; the base was recorded by the package `llama-perplexity` on the CPU (`--device none
-ngl 0 -t 4`; PPL 6.2177 ± 0.33797).

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.00596 ± 0.00044 | 0.00192 | 0.0593 | 0.635 | 96.67 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.00631 ± 0.00036 | 0.00215 | 0.0630 | 0.356 | 97.06 % |

HRX mean KLD is 0.00596 ± 0.00044 vs b1404 0.00631 ± 0.00036 (delta -0.000345, combined SE 0.000564); same top-1 is 96.67 ± 0.40 % vs 97.06 ± 0.37 % (delta -0.392 %, combined SE 0.546 %). HRX is within one standard error of b1404 on both numbers (no worse within the standard error).

**Scope:** the proof exercises load, two chat answers, plain decode, the dual-reference golden (identical
at ctx 4096 and ctx 262144) and the distribution check (512-token × 8-chunk windows above). The
single-reference golden against b1404 alone stays FAIL (9/20 full, 1 prompt outside the near-tie); the
row's `vision` path is not claimed.

## Qwen3.6-35B-A3B-MTP-GGUF entry (2026-12-18)

This upstream row (`llamacpp-hrx` assigned by #116, listed PENDING since; vision row, carries
`mmproj-F16.gguf` and the `vision` label; its GGUF carries its own MTP head, so the route child drafts with
`--spec-type draft-mtp`) was proven by a direct `lemond` proof on the installed DL=ON package of
2026-12-17: `1bit 0.0.1 (engine 1b02c13a3792 llama.cpp 0d405c598414 hrx-system aa5d8466f50f built
2026-12-17T11:24:24Z)`, llama-server `0.8.0-dev commit 0d405c5`, under one `box-hold gpu` ticket. The
strict placement observer (in `lemond-Qwen3.6-35B-A3B-MTP-GGUF.log`) reports `placement: 4149 nodes, 1 off
HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 2 graph splits, 1 inactive-branch node(s) not counted
(GET_ROWS x 1)`. The re-proof ran on fork main `79592b7da` on the llama.cpp HRX-server route; the
catalogue `checkpoint` is the row proven below.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B-MTP-GGUF | `unsloth/Qwen3.6-35B-A3B-MTP-GGUF@5bc3e238d916f48a861bac2f8a1990a0e9b7e98d : Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` | `55983c5a75a1ab969824077b3bb3de4146e82a9234072b48ad4e8f92ad3fe9f1` (mmproj-F16 `71f3cbc1f7cc0f30d09d41cfa924c0060827ebc33bf15ace7e86661e856f0160`) | 6.7 s | 169 → 22,599 (21,795) | Paris / 391 | 54.9, 66.0, 68.4 | b1404: FAIL 1 (pos 1, gap 1.531), 13 full; CPU-f32: PASS 13, 0.441; dual-ref PASS |

`dmesg` amdgpu fault/timeout/reset lines: 0. Model file 22,853,663,008 B (21,795 MiB) plus mmproj-F16
899,283,584 B (858 MiB); GPU growth at ready is 22,430 MiB. **Dual-reference golden (orchestrator 11:20
12-17): PASS.** Against b1404 alone the golden is FAIL 1/20: the prompt `What is the difference between a
process and a thread?` first diverges at pos 1 — route `' Difference'` (−0.641, its own top-1, `' Process'`
−0.761) where b1404 emits `' Process'` (−0.198; gap 1.531). Against the second reference — the same
engine llama-server on the CPU (f32, `--device none -ngl 0 -t 4`, under `~/lb/thermal-run.sh`) — the golden
is PASS 13/20 with max near-tie gap 0.441 and FAIL 0, and that same prompt is a near-tie at pos 1 (gap
0.221): the route follows the CPU-f32 arm there. Followed: both 19, cpu-f32 1, b1404 0, none 0. Logs
`lemonproof/row-reprove2-qwen3635bmtp.log`, `lemonproof/cpu-arm-qwen3635bmtp.log`.

**Condition 2: distribution against the same CPU f32 base logits.** Windows: 512 tokens × 8 chunks of
wiki.test.raw; the base was recorded by the package `llama-perplexity` on the CPU (`--device none -ngl 0
-t 4` under `~/lb/thermal-run.sh`; PPL 6.2099 ± 0.33760).

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.00608 ± 0.00037 | 0.00185 | 0.0830 | 0.239 | 96.81 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.00558 ± 0.00030 | 0.00203 | 0.0591 | 0.225 | 97.40 % |

HRX mean KLD is 0.006084 ± 0.000373 vs b1404 0.005582 ± 0.000298 (delta +0.000502, combined SE
0.000477 = 1.05 SE); same top-1 is 96.81 ± 0.39 % vs 97.40 ± 0.35 % (delta −0.588 %, combined SE 0.525 %
= 1.12 SE). Median is lower for HRX (0.00185 vs 0.00203); the 99 % tail and the maximum are slightly
higher (0.0830 vs 0.0591; 0.239 vs 0.225). Both headline deltas sit about one standard error from zero,
on the slightly worse side for HRX on this file (the base-row file #145: HRX 0.00596 ± 0.00044 vs b1404
0.00631 ± 0.00036, one SE on the better side).

The proof exercises the text path (load, two chat answers, decode, dual-reference golden, distribution
check); the row's `vision` path (mmproj) is not claimed by this entry.
## Bonsai-8B-HRX legacy row given its proof entry (2026-12-18)

This pre-#116 `llamacpp-hrx` row (`LEGACY` in `test/test_hrx_recipe_proof.py`) was proven without a
download: the file was already on the box under `/data/dev/cl-3741/hf` at the repo's current `main`
(sha256 = Hugging Face's LFS etag), with st-media's CPU and GPU artifacts in
`~/briefs/3741-legacy-cpu/` and `~/briefs/3741-legacy-gpu/`. The GPU ticket ran the private lemond on
the engine HRX `llama-server` build `hrx18` (llama.cpp `ba31314c`, `GGML_HRX_STRICT=1`) and also the
installed package's HRX child (`0d405c59`): both produce identical 64-token greedy paths. The golden
comparison is against llama.cpp ROCm `b1404`; the two token-61 divergences are settled by the
same-prefix top-20 prefill view (b1404 GPU, HRX package, HRX `hrx18`, CPU).

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Bonsai-8B-HRX | `prism-ml/Bonsai-8B-gguf@48516770dd04643643e9f9019a2a349cf26c5dbd : Bonsai-8B-Q1_0.gguf` | `284a335aa3fb2ced3b1b01fcb40b08aa783e3b70832767f0dd2e3fdfa134bd54` | 1.2 s | 169 → 2,012 (1,105) | Paris / 391 | 68.3, 71.0, 66.6 | PASS with prefill view: 16/20 full, 2 near-tie + 2 prefill-view near-tie, max gap 0.044 nat |

**Dual-reference condition 1.** Against b1404 alone `rowgolden` reports `verdict: FAIL` / `bad: 2`
(16 full matches, 2 near-ties at 0.006 / 0.014 nat, and the two token-61 divergences with `gap: None`).
Against the second reference — the same engine llama-server on the CPU in f32 (`--device none -ngl 0
-t 4`) — the CPU f32 top-1 is the route token on both prompts (323 for prompt 10, 25111 for prompt 18),
so all 20 prompts pass at least one reference. Followed counts: **18 both / 2 cpu-f32 / 0 b1404 / 0
neither**; condition 3 is not invoked. Condition 1 PASS under the dual-reference rule.

**Golden and the prefill view.** The ticket's `rowgolden` reported 16/20 full matches, 2 near-ties
(gaps 0.006 and 0.014 nat), and 2 prompts that first diverge at token 61 with the route token outside
b1404's top-5 (`gap: None`): prompt 10 `What is the difference between a process and a thread?` (ref 13,
route 323) and prompt 18 `What is a mixture-of-experts language model?` (ref 15279, route 25111). At the
shared 61-token prefix the prefill view shows:

- prompt 10: HRX top-20 top1 = 323 `-1.305`, ref 13 `-1.319`; b1404 GPU top1 = 11 `-1.310`, route 323
  `-1.328` (rank 2, **0.0181 nat** below the top), ref 13 `-1.335`; CPU top1 = 323 `-1.279`. The
  relative three-arm rule passes (`hrx_gap_to_nearest = 0` <= `refs_gap = 0.0181`). b1404 GPU itself is
  not repeatable on this Q1_0 prompt: this run picked token 11 at 61 where the original golden run picked
  13, while the route token remains in b1404's top-3.
- prompt 18: HRX top-20 top1 = 25111 `-1.154`, ref 15279 `-1.197`; b1404 GPU top1 = 25111 `-1.150` (HRX
  top equals b1404 top), ref `-1.194`; CPU top1 = 25111 `-1.144`; ref-vs-route gap **0.0433 nat**.

Both token-61 divergences are near-ties (≤0.044 nat), inside the 1.0-nat bar; no kernel gap.

**CPU check.** The template/token counts match the golden (prompt 11/19 = 23/22 tokens, Qwen3 ChatML
with an empty `<think></think>`). At the shared b1404-CPU token-61 prefix, ref-vs-route gaps are
0.018 / 0.039 nat and the package CPU top1 is the route token on both prompts.

**Condition 2: distribution against the same CPU f32 base logits.** Windows: 512 tokens × 8 chunks of
wiki.test.raw. The base was recorded by the package `llama-perplexity` on the CPU (`--device none -ngl 0
-t 4`, under `~/lb/thermal-run.sh`; PPL 13.9581 ± 0.98064). Arms in one `box-hold gpu` ticket: the
package `llama-perplexity` on HRX0 strict and the llama.cpp ROCm `b1404` control (`-ngl 99`).

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.000155 ± 0.000005 | 0.000095 | 0.001098 | 0.004006 | 99.412 ± 0.169 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.000213 ± 0.000007 | 0.000131 | 0.001184 | 0.005689 | 99.069 ± 0.213 % |

HRX mean KLD is 0.000155 ± 0.000005 vs b1404 0.000213 ± 0.000007 (delta -0.000058, combined SE
0.000009); same top-1 is 99.412 ± 0.169 % vs 99.069 ± 0.213 % (delta +0.343 %, combined SE 0.272 %).
HRX is no worse than b1404 on either number. Condition 2 PASS.

**Numbers.** Model file 1,158,654,496 B (1,105 MiB); GPU growth at ready is 1,843 MiB (169 → 2,012).
`dmesg` amdgpu fault/timeout/reset lines are unchanged (3 → 3). Golden PASS 16/20 full with the two
near-ties and two prefill-view near-ties above, `FAIL 0`.

## Ornith-1.5-35B-A3B-GGUF entry (2026-12-18)

This upstream vision row (`llamacpp-hrx` assigned by #116, listed PENDING since; carries
`mmproj-Ornith-1.5-35B-BF16.gguf` and the `vision` label; labels `chat`, `coding`, `reasoning`,
`tool-calling`, `vision`) was proven by a direct `lemond` proof on the installed DL=ON package of
2026-12-17: `1bit 0.0.1 (engine 1b02c13a3792 llama.cpp 0d405c598414 hrx-system aa5d8466f50f built
2026-12-17T11:24:24Z)`, llama-server `0.8.0-dev commit 0d405c5`, under one `box-hold gpu` ticket
(2026-12-18T05:31Z). The strict placement observer (in the run's `lemond.log`) reports `placement:
4149 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 2 graph splits, 1 inactive-branch
node(s) not counted (GET_ROWS x 1)`. The proof ran with private lemond `2026.53.0~2091.f2806740`; the
catalogue `checkpoint` is the row proven below.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Ornith-1.5-35B-A3B-GGUF | `ornith-ai/Ornith-1.5-35B-A3B-GGUF@12393612fd4f730ff5aadc23e9b8f9648aa49ceb : Ornith-1.5-35B-Q4_K_M.gguf` | `42739874cc2ccfdb8523b23fbe52e29b2a7555c8176737ca9ca0b5d59859d41f` (mmproj `mmproj-Ornith-1.5-35B-BF16.gguf` `1921a36a85aee56cd2abd27f46701802c9d85a33474792e600df6c3b282a135d`) | 117.0 s | 169 → 27,235 (20,707 + mmproj 861) | Paris / 391 | 71.9, 68.8, 66.6 | PASS 4, 0.866 |

`dmesg` amdgpu fault/timeout/reset lines: unchanged (**3 → 3**). Model file 21,713,463,040 B
(20,707 MiB) plus mmproj 902,822,240 B (861 MiB); GPU growth at ready is 27,066 MiB. `lemond` read the
GGUF's embedded MTP head and passed `--spec-type draft-mtp` to the route child (the catalogue row has no
`mtp` label; `--no-mtp` / `ONEBIT_NO_MTP=1` turns drafting off); the b1404 reference ran without it.

**Condition 1: golden, 64 greedy tokens per prompt.** Against b1404 the golden is PASS 20/20: 4 full
matches and 16 first divergences inside the near-tie bar (max gap 0.866 nat); FAIL 0. Because b1404 alone
passes every prompt, the CPU-f32 second reference of the dual-reference rule is not invoked.

**Condition 2: distribution against the same CPU f32 base logits.** Windows: 512 tokens × 8 chunks of
wiki.test.raw; the base was recorded by the package `llama-perplexity` on the CPU (`--device none
-ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 7.4846 ± 0.43770).

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.03195 ± 0.00162 | 0.01173 | 0.3150 | 1.558 | 93.33 ± 0.55 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.03306 ± 0.00153 | 0.01203 | 0.3611 | 0.994 | 91.91 ± 0.60 % |

HRX mean KLD is 0.031949 ± 0.001618 vs b1404 0.033061 ± 0.001531 (delta -0.001112, combined SE 0.002228
= 0.50 SE); same top-1 is 93.33 ± 0.55 % vs 91.91 ± 0.60 % (delta +1.421 %, combined SE 0.818 % = 1.74 SE).
HRX is better on the mean KLD and same top-1 (mean KLD 0.50 SE in HRX's favour, within one combined SE; same top-1 1.74 SE in HRX's favour; neither is worse than b1404);
median is slightly lower for HRX (0.01173 vs 0.01203), while the 99 % tail and maximum are higher (0.3150 vs
0.3611; 1.558 vs 0.994). Condition 2 PASS.

The proof exercises the text path (load, two chat answers, decode, golden, distribution check); the row's
`vision` path (mmproj) is not claimed by this entry.

## NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF entry (2026-12-18)

This upstream row was assigned `llamacpp-hrx` by #116 and reverted to `llamacpp` by #125 when its strict
load failed on the then-pin (`SSM_SCAN` f32 with K=4 rollback planes had no HRX placement: 23 `SSM_SCAN`
nodes off HRX, `ggml_abort` exit 134). Fork PR #677 (`e73d0230d8`) added the in-tree Loom `SSM_SCAN` f32
kernel (K>=1 including rollback planes) and the gap-strided state-cache copy kernel; engine PR #4625
(`1e119d5f`) pinned it, and the row is returned to `llamacpp-hrx` after this direct `lemond` re-proof.

**Package identity:** installed package `1bit 0.0.1 (engine e4957ae2666e llama.cpp e73d0230d8db
hrx-system aa5d8466f50f built 2026-12-18T06:36:04Z)`, llama-server `version: 1.1.1-dev (build 13109,
commit e73d0230d)`.
- **Route:** a private `lemond` (`2026.53.0~2091.f2806740`) whose `resources/server_models.json` copy had
  this row's recipe applied locally (`llamacpp-hrx`); it started the package's `lemonade-hrx` and the
  package's HRX llama-server (`/opt/1bit-package/1bit/hrx/llama/bin/llama-server`, recorded from `/proc`:
  `--ctx-size 4096 --device HRX0 --jinja --metrics --spec-type draft-mtp --parallel 1 -ngl 99
  --cache-reuse 256`) under `GGML_HRX_STRICT=1`.
- **File:** already on the box at the repo's current `main` (`sha256` = HF LFS etag), hardlinked; no
  download (lemond pull from the cache 200 in 20 s).
- **Catalogue:** the `checkpoint` is the row proven below.
- **Ticket:** one `box-hold gpu`.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden (followed: both / b1404 / CPU f32 / neither) |
|---|---|---|---|---|---|---|---|
| NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF | `unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF@f2d3fe3694501008786e81e5f20360cbf715496a : NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL.gguf` | `112bf957489a497c18f60bf8bd44ee1dfa05e87368b8ed7f68998a4e38f275c9` | 3.6 s | 173 → 24,978 (24,324) | Paris / 391 | 41.6, 41.5, 41.2 | PASS 13/20 full, 7 near-tie, max gap 0.572 nat; followed 20 both / 0 b1404 / 0 cpu-f32 / 0 neither |

**Strict placement:** largest graph `2305 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 2
graph splits, 1 inactive-branch node(s) not counted (GET_ROWS x 1)`; 0 unsupported HRX nodes, 0 compute
errors; `common.copy_strided_dest_f32` and `llm.ssm_scan.f32` dispatched.

**Dual-reference condition 1.** Golden vs llama.cpp ROCm `b1404` alone: PASS 13/20 full, 7 near-ties
(max gap 0.572 nat, all near-tie). Against the same-package CPU f32 llama-server (`--device none -ngl 0
-t 4`): 16/20 full, 4 near-ties (max gap 0.090 nat). Followed counts: **20 both / 0 b1404 / 0 cpu-f32 /
0 neither**; condition 3 is not invoked. Condition 1 PASS.

**Condition 2: distribution against the same CPU f32 base logits.** Windows: 512 tokens × 8 chunks of
wiki.test.raw; base recorded by the package `llama-perplexity` on the CPU (`--device none -ngl 0 -t 4`
under `~/lb/thermal-run.sh`; PPL 7.2648 ± 0.45329). HRX package (`HRX0`, strict) and b1404 ROCm
(`-ngl 99`) arms in one `box-hold gpu` ticket.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.003675 ± 0.000217 | 0.001159 | 0.037613 | 0.206026 | 97.843 ± 0.322 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.003647 ± 0.000238 | 0.001302 | 0.035002 | 0.303817 | 98.480 ± 0.271 % |

HRX mean KLD is 0.003675 ± 0.000217 vs b1404 0.003647 ± 0.000238 (delta +0.000028, combined SE
0.000322 = +0.09 SE); same top-1 is 97.843 ± 0.322 % vs 98.480 ± 0.271 % (delta -0.637 %, combined SE
0.421 % = -1.51 SE). Both are inside the 2-combined-SE bar (mean +0.09 SE, same-top -1.51 SE); Condition 2
PASS under the 2-SE bar, with the same-top difference stated as measured.

**Numbers.** Model file 25,505,724,480 B (24,324 MiB); GPU growth at ready is 24,805 MiB (173 → 24,978).
`dmesg` amdgpu fault/timeout/reset lines are unchanged (3 → 3). The row is text (`chat`, `reasoning`,
`tool-calling`, `mtp`, `hot`; no `mmproj`); drafting ran because the GGUF carries its MTP head.

## Gemma-4-26B-A4B-it-GGUF entry (2026-12-18)

This upstream row (`llamacpp-hrx` assigned by #116, listed PENDING since; vision row, carries
`mmproj-F16.gguf` and the `vision` label) was proven by a direct `lemond` proof on the installed DL=ON
package of 2026-12-17: `1bit 0.0.1 (engine 1b02c13a3792 llama.cpp 0d405c598414 hrx-system
aa5d8466f50f built 2026-12-17T11:24:24Z)`, llama-server `0.8.0-dev commit 0d405c5`, under one
`box-hold gpu` ticket (2026-12-18T02:54Z). The strict placement observer (in
`lemond-Gemma-4-26B-A4B-it-GGUF.log`) reports `placement: 2648 nodes, 1 off HRX (GET_ROWS x 1), 1 by
design, 0 unexplained, 8 graph splits, 1 inactive-branch node(s) not counted (GET_ROWS x 1)`. The
route is the package's `lemonade-hrx` (as read from `/proc`) under `GGML_HRX_STRICT=1`; `lemond`
pulled and hash-verified the main file and `mmproj-F16.gguf` (from the lane cache:
`.../snapshots/c099eb48e663fd284577b04978a94ffccb261841/mmproj-F16.gguf`). The proof ran with private
lemond `2026.50.7+1bit.6af7ff9d8ed1`; the catalogue `checkpoint` is the row proven below.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Gemma-4-26B-A4B-it-GGUF | `unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841 : gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` | `f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f` (mmproj-F16 `418a6d8723067cd712235facbbc5cba6c8fbbd413fc1292d2aace5a027d5a42f`) | 2.6 s | 169 → 16,938 (16,164) | Paris / 391 | 42.4, 42.7, 42.8 | PASS 15, 0.382 |

`dmesg` amdgpu fault/timeout/reset lines: 0. Model file 16,947,541,728 B (16,164 MiB) plus mmproj-F16
1,193,058,784 B (1,138 MiB); GPU growth at ready is 16,769 MiB (16,938 - 169), matching what `1bit serve`
prices for the text path: 17.07 GiB (weights 15.78 + KV/state 0.79 + compute 0.50 at ctx 4096).

**Condition 2: distribution against the same CPU f32 base logits — BLOCKED (the perplexity distribution is not usable for this row).**

Re-run with the sha-verified file (`sha256 f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f`
recorded in the ticket log): the package CPU f32 base reproduces bit-for-bit (base `.kld` sha256
`b1fcaf87…`, the two runs identical), and b1404 on CPU (`-dev none`) puts the same model/text in the same
regime:

| arm (512 tokens × 8 chunks wiki.test.raw) | Mean PPL | per-chunk PPL | mean KLD vs CPU base | same top-1 |
|---|---|---|---|---|
| package CPU f32 base (`--device none -ngl 0 -t 4`) | 20,827.03 | 40,380 / 17,001 / 14,554 / 15,997 / 16,282 / 13,849 / 20,951 / 20,827 | — | — |
| llama.cpp ROCm b1404 CPU control (`-dev none`) | 22,478.54 | 43,347 / 19,235 / 16,739 / 18,352 / 17,820 / 14,594 / 22,580 / 22,479 | — | — |
| HRX (package, HRX0, strict) | 22,791.37 ± 3,843.13 | 55,086 / 20,427 / 15,654 / 17,764 / 16,860 / 14,708 / 22,513 / 22,791 | 0.489248 ± 0.030193 | 77.598 ± 0.923 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 21,537.79 ± 3,622.66 | — | 0.487716 ± 0.029581 | 77.353 ± 0.927 % |

- Every arm puts this model at PPL ≈ 14,000–55,000 per chunk around 512 tokens (≈ 9–12 nats/token),
  where every other row in this catalogue scores PPL ≈ 9–23 on the same file; at `-c 64 --chunks 2` the
  package CPU gives 139,714.82 (chunks 367,326 / 139,715): the same garbage regime at every length. The
  model answers the two chat prompts correctly (`Paris`, `391`) and matches b1404 on the golden
  (PASS 15/20, max near-tie 0.382 nat, FAIL 0), so this is not a wrong vocab in the golden path — it is
  `llama-perplexity` on this row (gemma4 26B-A4B) that produces the unusable distribution, in the package
  and in b1404, CPU and GPU alike. Finding posted on engine#3741.
- The `Final estimate` (20,827.03) vs `Mean PPL(base)` (8,026.16) gap the arms report is the `.kld`
  format, not a file mismatch: the base log-probs are stored as uint16 inside a 16-nat window below the
  max (`min_logit = max(min_logit, max_logit - 16)`, `tools/perplexity/perplexity.cpp:90`); at a mean
  nll ≈ 10 nats a large share of tokens clamp at the window and the PPL read back from the file reads
  low. (Corrected 2026-12-18: this also happens in the normal regime, about 3 % on Qwen3-1.7B, and is fixed for base
  files written from fork llama.cpp `c5a5e723`; see the KL base file section. KLD and same-top-1 were not affected.)
- On this base HRX is no worse than b1404 within SE on both headline numbers (mean KLD delta +0.001532 =
  0.04 SE; same top-1 delta +0.245 % = 0.19 SE; median and 99 % lower for HRX, max higher 22.17 vs
  17.86), but the base is not a sane distribution, so that does not evidence Condition 2: **Condition 2
  is BLOCKED for this row**, not PASS.

The proof exercises the text path (load, two chat answers, decode, golden); the row's `vision` path
(mmproj) is not claimed by this entry.

## Qwen3.5-0.8B-HRX legacy row given its proof entry (2026-12-18)

This pre-#116 `llamacpp-hrx` row (`LEGACY` in `test/test_hrx_recipe_proof.py`; labels `chat`,
`tool-calling`; no `mmproj` and no `vision` label — the text path only, as the other Qwen3.5 HRX twins)
was proven by a direct `lemond` proof on the installed DL=ON package of 2026-12-17: `1bit 0.0.1 (engine
e4957ae2666e llama.cpp e73d0230d8db hrx-system aa5d8466f50f built 2026-12-18T06:36:04Z)`, llama-server
`1.1.1-dev commit e73d0230d`, under one `box-hold gpu` ticket (2026-12-18T09:32:27–09:33:00Z). The strict
placement observer (in the run's `lemond.log`) reports `placement: 1576 nodes, 1 off HRX (GET_ROWS x 1),
1 by design, 0 unexplained, 2 graph splits, 1 inactive-branch node(s) not counted (GET_ROWS x 1)` at
load (1215 nodes on the shorter answer graph). The proof ran with private lemond
`2026.53.0~2091.f2806740`; the row's `checkpoint` is the file proven below. The file was already on the
box; `lemond` pull was a 1 s hash-verified cache hit with no download (sha256 matches the HF LFS oid).

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B-HRX | `unsloth/Qwen3.5-0.8B-GGUF@6ab461498e2023f6e3c1baea90a8f0fe38ab64d0 : Qwen3.5-0.8B-UD-Q4_K_XL.gguf` | `3177ebd67afe4438374da19e690bc1b98756f7e0fea9240e1be404336156a7b5` | 1.2 s | 169 → 936 (533) | Paris / 391 | 238.2, 239.1, 248.8 | PASS 14, 0.335 |

`dmesg` amdgpu fault/timeout/reset lines: unchanged (**3 → 3**). Model file 558,772,480 B (533 MiB); GPU
growth at ready is 767 MiB. The route child is the package's own HRX llama-server
(`/opt/1bit-package/1bit/hrx/llama/bin/llama-server ... --device HRX0 -ngl 99`). The GGUF carries no MTP
head; lemond did not pass `--spec-type draft-mtp`.

**Condition 1: golden, 64 greedy tokens per prompt.** Against b1404 the golden is PASS 20/20: 14 full
matches and 6 first divergences inside the near-tie bar (max gap 0.335 nat); FAIL 0. Because b1404 alone
passes every prompt, the CPU-f32 second reference of the dual-reference rule is not invoked.

**Condition 2: distribution against the same CPU f32 base logits.** Windows: 512 tokens × 8 chunks of
wiki.test.raw; the base was recorded by the package `llama-perplexity` on the CPU (`--device none
-ngl 0 -t 4` under `~/lb/thermal-run.sh`; the `llama-perplexity` binary is identical to the installed one,
sha256 `45bd5e47204040f4f44047c63e9069fd01e5b8359e4410f7c3664024a3cbfdad`; PPL 18.5830 ± 1.26083).

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.002318 ± 0.000059 | 0.001850 | 0.011167 | 0.050627 | 97.353 ± 0.356 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.002748 ± 0.000071 | 0.002216 | 0.013118 | 0.082268 | 96.912 ± 0.383 % |

HRX mean KLD is 0.002318 ± 0.000059 vs b1404 0.002748 ± 0.000071 (delta -0.000430, combined SE 0.000092
= -4.66 SE); same top-1 is 97.353 ± 0.356 % vs 96.912 ± 0.383 % (delta +0.441 %, combined SE 0.523 % =
+0.84 SE). HRX is better than the reference arm on mean KLD, and its median, 99 % tail and maximum are
lower too; on same top-1 it is within one combined SE of b1404 and not worse. Condition 2 PASS.

The proof exercises the text path (load, two chat answers, decode, golden, distribution check); the
repository's `mmproj` files are not used and the row carries no `vision` label.

## What these rows do not claim

- **Text only.** The `llamacpp` siblings carry an `mmproj` (vision; Omni also audio). These rows carry none
  and no `vision` label: these rows start the model without a projector.
- **MTP only where the file has the head.** `Qwen3.5-4B-MTP-HRX` carries `mtp` (and `tool-calling`), the labels
  `lemond` stamps on it at pull from the GGUF; the recipe then adds `--spec-type draft-mtp`, and the entry above
  ran with it. `lemond` stamps `mtp` from the GGUF's metadata whatever the row says
  (`apply_gguf_capability_labels`, `gguf_capabilities.h`), so leaving the label off would not turn drafting off.
  AMD's `hrx-b129` download that `backend_versions.json` used to pin faults the GPU on this file's first draft decode
  (`HSA_STATUS_ERROR_MEMORY_FAULT`, compute queue reset); that is the pin's defect, and the 1bit route does
  not run that binary.
- **`suggested: false`.** No row is advertised as a pick without a measured quality ladder.

## Qwen3-0.6B-HRX proof entry (2026-12-18, engine#3741)

Legacy `llamacpp-hrx` row proven in the orchestrator's legacy order (Qwen3.5-35B-A3B skipped — no file on disk; Qwen3-1.7B-HRX not proven, see its diagnosis). One direct `lemond` proof in one `box-hold gpu` ticket (strict).

**Package identity:** installed `/opt/1bit-package/1bit` `1bit 0.0.1 (engine 1b02c13a3792 llama.cpp 0d405c598414 hrx-system aa5d8466f50f built 2026-12-17T11:24:24Z)`, private lemond `2026.53.0~2091.f2806740` (binaries via `pkg-noloom` → /opt package). Route child `/opt/1bit-package/1bit/hrx/llama/bin/llama-server` (invoked through the pkg symlink farm) `--device HRX0 --ctx-size 4096 --jinja --metrics --parallel 1 -ngl 99 --cache-reuse 256` under `GGML_HRX_STRICT=1`. File already on box (hardlinked from `/data/lemonade` cache; no download). The strict placement observer (in `/data/dev/cl-3741/lem/lemond.log`) reports `placement: 989 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 2 graph splits, 1 inactive-branch node(s) not counted (GET_ROWS x 1)`. `1bit serve: memory: need 1.29 GiB (Qwen3-0.6B-Q4_0.gguf: weights 0.36 + KV/state 0.44 + compute 0.50) at ctx 4096`.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B-HRX | `unsloth/Qwen3-0.6B-GGUF@50968a4468ef4233ed78cd7c3de230dd1d61a56b : Qwen3-0.6B-Q4_0.gguf` | `33bcc57074ec7b6eada5a90651ee546ec0c2b271002c22baf9f1b2dd1e8f75cb` | 1.3 s | 169 → 1,125 (file 382,156,480 B) | Paris / `17 * 23 = 391.` | 323.4 / 344.0 / 351.9 | PASS 15 full, max gap 0.640, 0 bad |

`dmesg` amdgpu fault/timeout/reset lines unchanged (3 → 3). Golden: 15/20 prompts full 64-token match against b1404, remaining 5 near-ties ≤0.640 nat, no full mismatch.

**Condition 2: distribution against the same CPU f32 base logits.** Windows: 512 tokens × 8 chunks of wiki.test.raw (sha256 `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`); the base was recorded by the package `llama-perplexity` on the CPU (`--device none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 23.0218 ± 1.67988; base sha256 `8bf0206df2c262c1793b284ceb15a08824dccb110be88a7badf8b228537725b1`). Arms ran in one `box-hold gpu` ticket against that read-only base.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.002287 ± 0.000051 | 0.001798 | 0.011273 | 0.022001 | 96.618 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.002492 ± 0.000056 | 0.001899 | 0.011175 | 0.027660 | 96.422 % |

HRX mean KLD is 0.002287 ± 0.000051 vs b1404 0.002492 ± 0.000056 (delta −0.000205, combined SE 0.000076 = −2.71 SE); same top-1 is 96.618 ± 0.400 % vs 96.422 ± 0.411 % (delta +0.196 %, combined SE 0.574 % = +0.34 SE). Median is 0.001798 vs 0.001899, 99 % tail 0.011273 vs 0.011175, maximum 0.022001 vs 0.027660. Under the 2-combined-SE bar (PASS when HRX is not worse than b1404 by >2 SE on mean KLD or same-top-1): **PASS** — HRX mean KLD is lower (better) by 2.71 SE and same-top-1 is statistically indistinguishable (+0.34 SE).

## Qwen3.8-27B-HRX proof entry (2026-12-18, engine#3741)

Legacy `llamacpp-hrx` row proven in the orchestrator's legacy order. One direct `lemond` proof in one `box-hold gpu` ticket (strict), text path; the GGUF carries an MTP head, so the route child ran with `--spec-type draft-mtp` (llama.cpp's MTP labels come from the GGUF metadata, while the catalogue row labels only `chat`). The row's `vision` path is not claimed (no mmproj in this proof).

**Package identity:** installed `/opt/1bit-package/1bit` `1bit 0.0.1 (engine 1b02c13a3792 llama.cpp 0d405c598414 hrx-system aa5d8466f50f built 2026-12-17T11:24:24Z)`, private lemond `2026.53.0~2091.f2806740` (binaries via `pkg-noloom` → /opt package). Route child `/opt/1bit-package/1bit/hrx/llama/bin/llama-server` (invoked through the pkg symlink farm) `--device HRX0 --ctx-size 4096 --jinja --metrics --spec-type draft-mtp --parallel 1 -ngl 99 --cache-reuse 256` under `GGML_HRX_STRICT=1`. File hardlinked from the `/data/lemonade` cache (no download). The strict placement observer (in `/data/dev/cl-3741/lem/lemond.log`) reports `placement: 4329 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 2 graph splits, 1 inactive-branch node(s) not counted (GET_ROWS x 1) (the per-step MTP decode graph reports 56 nodes, 0 unexplained)`. `1bit serve: memory: need 17.14 GiB (Qwen3.8-27B-Q4_K_M.gguf: weights 16.24 + KV/state 0.40 + compute 0.50) at ctx 4096`.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen3.8-27B-HRX | `bartowski/Qwen3.8-27B-GGUF@87410e7b9a5c21e6ca70c0c9cc5237de909fe621 : Qwen3.8-27B-Q4_K_M.gguf` | `880a52af8317974f7b4b064a6bc29ff49e188b91aa218e08eea3078b6b1cc673` | 25.7 s | 169 → 18,486 (17,442,399,968 B, 16,634 MiB) | Paris / `17 * 23 = 391.` | 23.5 / 22.8 / 22.6 | PASS 17 full, max gap 0.074, 0 bad |

`dmesg` amdgpu fault/timeout/reset lines unchanged (3 → 3). Golden: 17/20 prompts full 64-token match against b1404; the 3 remaining are near-ties with gaps 0.0148 (hash map), 0.0115 (add bug) and 0.0740 nat (bash one-liner), no full mismatch.

**Condition 2: distribution against the same CPU f32 base logits.** Windows: 512 tokens × 8 chunks of wiki.test.raw (sha256 `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`); the base was recorded by the package `llama-perplexity` on the CPU (`--device none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 6.6172 ± 0.35802; base sha256 `8d2c4c2e6730bc63c4e34c8f6c05f3cdd6d34f56ab1efcfe41d6f5f7b41d268e`). Arms ran in one `box-hold gpu` ticket against that read-only base.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.002117 ± 0.000109 | 0.000918 | 0.017869 | 0.107201 | 97.598 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.002291 ± 0.000109 | 0.001011 | 0.018605 | 0.089535 | 97.108 % |

HRX mean KLD is 0.002117 ± 0.000109 vs b1404 0.002291 ± 0.000109 (delta −0.000174, combined SE 0.000154 = −1.13 SE); same top-1 is 97.598 ± 0.339 % vs 97.108 ± 0.371 % (delta +0.490 %, combined SE 0.503 % = +0.98 SE). Median is 0.000918 vs 0.001011, 99 % tail 0.017869 vs 0.018605, maximum 0.107201 vs 0.089535. Under the 2-combined-SE bar (PASS when HRX is not worse than b1404 by >2 SE on mean KLD or same-top-1): **PASS** — HRX mean KLD is lower (better) by 1.13 SE and same-top-1 is higher by 0.98 SE.

## Qwen3-4B-HRX proof entry (2026-12-18, engine#3741)

Legacy `llamacpp-hrx` row proven in the orchestrator's legacy order (file pulled under the size+150 GB free rule: /data had 174 GB free at pull time; 2.38 GB file). One direct `lemond` proof in one `box-hold gpu` ticket (strict), text path.

**Package identity:** installed `/opt/1bit-package/1bit` `1bit 0.0.1 (engine 1b02c13a3792 llama.cpp 0d405c598414 hrx-system aa5d8466f50f built 2026-12-17T11:24:24Z)`, private lemond `2026.53.0~2091.f2806740` (binaries via `pkg-noloom` → /opt package). Route child `/opt/1bit-package/1bit/hrx/llama/bin/llama-server` (invoked through the pkg symlink farm) `--device HRX0 --ctx-size 4096 --jinja --metrics --parallel 1 -ngl 99 --cache-reuse 256` under `GGML_HRX_STRICT=1`. The strict placement observer (in `/data/dev/cl-3741/lem/lemond.log`) reports `placement: 1269 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 2 graph splits, 1 inactive-branch node(s) not counted (GET_ROWS x 1)`. `1bit serve: memory: need 3.28 GiB (Qwen3-4B-Q4_0.gguf: weights 2.21 + KV/state 0.56 + compute 0.50) at ctx 4096`.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen3-4B-HRX | `unsloth/Qwen3-4B-GGUF@22c9fc8a8c7700b76a1789366280a6a5a1ad1120 : Qwen3-4B-Q4_0.gguf` | `92f4a83cdfe691b216a949f915e47f35f0ed85b833aa03490c719160ac5cdf7a` | 1.7 s | 169 → 3,221 (2,375,773,472 B, 2,266 MiB) | Paris. / `17 * 23 = 391.` | 75.3 / 76.2 / 76.7 | PASS 14 full, max gap 0.404, 0 bad |

`dmesg` amdgpu fault/timeout/reset lines unchanged (3 → 3). Golden: 14/20 prompts full 64-token match against b1404; the 6 remaining are near-ties (max 0.404 nat, at moon-landing prompt; others 0.110, 0.042, 0.368, 0.069, 0.043), no full mismatch.

**Condition 2: distribution against the same CPU f32 base logits.** Windows: 512 tokens × 8 chunks of wiki.test.raw (sha256 `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`); the base was recorded by the package `llama-perplexity` on the CPU (`--device none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 14.9627 ± 1.14901; base sha256 `72808d90b27817c7b9584e4ed0bceeefcb49cbe520f56e87c378c91e5b71107c`). Arms ran in one `box-hold gpu` ticket against that read-only base.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.001479 ± 0.000058 | 0.000692 | 0.009441 | 0.063345 | 97.990 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.001459 ± 0.000054 | 0.000693 | 0.010251 | 0.051329 | 98.186 % |

HRX mean KLD is 0.001479 ± 0.000058 vs b1404 0.001459 ± 0.000054 (delta +0.000020, combined SE 0.000079 = +0.25 SE); same top-1 is 97.990 ± 0.311 % vs 98.186 ± 0.296 % (delta −0.196 %, combined SE 0.429 % = −0.46 SE). Median is 0.000692 vs 0.000693, 99 % tail 0.009441 vs 0.010251 (HRX lower), maximum 0.063345 vs 0.051329. Under the 2-combined-SE bar (PASS when HRX is not worse than b1404 by >2 SE on mean KLD or same-top-1): **PASS** — both headline deltas are well inside 2 SE (mean KLD +0.25 SE, same-top-1 −0.46 SE).

## Mistral-Small-3.2-24B-Instruct-2506-HRX proof entry (2026-12-18, engine#3741)

Legacy `llamacpp-hrx` row proven in the orchestrator's legacy order (file pulled under the size+150 GB free rule: /data had 190 GB free at pull time; 14.33 GB file, /data 176 GB free after). One direct `lemond` proof in one `box-hold gpu` ticket (strict), text path.

**Package identity:** installed `/opt/1bit-package/1bit` `1bit 0.0.1 (engine e4957ae2666e llama.cpp e73d0230d8db hrx-system aa5d8466f50f built 2026-12-18T06:36:04Z)`, private lemond `2026.53.0~2091.f2806740` (binaries via `pkg-noloom` → /opt package). Route child `/opt/1bit-package/1bit/hrx/llama/bin/llama-server` (invoked through the pkg symlink farm) `--device HRX0 --ctx-size 4096 --jinja --metrics --parallel 1 -ngl 99 --cache-reuse 256` under `GGML_HRX_STRICT=1`. The strict placement observer (in `/data/dev/cl-3741/lem/lemond.log`) reports `placement: 1249 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 2 graph splits, 1 inactive-branch node(s) not counted (GET_ROWS x 1)`. `1bit serve: memory: need 14.47 GiB (mistralai_Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf: weights 13.35 + KV/state 0.62 + compute 0.50) at ctx 4096`.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Mistral-Small-3.2-24B-Instruct-2506-HRX | `bartowski/mistralai_Mistral-Small-3.2-24B-Instruct-2506-GGUF@b3592d09be469bedab6be51f577824b3b6b76ba1 : mistralai_Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf` | `80f5bda68f156f12650ca03a0a2dbfae06a215ac41caa773b8631a479f82415e` | 2.4 s | 169 → 14,506 (14,333,915,264 B, 13,670 MiB) | Paris / `17 * 23 = 391.` | 15.2 / 15.2 / 15.2 | PASS 15 full, max gap 0.426, 0 bad |

`dmesg` amdgpu fault/timeout/reset lines unchanged (3 → 3). Golden: 15/20 prompts full 64-token match against b1404; the 5 remaining are near-ties (hash map 0.190, process/thread 0.050, Romeo/Juliet 0.426, bash one-liner 0.313, Fahrenheit 0.021 nat), no full mismatch.

**Condition 2: distribution against the same CPU f32 base logits.** Windows: 512 tokens × 8 chunks of wiki.test.raw (sha256 `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`); the base was recorded by the package `llama-perplexity` on the CPU (`--device none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 5.6657 ± 0.29427; base sha256 `1fd1b21db4de46b71d8d9e60324989d21cd452d020ec53144781d2d86c47937c`). Arms ran in one `box-hold gpu` ticket against that read-only base.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.005821 ± 0.000602 | 0.001889 | 0.065643 | 0.942421 | 96.275 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.009160 ± 0.000826 | 0.003244 | 0.096209 | 1.235956 | 95.294 % |

HRX mean KLD is 0.005821 ± 0.000602 vs b1404 0.009160 ± 0.000826 (delta −0.003339, combined SE 0.001022 = −3.27 SE); same top-1 is 96.275 ± 0.419 % vs 95.294 ± 0.469 % (delta +0.981 %, combined SE 0.629 % = +1.56 SE). Median is 0.001889 vs 0.003244, 99 % tail 0.065643 vs 0.096209, maximum 0.942421 vs 1.235956 (all lower for HRX). Under the 2-combined-SE bar (PASS when HRX is not worse than b1404 by >2 SE on mean KLD or same-top-1): **PASS** — HRX mean KLD is lower (better) by 3.27 SE and same-top-1 is higher by 1.56 SE.
## Llama-3.2-3B-Instruct-HRX proof entry (2026-12-18, engine#3741)

Legacy `llamacpp-hrx` row proven in the orchestrator's legacy order. One direct `lemond` proof and
Condition-2 arms in one combined `box-hold gpu` ticket with the other two small legacy rows
(2026-12-18T08:32:16–08:35:38Z, rc=0; this row 08:33:06–08:34:03Z). Text path only; the catalogue row
carries no `mmproj` and no `vision` label.

**Package identity:** installed `/opt/1bit-package/1bit` `1bit 0.0.1 (engine e4957ae2666e llama.cpp e73d0230d8db hrx-system aa5d8466f50f built 2026-12-18T06:36:04Z)`, private lemond `2026.53.0~2091.f2806740`. Route child `/opt/1bit-package/1bit/hrx/llama/bin/llama-server` `--device HRX0 --ctx-size 4096 --jinja --metrics --parallel 1 -ngl 99 --cache-reuse 256` under `GGML_HRX_STRICT=1`. File pulled from Hugging Face `main` into the proof cache; sha256 matches the HF LFS oid. The strict placement observer (in the run's `lemond.log`) reports `placement: 877 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 58 graph splits, 1 inactive-branch node(s) not counted (GET_ROWS x 1)`. `1bit serve: memory: need 2.86 GiB (Llama-3.2-3B-Instruct-UD-Q4_K_XL.gguf: weights 1.92 + KV/state 0.44 + compute 0.50) at ctx 4096`.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Llama-3.2-3B-Instruct-HRX | `unsloth/Llama-3.2-3B-Instruct-GGUF@e7d0997e49c9cb00d88b4c1a6a16aa894b0bbc31 : Llama-3.2-3B-Instruct-UD-Q4_K_XL.gguf` | `2ca38452bd9f4348251abbc3f8234ecf0ddf9b96bfcbe639d4375b2721175d0b` | 1.2 s | 169 → 2,798 (2,060,886,464 B, 1,965 MiB) | Paris. / 391 | 80.6 / 80.4 / 81.8 | PASS 15, 0.165 |

`dmesg` amdgpu fault/timeout/reset lines unchanged (3 → 3). Golden: 15/20 prompts full 64-token match against b1404; the remaining 5 are near-ties ≤0.165 nat, no full mismatch (`bad 0`). Because b1404 alone passes every prompt, the CPU-f32 second reference is not invoked.

**Condition 2: distribution against the same CPU f32 base logits.** Windows: 512 tokens × 8 chunks of wiki.test.raw (sha256 `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`); the base was recorded by the package `llama-perplexity` on the CPU (`--device none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 11.1165 ± 0.67935; base sha256 `00d691cf4aedce7e90f5db99e45e43fdc12299753119dd85a72b87b3d3059576`). Arms ran in the same `box-hold gpu` ticket against that read-only base.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.001145 ± 0.000052 | 0.000688 | 0.009031 | 0.046873 | 97.990 ± 0.311 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.001377 ± 0.000060 | 0.000830 | 0.010252 | 0.047220 | 98.137 ± 0.299 % |

HRX mean KLD is 0.001145 ± 0.000052 vs b1404 0.001377 ± 0.000060 (delta −0.000232, combined SE 0.000079 = −2.92 SE); same top-1 is 97.990 ± 0.311 % vs 98.137 ± 0.299 % (delta −0.147 %, combined SE 0.431 % = −0.34 SE). Median is 0.000688 vs 0.000830, 99 % tail 0.009031 vs 0.010252, maximum 0.046873 vs 0.047220. Under the 2-combined-SE bar (PASS when HRX is not worse than b1404 by >2 SE on mean KLD or same-top-1): **PASS** — HRX mean KLD is lower (better) by 2.92 SE and same-top-1 is statistically indistinguishable (−0.34 SE).

## Meta-Llama-3.1-8B-Instruct-HRX proof entry (2026-12-18, engine#3741)

Legacy `llamacpp-hrx` row proven in the orchestrator's legacy order. One direct `lemond` proof and
Condition-2 arms in one combined `box-hold gpu` ticket with the other two small legacy rows
(2026-12-18T08:32:16–08:35:38Z, rc=0; this row 08:34:03–08:35:38Z). Text path only; the catalogue row
carries no `mmproj` and no `vision` label.

**Package identity:** installed `/opt/1bit-package/1bit` `1bit 0.0.1 (engine e4957ae2666e llama.cpp e73d0230d8db hrx-system aa5d8466f50f built 2026-12-18T06:36:04Z)`, private lemond `2026.53.0~2091.f2806740`. Route child `/opt/1bit-package/1bit/hrx/llama/bin/llama-server` `--device HRX0 --ctx-size 4096 --jinja --metrics --parallel 1 -ngl 99 --cache-reuse 256` under `GGML_HRX_STRICT=1`. File pulled from Hugging Face `main` into the proof cache; sha256 matches the HF LFS oid. The strict placement observer (in the run's `lemond.log`) reports `placement: 1001 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 66 graph splits, 1 inactive-branch node(s) not counted (GET_ROWS x 1)`. `1bit serve: memory: need 5.58 GiB (Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf: weights 4.58 + KV/state 0.50 + compute 0.50) at ctx 4096`.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Meta-Llama-3.1-8B-Instruct-HRX | `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF@bf5b95e96dac0462e2a09145ec66cae9a3f12067 : Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` | `7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c` | 1.5 s | 169 → 5,348 (4,920,739,232 B, 4,693 MiB) | Paris. / 391 | 40.4 / 40.4 / 39.4 | PASS 13, 0.158 |

`dmesg` amdgpu fault/timeout/reset lines unchanged (3 → 3). Golden: 13/20 prompts full 64-token match against b1404; the remaining 7 are near-ties ≤0.158 nat, no full mismatch (`bad 0`). Because b1404 alone passes every prompt, the CPU-f32 second reference is not invoked.

**Condition 2: distribution against the same CPU f32 base logits.** Windows: 512 tokens × 8 chunks of wiki.test.raw (sha256 `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`); the base was recorded by the package `llama-perplexity` on the CPU (`--device none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 8.0114 ± 0.43492; base sha256 `6b989391b1d2b945a18e069a070ef1c7eb07bea3705a2b85bb6e0f96c413723f`). Arms ran in the same `box-hold gpu` ticket against that read-only base.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.001458 ± 0.000071 | 0.000883 | 0.011464 | 0.070255 | 98.088 ± 0.303 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.001737 ± 0.000078 | 0.001071 | 0.014148 | 0.061383 | 97.990 ± 0.311 % |

HRX mean KLD is 0.001458 ± 0.000071 vs b1404 0.001737 ± 0.000078 (delta −0.000279, combined SE 0.000105 = −2.65 SE); same top-1 is 98.088 ± 0.303 % vs 97.990 ± 0.311 % (delta +0.098 %, combined SE 0.434 % = +0.23 SE). Median is 0.000883 vs 0.001071, 99 % tail 0.011464 vs 0.014148, maximum 0.070255 vs 0.061383. Under the 2-combined-SE bar (PASS when HRX is not worse than b1404 by >2 SE on mean KLD or same-top-1): **PASS** — HRX mean KLD is lower (better) by 2.65 SE and same-top-1 is higher by 0.23 SE.

## Qwen3.5-2B-HRX proof entry (2026-12-18, engine#3741)

Legacy `llamacpp-hrx` row proven in the orchestrator's legacy order. One direct `lemond` proof and
Condition-2 arms in one combined `box-hold gpu` ticket with the other two small legacy rows
(2026-12-18T08:32:16–08:35:38Z, rc=0; this row 08:32:16–08:33:06Z). Text path only; the catalogue row
carries no `mmproj` and no `vision` label.

**Package identity:** installed `/opt/1bit-package/1bit` `1bit 0.0.1 (engine e4957ae2666e llama.cpp e73d0230d8db hrx-system aa5d8466f50f built 2026-12-18T06:36:04Z)`, private lemond `2026.53.0~2091.f2806740`. Route child `/opt/1bit-package/1bit/hrx/llama/bin/llama-server` `--device HRX0 --ctx-size 4096 --jinja --metrics --parallel 1 -ngl 99 --cache-reuse 256` under `GGML_HRX_STRICT=1`. File pulled from Hugging Face `main` into the proof cache; sha256 matches the HF LFS oid. The strict placement observer (in the run's `lemond.log`) reports `placement: 1576 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 2 graph splits, 1 inactive-branch node(s) not counted (GET_ROWS x 1)` at load; later graphs report `placement: 1215 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 2 graph splits, 1 inactive-branch node(s) not counted (GET_ROWS x 1)`. `1bit serve: memory: need 1.81 GiB (Qwen3.5-2B-UD-Q4_K_XL.gguf: weights 1.25 + KV/state 0.07 + compute 0.50) at ctx 4096`.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen3.5-2B-HRX | `unsloth/Qwen3.5-2B-GGUF@f6d5376be1edb4d416d56da11e5397a961aca8ae : Qwen3.5-2B-UD-Q4_K_XL.gguf` | `0af96165ea615bea39a04118d63f0b6d35908aea850ee4a51aa6151d851b8b35` | 1.3 s | 169 → 1,707 (1,339,752,704 B, 1,278 MiB) | Paris / 391 | 122.1 / 120.2 / 124.1 | PASS 14, 0.188 |

`dmesg` amdgpu fault/timeout/reset lines unchanged (3 → 3). Golden: 14/20 prompts full 64-token match against b1404; the remaining 6 are near-ties ≤0.188 nat, no full mismatch (`bad 0`). Because b1404 alone passes every prompt, the CPU-f32 second reference is not invoked.

**Condition 2: distribution against the same CPU f32 base logits.** Windows: 512 tokens × 8 chunks of wiki.test.raw (sha256 `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`); the base was recorded by the package `llama-perplexity` on the CPU (`--device none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 13.5927 ± 0.86830; base sha256 `20b7b29012929eaccd3ca7afda54438fc7c3b7def6f790b361d9d29dfed006cf`). Arms ran in the same `box-hold gpu` ticket against that read-only base.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.002478 ± 0.000064 | 0.001927 | 0.012628 | 0.067469 | 96.863 ± 0.386 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.002855 ± 0.000068 | 0.002228 | 0.013706 | 0.044911 | 96.814 ± 0.389 % |

HRX mean KLD is 0.002478 ± 0.000064 vs b1404 0.002855 ± 0.000068 (delta −0.000377, combined SE 0.000093 = −4.04 SE); same top-1 is 96.863 ± 0.386 % vs 96.814 ± 0.389 % (delta +0.049 %, combined SE 0.548 % = +0.09 SE). Median is 0.001927 vs 0.002228, 99 % tail 0.012628 vs 0.013706, maximum 0.067469 vs 0.044911. Under the 2-combined-SE bar (PASS when HRX is not worse than b1404 by >2 SE on mean KLD or same-top-1): **PASS** — HRX mean KLD is lower (better) by 4.04 SE and same-top-1 is higher by 0.09 SE.

## Qwen3-30B-A3B-Instruct-2507-HRX proof entry (2026-12-18, engine#3741)

Legacy `llamacpp-hrx` row proven in the orchestrator's legacy order (next unclaimed row; file pulled under the size+150 GB free rule when /data had 174 GiB free at pull start; 18.56 GB file). One direct `lemond` proof in one `box-hold gpu` ticket (strict), text path.

**Package identity:** installed `/opt/1bit-package/1bit` `1bit 0.0.1 (engine e4957ae2666e llama.cpp e73d0230d8db hrx-system aa5d8466f50f built 2026-12-18T06:36:04Z)`, private lemond `2026.53.0~2091.f2806740` (binaries via `pkg-noloom` → /opt package). Route child `/opt/1bit-package/1bit/hrx/llama/bin/llama-server` (invoked through the pkg symlink farm) `--device HRX0 --ctx-size 4096 --jinja --metrics --parallel 1 -ngl 99 --cache-reuse 256` under `GGML_HRX_STRICT=1`. The strict placement observer (in `/data/dev/cl-3741/lem/lemond.log`) reports `placement: 3033 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 2 graph splits, 1 inactive-branch node(s) not counted (GET_ROWS x 1)`. `1bit serve: memory: need 18.16 GiB (Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf: weights 17.28 + KV/state 0.38 + compute 0.50) at ctx 4096`.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen3-30B-A3B-Instruct-2507-HRX | `unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF@eea7b2be5805a5f151f8847ede8e5f9a9284bf77 : Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf` | `6c997b8af17debdfb01d890214400ccbab00db6acc0ba8da5de1cc906c4774d0` | 3.3 s | 169 → 18,305 (18,556,686,752 B, 17,697 MiB) | Paris / `17 * 23 = 391.` | 89.5 / 89.8 / 88.3 | PASS 16 full, max gap 0.965, 0 bad |

`dmesg` amdgpu fault/timeout/reset lines unchanged (3 → 3). Golden: 16/20 prompts full 64-token match against b1404; the 4 remaining are near-ties (primes 0.131, grep 0.053, time-complexity 0.195, bash one-liner 0.965 nat), no full mismatch.

**Condition 2: distribution against the same CPU f32 base logits.** Windows: 512 tokens × 8 chunks of wiki.test.raw (sha256 `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`); the base was recorded by the package `llama-perplexity` on the CPU (`--device none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 6.8676 ± 0.39450; base sha256 `8cdbf01a85f13faea1c97d5c8d18784ce71352dfc263b6b9b052a437da054df3`). Arms ran in one `box-hold gpu` ticket against that read-only base.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.006230 ± 0.000298 | 0.003681 | 0.036782 | 0.345250 | 95.588 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.006176 ± 0.000211 | 0.003770 | 0.037999 | 0.219007 | 95.980 % |

HRX mean KLD is 0.006230 ± 0.000298 vs b1404 0.006176 ± 0.000211 (delta +0.000054, combined SE 0.000365 = +0.15 SE); same top-1 is 95.588 ± 0.455 % vs 95.980 ± 0.435 % (delta −0.392 %, combined SE 0.630 % = −0.62 SE). Median is 0.003681 vs 0.003770, 99 % tail 0.036782 vs 0.037999 (HRX lower on both), maximum 0.345250 vs 0.219007. Under the 2-combined-SE bar (PASS when HRX is not worse than b1404 by >2 SE on mean KLD or same-top-1): **PASS** — both headline deltas are well inside 2 SE (mean KLD +0.15 SE, same-top-1 −0.62 SE).

## Qwen4-35B-A3B-GGUF entry (2026-12-18)

This upstream vision row (`llamacpp-hrx` assigned by #116, listed PENDING since; carries `mmproj-F16.gguf`
and the `vision` label; labels `chat`, `vision`, `tool-calling`, `hot`) was proven by a direct `lemond`
proof on the installed package of 2026-12-18: `1bit 0.0.1 (engine e4957ae2666e llama.cpp e73d0230d8db
hrx-system aa5d8466f50f built 2026-12-18T06:36:04Z)`, llama-server `1.1.1-dev (build 13109, commit
e73d0230d)`, under one `box-hold gpu` ticket. The row's GGUF carries its own embedded MTP head; `lemond`
started the child with `--mmproj … --spec-type draft-mtp` (MTP drafting enabled; the last ten logged
requests had acceptance 0.51–0.94, mean len 2.5–3.7), so decode is drafted. The strict placement observer
reports `placement: 5748 nodes, 6 off HRX (CONT x 4, GET_ROWS x 2), 6 by design, 0 unexplained, 10 graph
splits, 3 inactive-branch node(s) not counted (DUP x 1, GET_ROWS x 1, SET_ROWS x 1)`. The proof ran with
private lemond `2026.53.0~2091.f2806740` (catalogue already has this row on `llamacpp-hrx`); the catalogue
`checkpoints` are the files proven below. The model is a two-shard main GGUF.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden (followed: both / b1404 / CPU f32 / neither) |
|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B-GGUF | `unsloth/Qwen4-35B-A3B-GGUF@3260a77d6f04ad2a5b227b1915b6a1d148140fad : UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (+ `…-00002-of-00002.gguf`) | `df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6` (shard 1), `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` (shard 2); mmproj-F16 `3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6` | 20.5 s | 169 → 30,129 (34,561 + mmproj 858) | Paris / 391 | 32.8, 35.2, 35.7 (MTP drafted) | PASS 7/20 full, dual-reference PASS |

`dmesg` amdgpu fault/timeout/reset lines: unchanged (3 → 3). The two main shards total 36,239,364,384 B
(34,561 MiB); the `mmproj` is 899,283,200 B (858 MiB). GPU growth at ready is 29,960 MiB, 5,458 MiB under
the main + mmproj files: the load log records `h_nextn_dev_alloc: the device has no events, extracting the
h_nextn rows to host memory`, so the MTP head's h_nextn rows are in host memory; the 6 graph nodes off HRX
are by design and the strict observer reports 0 unexplained. `1bit serve` prices 34.56 GiB (weights 33.75,
KV/state 0.31, compute 0.50) at ctx 4096, with no mmproj or image-encoder workspace.

**Dual-reference rule (orchestrator 11:20 / 13:45 12-17, engine#3741).** Against b1404 alone the golden
is FAIL (7 full matches of 20; 2 prompts outside the near-tie): `What is the difference between a process
and a thread?` first diverges at pos 49 (b1404 token 8 vs route token 11, gap 1.048 nat), and `Name the
planets of the solar system in order.` at pos 0 (b1404 token 16 vs route token 760, gap 1.022 nat).
Against the second reference — the same engine llama-server on the CPU (f32, `--device none -ngl 0 -t 4`,
under `~/lb/thermal-run.sh`) — both are full matches. Followed: both 17, cpu-f32 2, b1404 1, neither 0. No
prompt followed neither reference, so condition 3 is not invoked. Condition 1 PASS.

**Condition 1: golden, 64 greedy tokens per prompt.** "Full" means all 64 tokens match. "Pos N, g" is the
first divergence and its gap in nat.

| prompt | vs b1404 | vs CPU f32 | followed |
|---|---|---|---|
| What is the capital of France? Answer in | full | full | both |
| Write a Python function that returns the | pos 8, 0.597 | pos 8, 0.645 | both |
| Explain what a hash map is in two senten | pos 23, 0.095 | pos 12, 0.170 | both |
| What is 17 * 23? | full | full | both |
| List three prime numbers greater than 50 | full | full | both |
| Translate 'good morning' into Spanish an | full | full | both |
| Write a haiku about compilers. | pos 7, 0.491 | pos 7, 0.061 | both |
| What does the Unix command `grep -r` do? | pos 39, 0.293 | full | both |
| Why is the sky blue? Keep it short. | pos 11, 0.300 | pos 13, 0.173 | both |
| Give me a SQL query that counts rows in  | pos 3, 0.327 | full | both |
| What is the difference between a process | pos 49, 1.048 | full | cpu-f32 |
| Name the planets of the solar system in  | pos 0, 1.022 | full | cpu-f32 |
| Fix the bug: def add(a, b): return a - b | full | pos 62, 0.093 | both |
| What is the time complexity of binary se | pos 8, 0.015 | pos 8, 0.190 | both |
| Summarize the plot of Romeo and Juliet i | pos 6, 0.059 | pos 6, 0.419 | both |
| Write a bash one-liner to count lines in | pos 42, 0.258 | pos 59, 0.016 | both |
| What year did the first moon landing hap | full | pos 28, 0.039 | both |
| Convert 100 degrees Fahrenheit to Celsiu | pos 43, 0.176 | pos 43, 0.210 | both |
| What is a mixture-of-experts language mo | pos 13, 0.391 | pos 13, 1.625 | b1404 |
| Write a regular expression that matches  | full | full | both |

**Condition 2: distribution against the same CPU f32 base logits.** Windows: 512 tokens × 8 chunks of
`wiki.test.raw`; the base was recorded by the package `llama-perplexity` on the CPU (`--device none
-ngl 0 -t 4`, thermal-run) — PPL 7.1275 ± 0.41580. 2-combined-SE bar (engine#3741 orchestrator 00:45):
HRX passes when not worse than the b1404 reference arm by more than 2 combined SE on mean KLD and
same-top-1.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.02645 ± 0.00152 | 0.00937 | 0.2875 | 1.642 | 93.97 ± 0.53 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.02753 ± 0.00167 | 0.00894 | 0.3169 | 1.471 | 93.33 ± 0.55 % |

HRX mean KLD is 0.02645 ± 0.00152 vs b1404 0.02753 ± 0.00167 (delta -0.001087, combined SE 0.002262;
-0.48 SE); same top-1 is 93.97 ± 0.53 % vs 93.33 ± 0.55 % (delta +0.638 %, combined SE 0.763 %; +0.84
SE). **PASS** under the 2-combined-SE bar.

**Scope:** the proof exercises load, two chat answers, MTP-drafted decode, the dual-reference golden and
the distribution check. The b1404 reference ran undrafted; greedy drafting is lossless, so the 64-token
goldens compare like for like. The row's `vision` path is not claimed by this entry.

## Qwen3-1.7B-HRX proof entry (2026-12-18, engine#3741)

Legacy `llamacpp-hrx` row proven under the exact-F32 tie-break for quantized-weight rows (engine#3741 ruling of 2026-12-18 05:45, `docs/dev/hrx-catalog-proofs.md` section "Quantized-weight rows: the exact-F32 tie-break"). One direct `lemond` proof in one `box-hold gpu` ticket (strict), text path; the first golden check FAILED against b1404 on prompt 15, and the tie-break PASSED at the failing position with all three columns printed below.

**Package identity:** rowticket on installed `/opt/1bit-package/1bit` `1bit 0.0.1 (engine 1b02c13a3792 llama.cpp 0d405c598414 hrx-system aa5d8466f50f built 2026-12-17T11:24:24Z)`, private lemond `2026.53.0~2091.f2806740`; tie-break route top on the new installed package `1bit 0.0.1 (engine e4957ae2666e llama.cpp e73d0230d8db hrx-system aa5d8466f50f built 2026-12-18T06:36:04Z)` (the same route log-probs, cl-qkern finding and #158 first report). Route child `/opt/1bit-package/1bit/hrx/llama/bin/llama-server` `--device HRX0 --ctx-size 4096 --jinja --metrics --parallel 1 -ngl 99 --cache-reuse 256` under `GGML_HRX_STRICT=1`. The strict placement observer (in `/data/dev/cl-3741/lem/lemond.log`) reports `placement: 989 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 2 graph splits, 1 inactive-branch node(s) not counted (GET_ROWS x 1)`. `1bit serve: memory: need 1.92 GiB (Qwen3-1.7B-Q4_0.gguf: weights 0.98 + KV/state 0.44 + compute 0.50) at ctx 4096`.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B-HRX | `unsloth/Qwen3-1.7B-GGUF@d7f544eead698dbd1f15126ef60b45a1e1933222 : Qwen3-1.7B-Q4_0.gguf` | `c876f159707a4e4f70e045106c69db15bfc935a4981706fd4f65c6e7ea1e81c5` | 1.1 s | 169 → 1,802 (1,056,782,912 B, 1,008 MiB) | Paris. / `17 * 23 = 391` | 149.9 / 153.6 / 150.4 | FAIL 11 full, max gap 1.307, 1 bad (tie-break PASS below) |

`dmesg` amdgpu fault/timeout/reset lines unchanged (3 → 3). First check FAIL: 11/20 prompts full 64-token match against b1404; 8 near-ties ≤0.345 nat; prompt 15 (`Write a bash one-liner to count lines in all .py files.`) diverges at generated position 43 — route token `16448` (` .`+newline) where b1404 emits `28` (`=`), gap 1.307 nat > 1.0.

**Exact-F32 tie-break (the first check failed).** The same Q4_0 file dequantized to F32 (`llama-quantize --allow-requantize <row Q4_0> <F32> F32 4` under `~/lb/thermal-run.sh`; F32 file 6,888,251,968 B, sha256 `5c729442be1fad7165e5ede26218be97e4450b3031ac8cb6a29e1c25770855ee`) run on the CPU is the exact value of the quantized model. `test/hrx_golden_tiebreak.py exact POSITIONS.json --server <package llama-server> --gguf <F32>` (CPU-only, `--device none -ngl 0 -t 4`, outside tickets under `~/lb/thermal-run.sh`) filled the exact column; `test/hrx_golden_tiebreak.py check POSITIONS.json` exits 0 and prints all three distributions per failing position:

```
row Qwen3-1.7B-HRX: exact-F32 tie-break, threshold 1.0 nat, exact file Qwen3-1.7B-Q4_0-f32.gguf
position 43, prompt 'Write a bash one-liner to count lines in': route token 16448, base token 28
  HRX       : 16448 -0.971 | 28 -1.176 | 659 -1.366 | 198 -4.069 | 1131 -4.482
  cpu-f32   : 28 -0.339 | 16448 -2.005 | 659 -2.270 | 198 -4.138 | 1131 -4.683
  exact F32 : 16448 -0.972 | 28 -1.173 | 659 -1.365 | 198 -4.107 | 1131 -4.496
  first check: FAIL (base gap 1.666 nat); exact gap: 0.000 nat -> PASS
verdict: PASS (1 failing position)
```

HRX agrees with the exact F32 value to 0.001–0.04 nat on all five tokens at position 43; the route token is the exact top token (gap 0.000 nat ≤ 1.0), and the CPU base is 1.666 nat below the route token at the same prefix. Evidence `/data/dev/st-wholebox/q17b-diag/tiebreak/{POSITIONS.json,check.log,exact.log,route_top.json}`, `/data/dev/st-wholebox/q17b-diag/cpu15.json`, `/data/dev/cl-qkern/q/out-q17n/truth.json`. Rule and first report: `docs/dev/hrx-catalog-proofs.md` section "Quantized-weight rows: the exact-F32 tie-break".

**Condition 2: distribution against the same CPU f32 base logits.** Windows: 512 tokens × 8 chunks of wiki.test.raw (sha256 `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`); the base was recorded by the package `llama-perplexity` on the CPU (`--device none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL 19.1265 ± 1.57844; base sha256 `1b6f3c35f5863851285e6f14f1b55e84ed16f1e151700123cad6a48bbb10c241`). Arms ran in one `box-hold gpu` ticket against that read-only base.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.003363 ± 0.000213 | 0.001883 | 0.020761 | 0.372077 | 97.451 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.003874 ± 0.000364 | 0.002049 | 0.022871 | 0.655075 | 97.206 % |

HRX mean KLD is 0.003363 ± 0.000213 vs b1404 0.003874 ± 0.000364 (delta −0.000511, combined SE 0.000422 = −1.21 SE); same top-1 is 97.451 ± 0.349 % vs 97.206 ± 0.365 % (delta +0.245 %, combined SE 0.505 % = +0.49 SE). Median is 0.001883 vs 0.002049, 99 % tail 0.020761 vs 0.022871, maximum 0.372077 vs 0.655075 (all lower for HRX). Under the 2-combined-SE bar (PASS when HRX is not worse than b1404 by >2 SE on mean KLD or same-top-1): **PASS** — HRX mean KLD is lower (better) by 1.21 SE and same-top-1 is higher by 0.49 SE.

## Qwen3.5-35B-A3B-HRX proof entry (2026-12-18, engine#3741)

Legacy `llamacpp-hrx` row proven in the orchestrator's legacy order (the last pre-#116 `llamacpp-hrx`
row; file pulled under the size+150 GB free rule when `/data` had 189 GiB free at pull start; 22.85 GB
file). One direct `lemond` proof in one `box-hold gpu` ticket (strict), text path. The catalogue row
carries labels `chat`, `tool-calling`, `mtp`; no `mmproj` and no `vision` label. The checkpoint is
`unsloth/Qwen3.5-35B-A3B-MTP-GGUF@63af8373893a7a73c6dfcb84cb63d815981da5e0 : Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf`
(22,853,662,880 B = 21,795 MiB, sha256 `26445264c88d8bd4bf465763962b222cc8f816f9abe3717421f916ec4661fa9e`,
matches the HF LFS oid). The GGUF carries an embedded MTP head; `lemond` passed `--spec-type draft-mtp`
to the route child. `lemond` pull took 11 s and verified the cached file.

**Package identity:** installed `/opt/1bit-package/1bit` `1bit 0.0.1 (engine e4957ae2666e llama.cpp e73d0230d8db hrx-system aa5d8466f50f built 2026-12-18T06:36:04Z)`, llama-server `1.1.1-dev (build 13109, commit e73d0230d)`, private lemond `2026.53.0~2091.f2806740` (binaries via `pkg-noloom` → /opt package). Route child `/opt/1bit-package/1bit/hrx/llama/bin/llama-server -m <checkpoint> --ctx-size 4096 --device HRX0 --jinja --metrics --spec-type draft-mtp --parallel 1 -ngl 99 --cache-reuse 256` under `GGML_HRX_STRICT=1`. The strict placement observer (in the run's `lemond.log`) reports at load `placement: 4149 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 2 graph splits, 1 inactive-branch node(s) not counted (GET_ROWS x 1)`; later decode graphs report `placement: 92 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 2 graph splits, 0 inactive-branch node(s) not counted (none)`. `1bit serve: memory: need 21.92 GiB (Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf: weights 21.28 + KV/state 0.14 + compute 0.50) at ctx 4096`.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen3.5-35B-A3B-HRX | `unsloth/Qwen3.5-35B-A3B-MTP-GGUF@63af8373893a7a73c6dfcb84cb63d815981da5e0 : Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf` | `26445264c88d8bd4bf465763962b222cc8f816f9abe3717421f916ec4661fa9e` | 3.5 s | 169 → 22,599 (22,853,662,880 B, 21,795 MiB) | Paris / 391 | 46.6 / 54.4 / 56.5 | PASS 11, 0.344 |

`dmesg` amdgpu fault/timeout/reset lines unchanged (**3 → 3**). The route child is the package's own HRX
llama-server. Golden against b1404: 11/20 prompts full 64-token match; the remaining 9 are near-ties
≤0.344 nat, no full mismatch (`bad 0`). The CPU-f32 second reference (same package `llama-server` with
`--device none -ngl 0 -t 4` under `~/lb/thermal-run.sh`) also passes every prompt: 10/20 full matches
and 10 near-ties ≤0.287 nat, `bad 0`. Dual-reference `followed`: **both 20 / b1404 0 / cpu-f32 0 /
neither 0**.

**Condition 2: distribution against the same CPU f32 base logits.** Windows: 512 tokens × 8 chunks of
wiki.test.raw (sha256 `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`); the base was
recorded by the package `llama-perplexity` on the CPU (`--device none -ngl 0 -t 4` under
`~/lb/thermal-run.sh`; binary sha256 `45bd5e47204040f4f44047c63e9069fd01e5b8359e4410f7c3664024a3cbfdad`;
PPL 6.1476 ± 0.32771; base sha256 `9e370e2d0509baca2c57dc8546b449c3eb619e507c74eec4d84fd57451e9614c`).
Arms ran in the same `box-hold gpu` ticket against that read-only base.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.004726 ± 0.000390 | 0.001675 | 0.045919 | 0.599756 | 97.647 ± 0.336 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.005038 ± 0.000459 | 0.001845 | 0.050075 | 0.590441 | 97.451 ± 0.349 % |

HRX mean KLD is 0.004726 ± 0.000390 vs b1404 0.005038 ± 0.000459 (delta −0.000312, combined SE
0.000602 = −0.52 SE); same top-1 is 97.647 ± 0.336 % vs 97.451 ± 0.349 % (delta +0.196 %, combined SE
0.484 % = +0.41 SE). Median is 0.001675 vs 0.001845 and 99 % tail 0.045919 vs 0.050075 (both lower for
HRX); maximum is 0.599756 vs 0.590441 (HRX +0.009315 higher). Under the 2-combined-SE bar (PASS when
HRX is not worse than b1404 by >2 SE on mean KLD or same-top-1): **PASS** — HRX mean KLD is lower
(better) by 0.52 SE and same-top-1 is higher by 0.41 SE; both headlines are within one combined SE of
b1404.

The proof exercises the text path (load, two chat answers, decode, golden, distribution check); the
repository's `mmproj` files are not used and the row carries no `vision` label.

## Qwen3-VL-8B-Instruct-GGUF proof entry (2026-12-18, engine#3741)

Reverted row returned in the orchestrator's reverted-row order. It was reverted only because its file
sha256 (`67d1659b…`) matched a `config/loom-routes.json` entry, so `1bit serve` chose the Loom card and
`lemonade-hrx` exited 5 at load; `--no-loom` (engine #4623) is in the installed package. One direct
`lemond` proof in one `box-hold gpu` ticket (strict), text path. The row carries `mmproj-Qwen3VL-8B-Instruct-F16.gguf`
and the `vision` label; the route child loaded the mmproj, but this entry claims the text path only (the
vision path is not claimed; the load log warns that the mmproj graph uses unsupported operators by the backend).

**Package identity:** installed `/opt/1bit-package/1bit` `1bit 0.0.1 (engine e4957ae2666e llama.cpp e73d0230d8db hrx-system aa5d8466f50f built 2026-12-18T06:36:04Z)`, llama-server `1.1.1-dev (build 13109, commit e73d0230d)`, private lemond `2026.53.0~2091.f2806740`. Route child `/opt/1bit-package/1bit/hrx/llama/bin/llama-server -m <gguf> --ctx-size 4096 --device HRX0 --jinja --metrics --mmproj <mmproj> --parallel 1 -ngl 99 --cache-reuse 256` under `GGML_HRX_STRICT=1`. The strict placement observer (in the run's `lemond.log`) reports `placement: 1278 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 2 graph splits, 1 inactive-branch node(s) not counted (GET_ROWS x 1)`. `1bit serve: memory: need 5.74 GiB (Qwen3VL-8B-Instruct-Q4_K_M.gguf: weights 4.68 + KV/state 0.56 + compute 0.50) at ctx 4096`.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen3-VL-8B-Instruct-GGUF | `Qwen/Qwen3-VL-8B-Instruct-GGUF@f982a07559d4a2f6c8744d840bf6fccab30eea96 : Qwen3VL-8B-Instruct-Q4_K_M.gguf` | `67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2` | 4.5 s | 169 → 11,440 (4,795 main + 1,105 mmproj) | Paris / 391 | 42.7 / 43.6 / 44.0 | PASS 15, 0.238 |

The mmproj file is `mmproj-Qwen3VL-8B-Instruct-F16.gguf`, 1,159,029,824 B (1,105 MiB), sha256 `ca524100ebf825c9a870db1c580d03879e0da0ab2541697e2458e64891cf9d38`; the main file is 5,027,784,800 B (4,795 MiB), sha256 matches the HF LFS oid. Total 6,186,814,624 B (5.76 GiB). The file was pulled under the size+150 rule (`/data` 174 GiB free at pull start, 166 GiB after) and both hashes match HF. `dmesg` amdgpu fault/timeout/reset lines unchanged (**3 → 3**).

**Condition 1: golden, 64 greedy tokens per prompt.** Against b1404 the golden is **PASS**: 15/20 prompts full match, 5 near-ties ≤0.238 nat, FAIL 0. The CPU-f32 second reference (same package `llama-server --device none -ngl 0 -t 4` under `~/lb/thermal-run.sh`) also passes every prompt: 9/20 full matches, 11 near-ties ≤0.783 nat, FAIL 0. Dual-reference `followed`: **both 20 / b1404 0 / cpu-f32 0 / neither 0**.

**Condition 2: distribution against the same CPU f32 base logits.** Windows: 512 tokens × 8 chunks of `wiki.test.raw` (sha256 `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`); the base was recorded by the package `llama-perplexity` on the CPU (`--device none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; binary sha256 `45bd5e47204040f4f44047c63e9069fd01e5b8359e4410f7c3664024a3cbfdad`; PPL 8.8663 ± 0.53929; base sha256 `b4b928492f1e526f6a42a475fb663a0501a6ea0d31b2c742d8a634c1841fea74`). Arms ran in the same `box-hold gpu` ticket against that read-only base.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.009695 ± 0.002734 | 0.004839 | 0.036366 | 5.572999 | 95.490 ± 0.460 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.010506 ± 0.003529 | 0.004961 | 0.035215 | 7.196963 | 95.245 ± 0.471 % |

HRX mean KLD is 0.009695 ± 0.002734 vs b1404 0.010506 ± 0.003529 (delta −0.000811, combined SE 0.004464 = −0.18 SE); same top-1 is 95.490 ± 0.460 % vs 95.245 ± 0.471 % (delta +0.245 %, combined SE 0.658 % = +0.37 SE). Median is 0.004839 vs 0.004961 and maximum is 5.572999 vs 7.196963 (both lower for HRX); the 99 % tail is 0.036366 vs 0.035215 (HRX +0.001151 higher). Under the 2-combined-SE bar (PASS when HRX is not worse than b1404 by >2 SE on mean KLD or same-top-1): **PASS** — both headline deltas are well inside 2 SE (mean KLD −0.18 SE, same-top-1 +0.37 SE).

The proof exercises the text path (load, two chat answers, decode, golden, distribution check); the row's `vision` path is not claimed by this entry.

## GLM-4.5-Air-UD-Q4K-XL-GGUF proof entry (2026-12-18, engine#3741)

This upstream row (`llamacpp-hrx` assigned by #116, listed PENDING since) was proven on our own build of
the K4 ROPE head-count fix (fork llama.cpp **PR #720**, head `28c42f94effcc37f250ed9bebcc215770fb7e07d`
on fork trunk `f539ade269`). At the installed package e4957ae2/e73d, 96-head query ROPE was claimed by
`fused-context-claim.h` but declined by the ROPE matcher (`head_count <= 64`) and the first decode graph
failed with `unsupported HRX node 7: ROPE output=f32[128,96,2,1]` / `ROPE matcher rejected`. Per the
orchestrator 13:45 directive the row proof runs on a build of our own and names the commit; the catalogue
entry lands with the next llama.cpp pin carrying #720. The ROPE fix raises the standalone ROPE head-count
range, matcher and claim to 256 with no kernel body change (device tests: `hrx-ops-test` 2/2, `test-backend-ops`
ROPE 96-head 2/2 and ROPE+SET_ROWS 96-head 1/1; identity old trunk `f539ade269` vs head `28c42f94ef` on
dense Qwen3-1.7B and MoE Qwen3-Coder-30B-A3B: tokens/text/dispatch counts identical).

**Proof build identity:** `llama-server 1.1.1-dev (build 14239, commit 28c42f94ef)` sha256
`b4785cac95a955b7455b2eb35cb3c37a5fae19cbd32abf95de75eab46064c467`; `llama-perplexity` sha256
`6f1a72cadd6c7597a119172bac886e2c69e9c2f4d095972ccf0ba4e9969a8167`. Private lemond (package wrapper
`2026.53.0~2091.f2806740`) launched the child with `ONEBIT_HRX_LLAMA_SERVER=work/build-glm-rope/bin/llama-server`
and `GGML_BACKEND_PATH=.../libggml-hrx.so`; child argv `... --device HRX0 --ctx-size 4096 --jinja --metrics
--spec-type draft-mtp --parallel 1 -ngl 99 --cache-reuse 256` under `GGML_HRX_STRICT=1`. One `box-hold gpu`
ticket 2026-12-18 19:12:39–19:25:07Z. Strict placement: `placement: 3103 nodes, 1 off HRX (GET_ROWS x 1),
1 by design, 0 unexplained, 2 graph splits, 1 inactive-branch node(s) not counted (GET_ROWS x 1)`; dispatch
counts include `common.rope.f32 x659` and `common.rope_set_rows.f32 x659`.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| GLM-4.5-Air-UD-Q4K-XL-GGUF | `unsloth/GLM-4.5-Air-GGUF@506d64aa8c5cfe9dbbf00bc7a15739438f83204d : UD-Q4_K_XL/GLM-4.5-Air-UD-Q4_K_XL-00001-of-00002.gguf` | `1acd6d4acdb4f463c9a61696cb7e830e1a34134e610b573e87a4397adcd90bd7` | 83.0 s | 169 → 65,703 (63,887) | Paris / 391 | 19.0 / 19.0 / 18.6 | PASS 14, 0.325 |

The model is two shards: `GLM-4.5-Air-UD-Q4_K_XL-00001-of-00002.gguf` 49,580,287,296 B sha256
`1acd6d4acdb4f463c9a61696cb7e830e1a34134e610b573e87a4397adcd90bd7` and `...-00002-of-00002.gguf`
18,140,784,576 B sha256 `8e220a3cdf4e19763cc7a5fd0a6215f1da1b3fda1306e64e88456d045c2007f8`; total
67,721,071,872 B (63.07 GiB), both hashes match the HF LFS oids. Pulled under the size+150 rule
(16:04:48–16:15:25Z); the model stayed on disk for this proof. `dmesg` amdgpu fault/timeout/reset lines
unchanged (**3 → 3**).

**Condition 1: golden, 64 greedy tokens per prompt.** Against b1404 the golden is **PASS**: 14/20 prompts
full match, 6 near-ties ≤0.325 nat, FAIL 0. The same-build CPU-f32 second reference (`llama-server --device
none -ngl 0 -t 4` under `~/lb/thermal-run.sh`) also passes every prompt: 13/20 full matches, 7 near-ties
≤0.603 nat, FAIL 0. Dual-reference `followed`: **both 20 / b1404 0 / cpu-f32 0 / neither 0**.

**Condition 2: distribution against the same-build CPU f32 base logits.** Windows: 512 tokens × 8 chunks of
`wiki.test.raw`; the base was recorded by the same `28c42f94ef` build's `llama-perplexity` on the CPU
(`--device none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; binary sha256 `6f1a72ca…`; PPL **2.4345 ± 0.09846**;
base 618,364,884 B sha256 `95d799319911889985428a014b4084cdd364a6c92d155d0f94abf123b8964fd7`). Arms ran in
the same `box-hold gpu` ticket against that read-only base.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 | PPL(Q) |
|---|---|---|---|---|---|---|
| HRX (build 28c42f94ef, HRX0, strict) | **0.010078 ± 0.000784** | 0.001629 | 0.134435 | 0.827569 | **97.059 ± 0.374 %** | 2.449893 ± 0.099768 |
| llama.cpp ROCm b1404 (`-ngl 99`) | **0.009954 ± 0.000869** | 0.001460 | 0.111409 | 1.186111 | **96.912 ± 0.383 %** | 2.430422 ± 0.098844 |

HRX mean KLD is 0.010078 ± 0.000784 vs b1404 0.009954 ± 0.000869 (delta +0.000124, combined SE 0.001170
= **+0.11 SE**); same top-1 is 97.059 ± 0.374 % vs 96.912 ± 0.383 % (delta +0.147 %, combined SE 0.535 %
= **+0.27 SE**). Under the 2-combined-SE bar (PASS when HRX is not worse than b1404 by >2 SE on mean KLD
or same-top-1): **PASS**. Maximum KLD is lower for HRX (0.827569 vs 1.186111); median and 99 % tail are
slightly higher. Artifacts: `~/briefs/3741-rows/GLM-4.5-Air-UD-Q4K-XL-GGUF/`.

## Qwen3.5-122B-A10B-GGUF proof entry (2026-12-20, engine#3741)

This upstream row (`llamacpp-hrx` assigned by #116, listed PENDING since) was proven by a direct `lemond`
proof on the installed package of 2026-12-20: `1bit 0.0.1 (engine 0f52fc4c42fe llama.cpp f8c98e95ae6a
hrx-system aa5d8466f50f built 2026-12-19T18:12:12Z)`, under one `box-hold gpu` ticket 2026-12-20
03:48:09–04:08:31Z. The row is a vision row (labels `chat`, `vision`, `tool-calling`; catalogue `mmproj`
`mmproj-F16.gguf`); `lemond` pulled and hash-verified the three `UD-Q4_K_XL` shards and the projector. The
proof exercises the text path (load, two chat answers, decode and the 20-prompt golden against b1404); the
`vision` path is not claimed by this entry. Strict placement (in `lemond-Qwen3.5-122B-A10B-GGUF.log`)
reports `placement: 4870 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 2 graph splits, 1
inactive-branch node(s) not counted (GET_ROWS x 1)`. The proof ran with private lemond
`2026.50.7+1bit.6af7ff9d8ed1` (md5 d57fed465d3f7cd95b6e5aea04e17f63); the catalogue `checkpoint` is the row
proven below.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen3.5-122B-A10B-GGUF | `unsloth/Qwen3.5-122B-A10B-GGUF@51eab4d59d53f573fb9206cb3ce613f1d0aa392b : UD-Q4_K_XL/Qwen3.5-122B-A10B-UD-Q4_K_XL-00001-of-00003.gguf` | `467c9bd92ea518539cf75bf5a5fbfbd35e9a0b40d766ccaa67bf120e12041df3` | 360.9 s | 169 → 73,393 (shards 73,462, mmproj 867; see note) | Paris / 391 | 21.7, 23.1, 23.3 | PASS 15, 0.174 |

The model is three shards: `...-00001-of-00003.gguf` 10,943,552 B sha256
`467c9bd92ea518539cf75bf5a5fbfbd35e9a0b40d766ccaa67bf120e12041df3`, `...-00002-of-00003.gguf`
49,640,779,424 B sha256 `ecdbd42d43b0df9fa0ef9a584e09e95a43966ef03a122aba0b87a99d44d9ad98`,
`...-00003-of-00003.gguf` 27,378,273,056 B sha256
`13300e0f059e6fa21aa0fabde2a554f9deea366c0e54f268045769b214b28c97`; the `mmproj-F16.gguf` is
908,724,960 B sha256 `691af71bd41d437ce4a1d989f589c4b492237d702b33819ed8f897f9fae6e725`; total
77,938,720,992 B (74,328.16 MiB, i.e. 74,328 MiB), all hashes match the HF LFS oids (verified by the streamed
pull and again by `lemond`'s pull: pull http 200 in 169.2 s, files already present and hash verified). Load
http 200 in 360.9 s; `1bit serve: memory: need 72.48 GiB (Qwen3.5-122B-A10B-UD-Q4_K_XL-00001-of-00003.gguf:
weights 71.74 + KV/state 0.24 + compute 0.50) at ctx 4096, free 112.94 GiB (GTT 120.0 of 120.0 GiB free,
MemAvailable 112.9 GiB)`. `dmesg` amdgpu fault/timeout/reset lines: 0. GPU memory at ready 73,393 MiB over a
169 MiB baseline (growth 73,224 MiB): the three shards alone are 73,462 MiB, and the projector (867 MiB) is
not GPU-resident for the text route (an inference from that figure and the text-only graph; no clip/mmproj
load line appears in `lemond-Qwen3.5-122B-A10B-GGUF.log`), while the one by-design off-HRX `GET_ROWS` reads
its weight from the loader's host mapping; the measured figure sits accordingly below shards + mmproj. Two
chat answers: `Paris` and `391`; decode 21.7 / 23.1 / 23.3 tok/s. Golden against b1404: **PASS** — 15/20
prompts full 64-token match, 5 near-ties (max gap 0.174 nat), FAIL 0. The `Qwen3.5-122B-A10B-MTP-GGUF`
sibling passed on the next installed package and has its own proof entry below.

**Condition 2: distribution against the same CPU f32 base logits (2026-12-20).** Windows: 512 tokens × 8
chunks of wiki.test.raw (`-c 512 --chunks 8 -b 512 -ub 512`); the base was recorded by the package
`llama-perplexity` on the CPU (`--device none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; `Final estimate: PPL
= 3.5056 ± 0.16255`, `.kld` 1,013,178,324 B) on the post-clamp package `1bit 0.0.1 (engine 0f52fc4c42fe
llama.cpp f8c98e95ae6a hrx-system aa5d8466f50f built 2026-12-19T18:12:12Z)` (llama.cpp `f8c98e95` with the
base-file clamp fix); the arm logs read the base back as `Mean PPL(base) = 3.505635 ± 0.162550`, matching the
base's own Final estimate at the four decimals it prints. The arms ran in one `box-hold gpu` ticket
2026-12-20 08:27:27–08:35:49Z: HRX arm `--device HRX0 -ngl 99` under `GGML_HRX_STRICT=1` (placement `1 of
4870 nodes on the CPU (GET_ROWS x 1)`, the proof's by-design node), b1404 `-ngl 99`.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.006236 ± 0.000362 | 0.001268 | 0.072781 | 0.283440 | 97.402 ± 0.352 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.006977 ± 0.000512 | 0.001492 | 0.074674 | 0.811735 | 97.451 ± 0.349 % |

HRX mean KLD is 0.006236 ± 0.000362 vs b1404 0.006977 ± 0.000512 (delta −0.000741, combined SE 0.000627
= −1.18 SE); same top-1 is 97.402 ± 0.352 % vs 97.451 ± 0.349 % (delta −0.049 %, combined SE 0.496 % = −0.10
SE). HRX is lower on mean KLD, median (0.001268 vs 0.001492), 99 % (0.072781 vs 0.074674) and maximum
(0.283440 vs 0.811735), and 0.049 % lower on same top-1, inside the standard error; condition 2 PASS under
the 12-18 00:45 uniform bar.

## Cogito-v2-llama-109B-MoE-GGUF proof entry (2026-12-20, engine#3741)

This row was unblocked by **lemonade#178** (merged `81b5ba7d5029b19855ce648652691bccfb794a3e`, 2026-12-20):
`unsloth/cogito-v2-preview-llama-109B-MoE-GGUF@08e6eda7f1b8fdb5f4f9ca565893e85b6a7f9325` ships
`mmproj-{BF16,F16,F32}.gguf` as 1,536 B metadata-only GGUFs (GGUF v3, `tensor_count=0`; F16 sha256
`6475981c7c8a381ea11d68c55f8e57c8ca1d0ab0dce6ddff5330b15f75375f4c`), while the model card is text generation.
The row drops `mmproj` and the `vision` label; the text path is the one proven here (no vision path claimed).

**Package identity:** installed `/opt/1bit-package/1bit` `1bit 0.0.1 (engine 0f52fc4c42fe llama.cpp f8c98e95ae6a hrx-system aa5d8466f50f built 2026-12-19T18:12:12Z)`; private lemond `2026.51.5+1bit.e69983516326` (Lemonade `e6998351` with the #178 row resource). Route child `/opt/1bit-package/1bit/hrx/llama/bin/llama-server -m <gguf> --ctx-size 4096 --device HRX0 --jinja --metrics --parallel 1 -ngl 99 --cache-reuse 256` under `GGML_HRX_STRICT=1` (no `--mmproj`). Strict placement in the run's `lemond.log`: `placement: 2325 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 74 graph splits, 1 inactive-branch node(s) not counted (GET_ROWS x 1)`. `1bit serve: memory: need 62.12 GiB (cogito-v2-preview-llama-109B-MoE-Q4_K_M-00001-of-00002.gguf: weights 60.87 + KV/state 0.75 + compute 0.50) at ctx 4096`.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Cogito-v2-llama-109B-MoE-GGUF | `unsloth/cogito-v2-preview-llama-109B-MoE-GGUF@08e6eda7f1b8fdb5f4f9ca565893e85b6a7f9325 : Q4_K_M/cogito-v2-preview-llama-109B-MoE-Q4_K_M-00001-of-00002.gguf` | `f5d9e02715b8c85f6cc9d3848d93c22f9bef6acbb0c132597006c2206b86c37c` | 58.5 s | 169 → 62,971 (60.87 GiB model) | Paris / 391 | 16.7 / 15.1 / 15.1 | PASS 17, 0.226 |

The model is two shards: `Q4_K_M/cogito-v2-preview-llama-109B-MoE-Q4_K_M-00001-of-00002.gguf`
49,841,892,192 B sha256 `f5d9e02715b8c85f6cc9d3848d93c22f9bef6acbb0c132597006c2206b86c37c` and
`...-00002-of-00002.gguf` 15,511,520,608 B sha256 `aaf2d3ca257c4c7b44254797d8b92abb10b203ac2ebd283b6a4a7f57a819b72c`;
total 65,353,412,800 B (60.87 GiB), both hashes match the HF LFS oids. Pulled 02:46:42–02:57:47Z at `/data` 249 GiB
free, 185 GiB after; model deleted after the row post (DISK-LOG). `dmesg` amdgpu fault/timeout/reset lines unchanged
(**3 → 3**).

**Condition 1: golden, 64 greedy tokens per prompt.** Against b1404: **PASS**; 17/20 prompts full match, 3
near-ties ≤0.226 nat, FAIL 0 (`full_match 17`, `bad 0`, `max_gap 0.226`). The CPU-f32 second reference was not run
because b1404 passed.

**Condition 2: distribution against the same CPU f32 base logits.** Windows: 512 tokens × 8 chunks of
`wiki.test.raw` (sha256 `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`); base recorded by the
package `llama-perplexity` on the CPU (`--device none -ngl 0 -t 4` under `~/lb/thermal-run.sh`; PPL
**8.6488 ± 0.56610**; base sha256 `747ade34376f0a634fce65ebe8513c86bfb09804fb90ae8727934e462b30db94`). Arms ran in the
same `box-hold gpu` ticket against that read-only base.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 | PPL(Q) |
|---|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.011635 ± 0.001928 | 0.003703 | 0.098739 | 2.359315 | 94.951 ± 0.485 % | 8.551081 ± 0.557007 |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.012463 ± 0.002042 | 0.003833 | 0.121858 | 2.540266 | 94.804 ± 0.492 % | 8.542597 ± 0.555265 |

HRX mean KLD is 0.011635 ± 0.001928 vs b1404 0.012463 ± 0.002042 (delta **−0.000828**, combined SE
0.002808 = **−0.295 SE**); same top-1 is 94.951 ± 0.485 % vs 94.804 ± 0.492 % (delta **+0.147 %**, combined SE
0.691 % = **+0.213 SE**). Median and 99 % tail are lower for HRX; maximum KLD is lower for HRX (2.359315 vs
2.540266). Under the 2-combined-SE bar (PASS when HRX is not worse than b1404 by >2 SE on mean KLD or same-top-1):
**PASS** — both headline deltas are inside 2 SE.

This entry exercises the text path (load, two chat answers, decode, golden, distribution check); the model is
text-only in the catalogue after #178 and its vision path is not claimed.

## Inkling-2-Mini-GGUF proof entry (2026-12-20, engine#3741)

This row (catalogue `llamacpp-hrx`, `unsloth/Inkling-2-Mini-GGUF:Inkling-2-Mini-UD-Q4_K_XL.gguf`,
`mmproj-F16.gguf`, labels `chat`, `vision`, `tool-calling`, `reasoning`) was moved back to `llamacpp` in
REVERTED after its strict load and KLD regression; it is restored to `llamacpp-hrx` here after fork **#727**
(`9515f68955`: NVFP4 4-input `MUL_MAT_ID` f32 accumulation with per-expert F32 scale, exact refusal of
unhandled scaled nodes, per-head mask+sink softmax, Inkling conv-state snapshot, graph-program-cache
External/Transient kind guard) and **#737/#740/#741** in the next pin. The proof ran on the installed
package **`1bit 0.0.1 (engine abb4f8dc6a0f llama.cpp 0cff47d097ca hrx-system aa5d8466f50f built
2026-12-20T11:34:38Z)`** under one `box-hold gpu` ticket 2026-12-20 13:53:49–14:00:50Z. Strict placement
(`proof-pkg-0cff.log`, private lemond) reports `placement: 11092 nodes, 1 off HRX (GET_ROWS x 1), 1 by
design, 0 unexplained, 2 graph splits, 0 inactive-branch node(s) not counted`; no `unsupported HRX node`
or refusal appears. The proof exercises the text path; the `vision` projector is pulled and loaded by the
catalogue row but not claimed by this entry.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 + CPU f32 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Inkling-2-Mini-GGUF | `unsloth/Inkling-2-Mini-GGUF@8078d149286eec7193795413b9e0643da6d11fa1 : Inkling-2-Mini-UD-Q4_K_XL.gguf` | `e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3` | 6.0 s | 169 → 19,516 (16,424 main + 610 mmproj) | Paris / 391 | 21.1, 21.3, 21.3 | PASS 10, 0.300 (both 20) |

Main file 17,629,760,736 B sha256 `e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3`,
`mmproj-F16.gguf` 639,348,160 B sha256 `3bff75ffeb2d6e0371ba7bd42e30d26a7d98aea681fa44b03b5a20891cfa2c5f`;
load http 200 in 6.0 s; `1bit serve: memory: need 17.71 GiB (Inkling-2-Mini-UD-Q4_K_XL.gguf: weights
16.42 + KV/state 0.18 + compute 1.11) at ctx 4096`, free 113.52 GiB at the time (log 2026-12-20 09:54:46 local = 13:54:46Z); GPU at ready 19,516 MiB
over 169 MiB baseline; `dmesg` amdgpu fault/timeout/reset lines 3 → 3 (no new). Two chat answers `Paris`
and `391`; decode 21.1 / 21.3 / 21.3 tok/s (route is the engine llama-server, `route_is_engine: true`).
Dual-reference golden (20 prompts, 64 greedy tokens, top-5 log-probs; b1404 and the same-package CPU f32
`--device none`, one model at a time): **PASS** — 10/20 full matches, 10 near-ties, max gap 0.300 nat,
FAIL 0, followed **both 20**; prompts tokenized identically (`runs/golden2-result.json`).

**Condition 2: distribution against the same CPU f32 base logits (2026-12-20).** Windows: 512 tokens × 8
chunks of wiki.test.raw (`-c 512 --chunks 8 -b 512 -ub 512`); base `.kld` 816,269,364 B sha256
`dd3a28757884e2cc0f25821fbc6e5f6648786506e08abbbd2b2d126757b2bad0` (`Final estimate: PPL = 7.6979 ±
0.43294`, recorded on the same CPU path unchanged by #727). Arms ran on package `0cff47d0` in the same
ticket: HRX arm `--device HRX0 -ngl 99` under `GGML_HRX_STRICT=1` (strict placement above, dispatch
`common.mul_mat_id.scaled_nvfp4.f32_f32_wmma`), b1404 `-ngl 99`.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.002433 ± 0.000293 | 0.000838 | 0.019833 | 0.414013 | 98.088 ± 0.303 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.002627 ± 0.000293 | 0.000916 | 0.021089 | 0.394989 | 97.696 ± 0.332 % |

HRX mean KLD is 0.002433 ± 0.000293 vs b1404 0.002627 ± 0.000293 (delta −0.000194, combined SE 0.000414
= −0.47 SE); same top-1 is 98.088 ± 0.303 % vs 97.696 ± 0.332 % (delta +0.392 %, combined SE 0.449 % =
+0.87 SE). HRX is lower on mean KLD, median, 99 % and higher on same top-1; condition 2 PASS under the
12-18 00:45 uniform bar (not worse by >2 combined SE on mean KLD and same top-1). Artifacts:
`~/briefs/3741-rows/Inkling-2-Mini-GGUF/`.
## Qwen3.5-122B-A10B-MTP-GGUF proof entry (2026-12-20, engine#3741)

This upstream row (`llamacpp-hrx` assigned by #116, listed PENDING since) was proven by a direct `lemond`
proof on the installed package of 2026-12-20: `1bit 0.0.1 (engine abb4f8dc6a0f llama.cpp 0cff47d097ca
hrx-system aa5d8466f50f built 2026-12-20T11:34:38Z)`, which carries fork #727/#735/#736/#737/#740/#741.
The row is a vision/MTP row (labels `chat`, `vision`, `tool-calling`, `mtp`; catalogue `mmproj`
`mmproj-F16.gguf`); `lemond` pulled and hash-verified the three `UD-Q4_K_XL` shards and the projector. The
GGUF carries its own MTP head in block 48: `lemonade-hrx` started the child with
`--spec-type draft-mtp` (log line `carries its own MTP head: drafting with it (--spec-type draft-mtp; --no-mtp
or ONEBIT_NO_MTP=1 turns it off)`), so the proof includes MTP drafting. The proof exercises the text path
(load, two chat answers, decode and the 20-prompt golden against b1404); the `vision` path is not claimed
by this entry. Strict placement (`proof-row-0cff.log`, private lemond) reports `placement: 4977 nodes, 1
off HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 2 graph splits, 1 inactive-branch node(s) not counted
(GET_ROWS x 1)`; the mmproj graph warns `uses unsupported operators by the backend` and the row's text
route is unaffected. The catalogue `checkpoint` is the row proven below.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Qwen3.5-122B-A10B-MTP-GGUF | `unsloth/Qwen3.5-122B-A10B-MTP-GGUF@907becb33103ab66b23da06a2dc74a5fca0583bd : UD-Q4_K_XL/Qwen3.5-122B-A10B-UD-Q4_K_XL-00001-of-00003.gguf` | `2faef922e80dcb9558c5a358510244a7c0bb96868b974a359dac87ce52a84316` | 33.8 s | 169 → 81,879 (shards 75,003, mmproj 867) | Paris / 391 | 24.2, 23.7, 23.6 | PASS 12, 0.164 |

The model is three shards: `...-00001-of-00003.gguf` 10,943,808 B sha256
`2faef922e80dcb9558c5a358510244a7c0bb96868b974a359dac87ce52a84316`, `...-00002-of-00003.gguf`
49,667,346,080 B sha256 `874d464b62303257a152c15a3c813f65c56957eb6cf19f8ed596668235a53164`,
`...-00003-of-00003.gguf` 28,968,190,016 B sha256
`1e37527ef0e3edbbbe605956752e1be4f4bdbe4ae104701146bb33afed14244a`; the `mmproj-F16.gguf` is
908,724,832 B sha256 `de4405930dc6f288546e274ee41945f651fa3673b2ad9044c25fcffc5bb1c56d`; total
79,555,204,736 B (75,869.76 MiB, i.e. 75,870 MiB), all hashes match the HF LFS oids (verified after the
download and again by `lemond`'s pull: pull http 200 in 55 s, files already present and hash verified).
Load http 200 in 33.8 s (package 0cff47d0); `1bit serve: memory: need 73.98 GiB (Qwen3.5-122B-A10B-UD-Q4_K_XL-00001-of-00003.gguf:
weights 73.25 + KV/state 0.24 + compute 0.50) at ctx 4096, free 111.67 GiB (GTT 120.0 of 120.0 GiB free,
MemAvailable 111.7 GiB)`. `dmesg` amdgpu fault/timeout/reset lines 3 → 3 (no new). GPU memory at ready
81,879 MiB over a 169 MiB baseline (growth 81,710 MiB): the three shards are 75,003 MiB and the projector
is 867 MiB; the larger measured footprint includes the MTP draft head/context and is not further divided.
Two chat answers: `Paris` and `391`; decode 24.2 / 23.7 / 23.6 tok/s. Golden against b1404: **PASS** —
12/20 prompts full 64-token match, 8 near-ties (max gap 0.164 nat), FAIL 0, prompt tokens identical; the
route drafted with its embedded MTP head and the b1404 reference ran without drafting.

**Condition 2: distribution against the same CPU f32 base logits (2026-12-20).** Windows: 512 tokens × 8
chunks of wiki.test.raw (`-c 512 --chunks 8 -b 512 -ub 512`); the base was recorded on the installed
package at the time `1bit 0.0.1 (engine 0f52fc4c42fe llama.cpp f8c98e95ae6a hrx-system aa5d8466f50f
built 2026-12-19T18:12:12Z)` (CPU path unchanged through `0cff47d0`), `llama-perplexity --device none
-ngl 0 -t 4` under `~/lb/thermal-run.sh`; `Final estimate: PPL = 3.5045 ± 0.16239`, `.kld` 1,013,178,324 B
sha256 `23e6a3b2cfedbada56e778b99dc1d598d3ae286b3bbe0cc623fbb2b2b8bf14a0`. The arms ran in one
`box-hold gpu` ticket 2026-12-20 13:51:30–13:53:47Z on package `0cff47d0`: HRX arm `--device HRX0 -ngl 99`
under `GGML_HRX_STRICT=1` (strict placement above; 1 of 4977 nodes on the CPU, GET_ROWS x 1), b1404 `-ngl 99`.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.006008 ± 0.000333 | 0.001308 | 0.070280 | 0.338580 | 97.500 ± 0.346 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.006221 ± 0.000351 | 0.001420 | 0.064153 | 0.343646 | 97.402 ± 0.352 % |

HRX mean KLD is 0.006008 ± 0.000333 vs b1404 0.006221 ± 0.000351 (delta −0.000213, combined SE 0.000484
= −0.44 SE); same top-1 is 97.500 ± 0.346 % vs 97.402 ± 0.352 % (delta +0.098 %, combined SE 0.494 % =
+0.20 SE). HRX is lower on mean KLD, median and maximum, and 0.098 % higher on same top-1 (99 % is
slightly higher, 0.070280 vs 0.064153); condition 2 PASS under the 12-18 00:45 uniform bar (not worse by
>2 combined SE on mean KLD and same top-1). Artifacts:
`~/briefs/3741-rows/Qwen3.5-122B-A10B-MTP-GGUF/`.


## Gemma-4-12B-it-MTP-GGUF proof entry (2026-12-20, engine#3741)

This row (`llamacpp-hrx`, `unsloth/gemma-4-12b-it-GGUF` checkpoints `main` Q4_K_M, `draft`
`mtp-gemma-4-12b-it.gguf`, `mmproj` `mmproj-F16.gguf`; labels `chat`, `tool-calling`, `llamacpp`, `vision`,
`mtp`) was moved back to `llamacpp` in REVERTED after its first proof failed at load: the separate MTP draft GGUF
was not passed to llama-server. Lemonade **#173** (`e69983516326`, "pass a model's separate MTP draft checkpoint
to llama-server") resolves the draft path for `mtp` rows. It is restored to `llamacpp-hrx` here after a direct
`lemond` proof on the installed package
`1bit 0.0.1 (engine abb4f8dc6a0f llama.cpp 0cff47d097ca hrx-system aa5d8466f50f built 2026-12-20T11:34:38Z)`
under one `box-hold gpu` ticket 2026-12-20 18:25:48-18:29:16Z, using private `lemond` **2026.51.5+1bit.e69983516326**
(Lemonade `e6998351`; port 13406; `GGML_HRX_STRICT=1`).

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Gemma-4-12B-it-MTP-GGUF | `unsloth/gemma-4-12b-it-GGUF@fc034cfff751157913579611efad8462ac1be606 : gemma-4-12b-it-Q4_K_M.gguf` | `0a270ec9fe6b34f4a0d33992b6135117b484ebc4766ab76b51d4ae8c457e4c42` | 3.8 s | 169 -> 8,681 (6,792 main + 167 mmproj) | Paris / 391 | 39.0, 37.7, 37.6 | PASS 12, 0.347 |

Files (all sha256 match the HF LFS oids): main `gemma-4-12b-it-Q4_K_M.gguf` 7,121,861,440 B sha256
`0a270ec9fe6b34f4a0d33992b6135117b484ebc4766ab76b51d4ae8c457e4c42`; draft `mtp-gemma-4-12b-it.gguf`
465,109,248 B sha256 `145db9094bc0f85f1701e255a2ed216dcc9800fc8bc8631ad00905b456bd451b`; mmproj-F16.gguf
175,115,840 B sha256 `91f086971e56d7a7d8d39e271873fccdb49541bd259d6e02c401a4f1cb7a219e`; total 7,762,086,528 B.
Load http 200 in 3.8 s; route is the engine llama-server (`route_is_engine: true`) with
`--mmproj .../mmproj-F16.gguf --model-draft .../mtp-gemma-4-12b-it.gguf --spec-type draft-mtp`;
`1bit serve: memory: need 8.36 GiB (gemma-4-12b-it-Q4_K_M.gguf: weights 6.63 + KV/state 1.23 + compute 0.50) at
ctx 4096, free 107.65 GiB (GTT 120.0 of 120.0 GiB free, MemAvailable 107.6 GiB)`. Strict placement:
`placement: 1973 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0 unexplained, 18 graph splits, 1 inactive-branch
node(s) not counted (GET_ROWS x 1)`. GPU at ready 8,681 MiB over a 169 MiB baseline. `dmesg` amdgpu
fault/timeout/reset lines 3 -> 3 (no new). Answers `Paris` and `391`; decode 39.0 / 37.7 / 37.6 tok/s; MTP
drafting active (log: `common_speculative_init_result: loading draft model .../mtp-gemma-4-12b-it.gguf`, draft
acceptance 0.36-1.00 across prompts). Golden (20 prompts, 64 greedy tokens; b1404 reference): **PASS** —
12/20 full matches, 8 near-ties, max gap 0.347 nat, FAIL 0; the CPU f32 second reference was not needed because
b1404 passed. The proof exercises the text path; the catalogue `mmproj` is pulled and loaded by the row, but
vision is not claimed by this entry.

**Condition 2: distribution against the same CPU f32 base logits (2026-12-20).** Windows: 512 tokens x 8 chunks
of wiki.test.raw (`-c 512 --chunks 8 -b 512 -ub 512`); base `.kld` 1,069,580,244 B sha256
`28d26b71f63d99a5ec3f513cd9e9c733e32998cfa000190e007f54540418f610` (`Final estimate: PPL = 539.4608 +/- 66.13444`),
recorded on the CPU path. Arms ran in the same ticket on package `abb4f8dc`: HRX arm `--device HRX0 -ngl 99`
under `GGML_HRX_STRICT=1`, b1404 `-ngl 99`.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.249278 +/- 0.019979 | 0.051024 | 4.696171 | 13.345998 | 81.667 +/- 0.857 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.278237 +/- 0.020593 | 0.059746 | 3.877595 | 13.821611 | 80.637 +/- 0.875 % |

HRX mean KLD is 0.249278 +/- 0.019979 vs b1404 0.278237 +/- 0.020593 (delta -0.028959, combined SE 0.028689 =
-1.01 SE); same top-1 is 81.667 +/- 0.857 % vs 80.637 +/- 0.875 % (delta +1.030 %, combined SE 1.225 % =
+0.84 SE). HRX is lower on mean KLD, median and maximum; condition 2 PASS under the 2-combined-SE bar (not worse
by >2 combined SE on mean KLD and same top-1). Artifacts: `~/briefs/3741-rows/Gemma-4-12B-it-MTP-GGUF/`.

## Gemma-4-31B-it-MTP-GGUF proof entry (2026-12-26, engine#3741)

This row (`llamacpp-hrx`, `unsloth/gemma-4-31B-it-GGUF` checkpoints `main` Q4_K_M, `draft`
`mtp-gemma-4-31B-it.gguf`, `mmproj` `mmproj-F16.gguf`; labels `chat`, `hot`, `tool-calling`, `vision`, `llamacpp`,
`mtp`) was parked on `llamacpp` on 2026-12-19 with the reason "launch-refused: main GGUF has no MTP tensors (833
tensors, blocks 0-59) and the llamacpp-hrx server omits separate draft checkpoints (mtp-gemma-4-31B-it.gguf)".
The second half of that reason stopped holding with Lemonade **#173** (`e69983516326`), which passes a model's
separate MTP draft checkpoint to llama-server, as the `Gemma-4-12B-it-MTP-GGUF` entry above shows. It is
restored to `llamacpp-hrx` here after a direct `lemond` proof on the installed package
`1bit 0.0.1 (engine abb4f8dc6a0f llama.cpp 0cff47d097ca hrx-system aa5d8466f50f built 2026-12-20T11:34:38Z)`
under one `box-hold gpu` ticket 2026-12-26 15:15:14-15:20:17Z, using private `lemond` **2027.1.0~2196.48b5ce81**
(this branch on Lemonade `48b5ce81`; port 13399; `GGML_HRX_STRICT=1`).

Source checked first: `google/gemma-4-31B-it@842da3794eaa` (`chat_template.jinja` sha256 `ae53464b...`, the
template behind the engine's `tests/data/templates/gemma4.json` vectors; generation_config temperature 1.0,
top_k 64, top_p 0.95) and Google's MTP drafter `google/gemma-4-31B-it-assistant@627c5ec1458b`
(`Gemma4AssistantForCausalLM`, 4 layers, hidden 1024 over a 5376 backbone), whose GGUF is unsloth's
`mtp-gemma-4-31B-it.gguf`. Drafting: the route drafts with that MTP head (`--spec-type draft-mtp`); the b1404
reference never drafts; all comparisons are greedy, so drafting cannot change the tokens.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden vs b1404 (full match / 20, max gap nat) |
|---|---|---|---|---|---|---|---|
| Gemma-4-31B-it-MTP-GGUF | `unsloth/gemma-4-31B-it-GGUF@c1ac76e99d5513b141e8adde7288b85c3f9c32ec : gemma-4-31B-it-Q4_K_M.gguf` | `38bd64c852c4b460434cc7162fa9bdcf242faf86502581a754cb72956bb17f84` | 44.9 s | 169 -> 21,688 (17,474 main + 1,143 mmproj) | Paris / 391 | 21.7, 21.5, 21.6 | PASS 19, 0.285 |

Files (all sha256 match the HF LFS oids): main `gemma-4-31B-it-Q4_K_M.gguf` 18,323,733,440 B sha256
`38bd64c852c4b460434cc7162fa9bdcf242faf86502581a754cb72956bb17f84`; draft `mtp-gemma-4-31B-it.gguf`
514,687,104 B sha256 `5ae8b0117bed601e8924c6305bd5b0585de361d51f0e77091bcb4252cf1f27de`; mmproj-F16.gguf
1,198,957,024 B sha256 `6edcca228213c28d3567a35d22f849eea52d8360875093851959adf5d2f270eb`; total 20,037,377,568 B.
Load http 200 in 44.9 s; route is the engine llama-server (`route_is_engine: true`) with
`--mmproj .../mmproj-F16.gguf --model-draft .../mtp-gemma-4-31B-it.gguf --spec-type draft-mtp`;
`1bit serve: memory: need 20.71 GiB (gemma-4-31B-it-Q4_K_M.gguf: weights 17.07 + KV/state 3.14 + compute 0.50) at
ctx 4096, free 112.26 GiB`. Strict placement: `placement: 2463 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0
unexplained, 22 graph splits, 1 inactive-branch node(s) not counted (GET_ROWS x 1)`. GPU at ready 21,688 MiB over a
169 MiB baseline. `dmesg` amdgpu fault/timeout/reset lines 3 -> 3 (no new). Answers `Paris` and `391`; decode
21.7 / 21.5 / 21.6 tok/s; MTP drafting active (log: `common_speculative_init_result: loading draft model
.../mtp-gemma-4-31B-it.gguf`, draft acceptance 0.46-1.00 across requests). Golden (20 prompts, 64 greedy tokens;
b1404 reference): **PASS** -- 19/20 full matches, 1 near-tie ("Write a bash one-liner to count lines in...",
token 42, 0.285 nat), FAIL 0; the CPU f32 second reference was not needed because b1404 passed. The proof
exercises the text path; the catalogue `mmproj` is pulled and loaded by the row, but vision is not claimed by
this entry.

**Condition 2: distribution against the same CPU f32 base logits (2026-12-26).** Windows: 512 tokens x 8 chunks
of wiki.test.raw (`-c 512 --chunks 8 -b 512 -ub 512`); base `.kld` 1,069,580,244 B sha256
`949b68699c5b16489a00f07691ba6dd997b05e886ee09571a8bda89a24db542d` (`Final estimate: PPL = 33022.0301 +/-
5680.66937`: the instruct model on raw wikitext, as for the 12B's 539; the comparison is relative to this
same-file base), recorded on the CPU path (`--device none -ngl 0 -t 4`, package `llama-perplexity`, under
`thermal-run`). Arms ran in the same ticket on package `abb4f8dc`: HRX arm `--device HRX0 -ngl 99` under
`GGML_HRX_STRICT=1`, b1404 `-ngl 99` (1.81 s per pass, ROCm).

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.286756 +/- 0.029452 | 0.013610 | 6.997489 | 21.841976 | 88.186 +/- 0.715 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.427771 +/- 0.032975 | 0.042904 | 7.978726 | 19.132925 | 83.039 +/- 0.831 % |

HRX mean KLD is 0.286756 +/- 0.029452 vs b1404 0.427771 +/- 0.032975 (delta -0.141015, combined SE 0.044213 =
-3.19 SE); same top-1 is 88.186 +/- 0.715 % vs 83.039 +/- 0.831 % (delta +5.147 %, combined SE 1.096 % =
+4.70 SE). HRX is lower on mean KLD, median and 99 %, higher on max; condition 2 PASS under the
2-combined-SE bar (and under a 1-SE bar: HRX is not worse on either measure). Artifacts:
`~/briefs/3741-rows/Gemma-4-31B-it-MTP-GGUF/`.

## Llama-4-Scout-17B-16E-Instruct-GGUF proof entry (2026-12-23, engine#3741)

**PROVEN WITH STATED (orchestrator ruling under the owner's delegation, 2026-12-23, engine#3741 comment 7981611578): golden compare 19/20 (not rounded); one prompt diverges at one token (27960 vs 62960 in both references) at a measured routing near-tie inside top-1 MoE, not a kernel or route defect.**

This legacy `llamacpp-hrx` row was proven on the installed package `1bit 0.0.1 (engine abb4f8dc6a0f
llama.cpp 0cff47d097ca hrx-system aa5d8466f50f built 2026-12-20T11:34:38Z)`, private lemond
`2026.53.0~2091.f2806740`, route child `/opt/1bit-package/1bit/hrx/llama/bin/llama-server -m <gguf>
--ctx-size 4096 --device HRX0 --port 8002 --jinja --metrics --mmproj mmproj-F16.gguf --parallel 1 -ngl 99
--cache-reuse 256` under `GGML_HRX_STRICT=1`, in one `box-hold gpu` ticket 2026-12-23 00:20:48–00:33:49Z
(strict load, warm-up, two chat answers, decode, dual-reference golden, KLD arms). The proof exercises the
text path; the catalogue `mmproj` is loaded by the row, but vision is not claimed by this entry.

| row | file (repo@revision : file) | sha256 | load | GPU mem at ready (MiB, file MiB) | answers | decode tok/s (3 runs) | golden (followed: both / b1404 / CPU f32 / neither) |
|---|---|---|---|---|---|---|---|
| Llama-4-Scout-17B-16E-Instruct-GGUF | `unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF@72a6853f56a66dc13a3a4b6bdc9cf7ee4c364b47 : Q4_K_S/Llama-4-Scout-17B-16E-Instruct-Q4_K_S-00001-of-00002.gguf` | `c46d39493d363f38d2e0308fff0f179b5b8eeae13d1a88bfc454299d95ff416e` | 99.3 s | 169 -> 61,031 (60,272 total) | Paris. / 391 | 16.9, 16.9, 16.2 | **PROVEN WITH STATED 19/20** (15 full matches, 4 near-ties; 1 measured routing near-tie at token 42); followed 19 both / 0 / 0 / 1 neither |

Files (all sha256 match the HF LFS oids at that revision): main shard1
`Q4_K_S/Llama-4-Scout-17B-16E-Instruct-Q4_K_S-00001-of-00002.gguf` 49,900,892,160 B sha256
`c46d39493d363f38d2e0308fff0f179b5b8eeae13d1a88bfc454299d95ff416e`; shard2
`Q4_K_S/Llama-4-Scout-17B-16E-Instruct-Q4_K_S-00002-of-00002.gguf` 11,552,079,552 B sha256
`1bf74e1c43973736866d5a24c1ebfb75a192e8b984c5076d0f89e4fa070c27b7`; `mmproj-F16.gguf` 1,746,780,928 B
sha256 `70240ddf9daa0a91570a0975c0480044cb6b84bea427feb52bc0226df682fdeb`; total 63,199,752,640 B
(60,272 MiB). Load HTTP 200 in 99.3 s; `route_is_engine: true`; GPU memory 169 -> 61,031 MiB; two chat
answers `Paris.` and `391`; decode 16.9 / 16.9 / 16.2 tok/s; `dmesg` amdgpu fault/timeout/reset lines
3 -> 3 unchanged. Strict placement: `placement: 2325 nodes, 1 off HRX (GET_ROWS x 1), 1 by design, 0
unexplained, 74 graph splits, 1 inactive-branch node(s) not counted (GET_ROWS x 1)`.

**Condition 1: golden, 64 greedy tokens per prompt, dual reference (b1404 ROCm + same-package CPU f32).**
**19/20 stated, not rounded:** 15/20 full 64-token matches and 4/20 first divergences inside the 1.0-nat
near-tie bar against both references (followed both 19 / b1404 0 / cpu-f32 0 / neither 1). The one
divergence is `Why is the sky blue? Keep it short.`, generated token index 42: route token `27960`
(`scattering`), both references token `62960` (`scattered`), gap vs b1404 1.686 nat / vs CPU f32 1.650 nat.
The owner/orchestrator ruling records this as a routing near-tie inside the top-1 MoE, not a kernel or
route defect: the final-projection kernel is exact on the real input (within 0.0025 nats std / 0.018 max
of the float64 product over all 202,048 rows); the CPU server is self-consistent (two runs bit-identical)
and agrees with both references; on the HRX route the first different expert choice is at layer 23, where
CPU router margin 0.0108 (probability gap 0.0012) is smaller than the route-vs-CPU router-logit difference
(0.007–0.046 per layer); later flips at layers 25 and 45; the same mechanism was reproduced CPU
against CPU (prefill 20 vs 16+4 flips an expert at a 0.0041 margin and moves the output about 3 nats).

**Condition 2: distribution against the same CPU f32 base logits.** Windows: 512 tokens x 8 chunks of
`wiki.test.raw`; base recorded on CPU (`--device none -ngl 0 -t 4` under `~/lb/thermal-run.sh`) with
package llama.cpp `e73d0230d8db` (CPU ops unchanged to `0cff47d097ca`; `.kld` 824,388,564 B sha256
`bb27922707a6c04b327341a04516a5e3f4baa67b39fbbce75b732c6915064914`; `Final estimate: PPL = 10.0845 +/-
0.72168`). HRX arm `--device HRX0 -ngl 99` under `GGML_HRX_STRICT=1`; b1404 arm `-ngl 99`.

| arm vs CPU f32 | mean KLD | median | 99 % | max | same top-1 |
|---|---|---|---|---|---|
| HRX (package, HRX0, strict) | 0.016473 +/- 0.001579 | 0.005410 | 0.190996 | 1.839017 | 95.392 +/- 0.464 % |
| llama.cpp ROCm b1404 (`-ngl 99`) | 0.016944 +/- 0.001565 | 0.005561 | 0.189897 | 1.832063 | 95.049 +/- 0.480 % |

HRX mean KLD is 0.016473 +/- 0.001579 vs b1404 0.016944 +/- 0.001565 (delta -0.000471, combined SE
0.002223 = -0.21 SE); same top-1 is 95.392 +/- 0.464 % vs 95.049 +/- 0.480 % (delta +0.343 %, combined SE
0.668 % = +0.51 SE); HRX is lower on mean KLD and slightly higher on same top-1, inside the 2-combined-SE
bar. Condition 2 PASS.

**Go to source (owner standing rule 17:00 AST; full check `~/briefs/SOURCE-CHECK-LLAMA.md`, 2026-12-23).**
Official Meta sources read: `meta-llama/llama-models@0e0b8c519242d5833d8c11bffc1232b77ad7f301`
(`models/llama4/{prompt_format.md,chat_format.py,tokenizer.py,tokenizer.model,args.py,generation.py,MODEL_CARD.md}`,
`models/llama4/tests/api/test_chat_format.py`) and the public `README.md` of HF
`meta-llama/Llama-4-Scout-17B-16E-Instruct@92f3b1597a195b523d8d9e5700e57e4fbb8f20d3`. That HF repo is
`gated: manual`: its `config.json` (2,182 B), `generation_config.json` (215 B), `chat_template.jinja`
(7,346 B) and `tokenizer.json` returned 401/403 and were **not** read (no license accepted); only their
tree sizes/oids were read. The unsloth GGUF is a convenience conversion, never the reference;
`general.base_model.0.repo_url` points to the Meta repo.

- **Prompt encoding MATCH 20/20 (reviewer point 2).** All 20 golden prompts render byte-identical to the
  official `ChatFormat` plain user prompt (`<|begin_of_text|><|header_start|>user<|header_end|>\n\n … <|eot|><|header_start|>assistant<|header_end|>\n\n`)
  and tokenize identically with official `tokenizer.model` (200,000 BPE ranks; `O200K_PATTERN`; counts
  `22,22,20,18,19,20,17,22,20,24,21,20,24,19,22,25,19,18,20,20` match the proof rows; the sky prompt's 20
  IDs equal `seq42`). Meta's `prompt_format.md` has text examples and `tests/api/test_chat_format.py` is a
  mocked-tokenizer tool-call test (no standalone token-ID vectors). The GGUF embedded template is 7,364 B
  sha256 `93c6a232af67e2b3bc9218179ec3fea5176ec88b2a4a4fb66e51feb2ef63c0bd` (not byte-compared with the gated
  official jinja; plain user path matches official `ChatFormat`); tool/system/vision branches are not
  exercised or claimed.
- **Metadata check.** GGUF: `llama4`, 48 blocks, 5120 dim, 40 heads / 8 KV, head dim 128, 16 experts
  top-1 (`expert_used_count=1`, interleave step 1), expert FFN 8192, context 10,485,760 (10M), norm eps
  f32 `925353388` = 1e-5, RoPE dim 128, freq base 1,223,959,552, vocab 202,048 (200,000 base + 2,048
  specials); special tokens 200000 `<|begin_of_text|>`, 200001 `<|end_of_text|>`, 200005 `<|header_start|>`,
  200006 `<|header_end|>`, 200007 `<|eom|>`, 200008 `<|eot|>`, 140680 `assistant`, 1556 `user`, 368 `\n\n`.
  16E, 10M context, vocab/specials, norm eps 1e-5 and MoE top-1/interleave match the public official
  `MODEL_CARD.md` / `args.py` / `tokenizer.py`; official `params.json` / `config.json` are gated, so the
  remaining scalar architecture fields are recorded from GGUF but not independently compared.
- **Engine features on (reviewer point 3).** All three engines received the same prompt token IDs, greedy
  (`temperature 0`, `cache_prompt=False`, `n_predict 64`, `n_probs 5`). Route: `--cache-reuse 256`, no
  drafting/speculative decoding, `--parallel 1`, `--jinja --metrics --mmproj mmproj-F16.gguf`, `--device HRX0
  -ngl 99 --ctx-size 4096`, `GGML_HRX_STRICT=1` (text path only). b1404 ROCm: `-cram 0` (host prompt cache off),
  `--cache-reuse` not passed, no drafting (`LLAMA_SPEC` unset), `-np 1`, `-ngl 99 -c 4096`, no `--jinja`
  (token IDs sent), no mmproj, threads 16. CPU f32 arm: no `--cache-reuse` (default off), `cache_prompt=False`,
  no drafting, `--parallel 1 -t 4`, same package `llama-server --device none -ngl 0 --ctx-size 4096 --jinja`,
  no mmproj.
- **Stopping-token finding reported at once (not exercised by Scout text golden).** Official
  `tokenizer.py` `stop_tokens = [<|end_of_text|> 200001, <|eom|> 200007, <|eot|> 200008]`; the GGUF carries
  only `eos_token_id=200008`; installed llama.cpp `0cff47d097ca` EOG auto-detects `<|eot|>` 200008 and
  `<|end_of_text|>` 200001 but not `<|eom|>` 200007 (it looks for `<|eom_id|>`). Normal text turns stop on
  `<|eot|>` (all Scout golden answers stop there / reach 64 tokens); a tool/end-of-message turn ending
  `<|eom|>` would not stop generation. Reported to the orchestrator 2026-12-23 02:52Z and logged in
  `~/fleet/BACKLOG.md`; no new issue or fix PR opened without word.
