#!/usr/bin/env python3
# Copyright 2026 bong-water-water-bong
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The llamacpp-hrx rows engine#3741 adds for models that were offered only on upstream `llamacpp`.

Each row serves a model on our HRX route that, before it, had no `llamacpp-hrx` row in the catalogue. The
quant rule (engine#3741): Q4_K_M from the official repo, else from unsloth; the nearest unsloth file where no
plain Q4_K_M exists, named in `docs/dev/hrx-catalog-proofs.md`. Each row's file is pinned there by revision
and sha256, together with the served-model check that proved it on Strix Halo.

This test pins, offline:
  1. every row is present, recipe `llamacpp-hrx`, `repo:file.gguf` checkpoint exactly as proven;
  2. the row has its upstream `llamacpp` sibling, and copies only labels the HRX route serves (no `vision`
     while the row carries no `mmproj`);
  3. the proofs page names the row, its revision and its sha256.

    python3 test/test_hrx_catalogue_rows.py
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CATALOGUE = os.path.join(HERE, "..", "src", "cpp", "resources", "server_models.json")
PROOFS = os.path.join(HERE, "..", "docs", "dev", "hrx-catalog-proofs.md")

# row -> (llamacpp sibling, checkpoint, revision, sha256)
# Vision rows: the catalogue's `size` for a row that carries an `mmproj` is the model file PLUS the projector, which
# is what upstream's own rows do (MiniCPM-V-4-GGUF 3.15 = 2,189,861,216 + 958,777,792; MiniCPM-V-4.5-GGUF 6.12 =
# 5,026,714,304 + 1,095,113,184; MiniCPM-V-4.6-GGUF 1.64 = 529,101,504 + 1,108,746,944 in the pinned catalogue).
# These four carry both files; the byte counts are from the Hub API at main and the arm holds the two sides within
# rounding. Engine#4494's review caught lemonade#94 setting them to the model file alone.
MMPROJ_SIZES = {
    "Ministral-3-3B-Instruct-2512-GGUF": (2147023008, 841501856),
    "Qwen3.5-2B-GGUF": (1339752704, 668227264),
    "Qwen3.5-0.8B-GGUF": (558772480, 204987232),
    "MiniCPM-V-4.6-Thinking-GGUF": (529101536, 1108746976),
}

ROWS = {
    "K2-Horizon-3.7B-HRX": (
        "K2-Horizon-3.7B-GGUF",
        "IFM/K2-Horizon-3.7B-GGUF:K2-Horizon-4B-Q4_K_M.gguf",
        "839b82cdd4e8b7c824b509172ae0cd1fab56576e",
        "07773aed93890d4f5d08b421430000d5c8d73cefc74fbdc32e67d820f23207b2",
    ),
    "K2-Horizon-0.9B-HRX": (
        "K2-Horizon-0.9B-GGUF",
        "IFM/K2-Horizon-0.9B-GGUF:K2-Horizon-1B-Q4_K_M.gguf",
        "8055ef2dc1d1577663e03b64f0aaa06ac036d8ef",
        "78bff592aeba235c767c93a0bda5870d5a4a8dca21c2a2d502930dd3078c79f2",
    ),
    "nomic-embed-text-v1-HRX": (
        "nomic-embed-text-v1-GGUF",
        "nomic-ai/nomic-embed-text-v1-GGUF:nomic-embed-text-v1.Q4_K_M.gguf",
        "90c80ac5c2a0d13de9a36cf1dec39f34acee54a8",
        "7b910918b82f87301b0301134c4a131a15a6123962e8b89a0554ba7357d285fb",
    ),
    "LFM3-VL-2B-HRX": (
        "LFM3-VL-2B-GGUF",
        "LiquidAI/LFM3-VL-2B-GGUF:LFM3-VL-2B-Q4_K_M.gguf",
        "1add221a5ea6c047fcf1eaaf2d247939d7cf8849",
        "56dac2e192ff0d9ab8507f4f1aeb4aed0463449bbbefaac79497f041c95f21eb",
    ),
    "MiniCPM-V-4-HRX": (
        "MiniCPM-V-4-GGUF",
        "OpenBMB/MiniCPM-V-4-gguf:ggml-model-Q4_K_M.gguf",
        "60090eeca29c7e58492db014eebf02e9c39a96cf",
        "b0ff610e9c92b30389ff1e0dd40fffed3c1f02a9d34a735fd5fba6a5ad25672b",
    ),
    "Qwen2.5-VL-3B-Instruct-HRX": (
        "Qwen2.5-VL-3B-Instruct-GGUF",
        "ggml-org/Qwen2.5-VL-3B-Instruct-GGUF:Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
        "5037fcf163dd95d1e41d1974465f0898ed108ca2",
        "d02fe9b69ad8cadbbd228e387667af66612c44bed29ffc8eb1e7caf9ac486c12",
    ),
    "MiniCPM-V-4.5-HRX": (
        "MiniCPM-V-4.5-GGUF",
        "OpenBMB/MiniCPM-V-4_5-gguf:MiniCPM-V-4_5-Q4_K_M.gguf",
        "6c477db4ba2566ce10614792e91aa0cb45b061f3",
        "c1c3c33100b15b4caf7319acce4e23c0eb0ce1cbd12f70e8d24f05aa67b7512f",
    ),
    "Qwen3.5-27B-HRX": (
        "Qwen3.5-27B-GGUF",
        "unsloth/Qwen3.5-27B-GGUF:Qwen3.5-27B-Q4_K_M.gguf",
        "3221f178a6b842d04f1fb42f1c413534adcc0a6a",
        "84b5f7f112156d63836a01a69dc3f11a6ba63b10a23b8ca7a7efaf52d5a2d806",
    ),
    "Qwen2.5-Coder-32B-Instruct-HRX": (
        "Qwen2.5-Coder-32B-Instruct-GGUF",
        "Qwen/Qwen2.5-Coder-32B-Instruct-GGUF:qwen2.5-coder-32b-instruct-q4_k_m.gguf",
        "9d3053fce650fe1cdbdb75998c2a87add9d178ef",
        "4d64b316b5e6319d9613e0d97935d9ebd631fc7e334da400d00085eca749d085",
    ),
    "bge-reranker-v2-m3-HRX": (
        "bge-reranker-v2-m3-GGUF",
        "pqnet/bge-reranker-v2-m3-Q8_0-GGUF:bge-reranker-v2-m3-q8_0.gguf",
        "40b702f058a57439f4206f27140d05dadb9c6c10",
        "ad1a16cbec026ae2a7625ac9f6055d993591acaea64783be595323a508d38042",
    ),
    "jina-reranker-v1-tiny-en-HRX": (
        "jina-reranker-v1-tiny-en-GGUF",
        "mradermacher/jina-reranker-v1-tiny-en-GGUF:jina-reranker-v1-tiny-en.Q4_K_M.gguf",
        "a76777c8b117dd01f69f76af506578c67884ca0a",
        "fb971d6a3eb91d6e536e54da66e86407e2301ed3b3ffa925cbfb8ed11319fc45",
    ),
    "Qwen3-Embedding-4B-HRX": (
        "Qwen3-Embedding-4B-GGUF",
        "Qwen/Qwen3-Embedding-4B-GGUF:Qwen3-Embedding-4B-Q4_K_M.gguf",
        "f4602530db1d980e16da9d7d3a70294cf5c190be",
        "2b0cf8f17b4c723c27303015383c27ec4bf2d8314bb677d05e920dd70bb0f16b",
    ),
    "Qwen3-Embedding-8B-HRX": (
        "Qwen3-Embedding-8B-GGUF",
        "Qwen/Qwen3-Embedding-8B-GGUF:Qwen3-Embedding-8B-Q4_K_M.gguf",
        "69d0e58a13e463cd99a9b83e3f5fee7c10265fab",
        "3fcd3febec8b3fd64435204db75bf0dd73b91e8d0661e0331acfe7e7c3120b85",
    ),
    "Julia-1-HRX": (
        "Julia-1-GGUF",
        "ggml-org/Julia-1-GGUF:Julia-1-Q8_0.gguf",
        "28ada03933a77bd332c197dc86fc2cb24e43b8f9",
        "ff6cbbe856f1810a8b171528ea908d3b43b5742e73f0698689467559078f347d",
    ),
    "Qwen2.5-Omni-3B-HRX": (
        "Qwen2.5-Omni-3B-GGUF",
        "ggml-org/Qwen2.5-Omni-3B-GGUF:Qwen2.5-Omni-3B-Q4_K_M.gguf",
        "75f1b73b657a50f5092502799457ccb4a4a1f9df",
        "4b0bd358c1e9ec55dd3055ef6d71c958c821533d85916a10cfa89c4552a86e29",
    ),
    "Qwen2.5-Omni-7B-HRX": (
        "Qwen2.5-Omni-7B-GGUF",
        "ggml-org/Qwen2.5-Omni-7B-GGUF:Qwen2.5-Omni-7B-Q4_K_M.gguf",
        "89b785438c8901d4635e42f50480ba5985a1bbf1",
        "09883dff531dc56923a041c9c99c7c779e26ffde32caa83adeeb7502ec3b50fe",
    ),
    "Laya-HRX": (
        "Laya-GGUF",
        "ggml-org/Laya-GGUF:Laya-Q8_0.gguf",
        "83d83a173ecc9a04c5360f3a051e82d498c19b69",
        "ac6a51fd7a7907bc9dd61e85f7e6b989f57a635e2232a8f0345f5c51ca6cb3ea",
    ),
    "Qwen3-30B-A3B-HRX": (
        "Qwen3-30B-A3B-GGUF",
        "Qwen/Qwen3-30B-A3B-GGUF:Qwen3-30B-A3B-Q4_K_M.gguf",
        "e4d4bafdfb96a411a163846265362aceb0b9c63a",
        "0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5",
    ),
    "Qwen3-8B-HRX": (
        "Qwen3-8B-GGUF",
        "Qwen/Qwen3-8B-GGUF:Qwen3-8B-Q4_K_M.gguf",
        "7c41481f57cb95916b40956ab2f0b139b296d974",
        "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785",
    ),
    "Qwen3.5-4B-MTP-HRX": (
        "Qwen3.5-4B-MTP-GGUF",
        "unsloth/Qwen3.5-4B-MTP-GGUF:Qwen3.5-4B-Q4_K_M.gguf",
        "86835bf9949e4d14d6860f7910b1340ad4f271a9",
        "3874209241c9a397e2f62cd3f70f80fd2dfbf0dfccb6838416bdb48a714e8630",
    ),
    "MiniCPM-o-4.5-HRX": (
        "MiniCPM-o-4.5-Vision-GGUF",
        "openbmb/MiniCPM-o-4_5-gguf:MiniCPM-o-4_5-Q4_K_M.gguf",
        "47eeee5b877167846601d816a192f9a2ee62fc25",
        "1237a97ee081b8abebc47aa7dad565701e8f5f904cdc92f6723ac4281bbc0932",
    ),
    "MiniCPM-o-2.6-HRX": (
        "MiniCPM-o-2.6-Vision-GGUF",
        "openbmb/MiniCPM-o-2_6-gguf:Model-7.6B-Q4_K_M.gguf",
        "4659f57732eddf7996cdafbd1a646c1db5ff1084",
        "4f635fc0c0bb88d50ccd9cf1f1e5892b5cb085ff88fe0d8e1148fd9a8a836bc2",
    ),
    "LFM3-1.7B-HRX": (
        "LFM3-1.7B-GGUF",
        "LiquidAI/LFM3-1.7B-GGUF:LFM3-1.7B-Q4_K_M.gguf",
        "cd0c74c575b5c416f3011b5b4c298077f26ca8c2",
        "3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4",
    ),
    "LFM2.5-24B-A2B-HRX": (
        "LFM2.5-24B-A2B-GGUF",
        "unsloth/LFM2.5-24B-A2B-GGUF:LFM2.5-24B-A2B-UD-Q4_K_XL.gguf",
        "aacc77834f6aa568c93b4dbd6d295059736be98c",
        "a235d23638cc5549cb1ff61da7522c8a7e97f056f27093462a1e56f35aba91d8",
    ),
    "K2-Horizon-7B-HRX": (
        "K2-Horizon-7B-GGUF",
        "IFM/K2-Horizon-7B-GGUF:K2-Horizon-7B-Q4_K_M.gguf",
        "d263b697e5b882110bba9f7213107e8c2368ef34",
        "eb89c15a0ae9712be2ee462bf43802de14200f20f93b73da6eb68c2ebdd28e4e",
    ),
    "MiniCPM4-8B-HRX": (
        "MiniCPM4-8B-GGUF",
        "OpenBMB/MiniCPM4-8B-GGUF:MiniCPM4-8B-Q4_K_M.gguf",
        "5e4751f57b110a0318cee65ec82109bad89c12b8",
        "80b99ec4ceac302e7d474c8659e96b9f6c3bbeb73c41b2ef841c7fcb6d8250f3",
    ),
    "MiniCPM4.1-8B-HRX": (
        "MiniCPM4.1-8B-GGUF",
        "OpenBMB/MiniCPM4.1-8B-GGUF:MiniCPM4.1-8B-Q4_K_M.gguf",
        "ebb834d0ad9acfa98bd16bc963ec51be5f7e08c1",
        "9d2ffb9145bf7a88ddb94b2542b42d925293666c42962aa158eeb62fc9708654",
    ),
    "LFM2.5-8B-A1B-HRX": (
        "LFM2.5-8B-A1B",
        "LiquidAI/LFM2.5-8B-A1B-GGUF:LFM2.5-8B-A1B-Q4_K_M.gguf",
        "49c14831707011e64d70b2ebd8462ba08d608434",
        "4923ec14f06b968b74d663e5949867d2d9c3bf13a20b8be1a9f9af39989b2bb0",
    ),
    "LFM2-8B-A1B-HRX": (
        "LFM2-8B-A1B-GGUF",
        "LiquidAI/LFM2-8B-A1B-GGUF:LFM2-8B-A1B-Q4_K_M.gguf",
        "145e98524a2ed11d35a45e0080febcee063749b6",
        "d2185b22630fc68043dac7182f12e86e5ad14990229a90b6c9ad3f4421ddaf82",
    ),
    "DeepSeek-Qwen3-8B-HRX": (
        "DeepSeek-Qwen3-8B-GGUF",
        "unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF:DeepSeek-R1-0528-Qwen3-8B-Q4_1.gguf",
        "eb48357c179d34dbf515983f798dfb8752a0f261",
        "a06b2a5256eaaeeb3f1b66d6a36c68bb8600d0ad5560ad7565218e0f4e5b10c0",
    ),
    "Qwen3-14B-HRX": (
        "Qwen3-14B-GGUF",
        "unsloth/Qwen3-14B-GGUF:Qwen3-14B-Q4_0.gguf",
        "a04a82c4739b3ef5fa6da7d10261db2c67dd1985",
        "009f54ffc8d8082e7921139924229d4deea61c9174a0a357d91384bd299ff78e",
    ),
    "gpt-oss-20b-HRX": (
        "gpt-oss-20b-GGUF",
        "unsloth/gpt-oss-20b-GGUF:gpt-oss-20b-Q4_K_M.gguf",
        "d449b42d93e1c2c7bda5312f5c25c8fb91dfa9b4",
        "c27536640e410032865dc68781d80a08b98f8db5e93575919af8ccc0568aeb4f",
    ),
    "LFM2-24B-A2B-HRX": (
        "LFM2-24B-A2B-GGUF",
        "LiquidAI/LFM2-24B-A2B-GGUF:LFM2-24B-A2B-Q4_K_M.gguf",
        "6247d03b87c27c05a258feb5acdfb4d5efbf0bd8",
        "eb4d2d4d4e61b795726c2f526c4434ca6bc725ad7a783691b58681f025cf58f2",
    ),
    "granite-4.0-h-tiny-HRX": (
        "granite-4.0-h-tiny-GGUF",
        "unsloth/granite-4.0-h-tiny-GGUF:granite-4.0-h-tiny-Q4_K_M.gguf",
        "56b37fdc52891304726c4a0a8b140dd1fc1582d5",
        "d9baffe0c4c061e699ddeb8a51271f1e1bab29579a27ad3f213bf621a30b24ee",
    ),
    "Playable1-HRX": (
        "Playable1-GGUF",
        "playable/Playable1-GGUF:Playable1-q4_k_m.gguf",
        "4763506d9ce9e6487eac5d9459f50561c01c40fd",
        "52e8125c08b55cf37f48488640295c1f4bfd62f0814677368ff1a594d167d2e8",
    ),
    "gpt-oss-20b-mxfp4-HRX": (
        "gpt-oss-20b-mxfp4-GGUF",
        "ggml-org/gpt-oss-20b-GGUF:gpt-oss-20b-MXFP4.gguf",
        "41e8a94d15d62070b36cf4553a0250717ecf46b8",
        "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901",
    ),
    "Qwen3-Embedding-0.6B-HRX": (
        "Qwen3-Embedding-0.6B-GGUF",
        "Qwen/Qwen3-Embedding-0.6B-GGUF:Qwen3-Embedding-0.6B-Q8_0.gguf",
        "370f27d7550e0def9b39c1f16d3fbaa13aa67728",
        "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439",
    ),
    "nomic-embed-text-v2-moe-HRX": (
        "nomic-embed-text-v2-moe-GGUF",
        "nomic-ai/nomic-embed-text-v2-moe-GGUF:nomic-embed-text-v2-moe.Q8_0.gguf",
        "ffbcf4c99e5d617dda10ec8c0e9f75754b0cbb80",
        "06e7a7e594a26985523c18383aba4aad39fe6e14f08ffc6ab5b554e1ccdc3cff",
    ),
    "Devstral-Small-2507-HRX": (
        "Devstral-Small-2507-GGUF",
        "mistralai/Devstral-Small-2507_gguf:Devstral-Small-2507-Q4_K_M.gguf",
        "ee2f0c00c5c86862f471fbf533268cf01b80d4a6",
        "1bcc2b1b7b7ea3168ba2dbe782432c464f2240598bd193930122c41b117c1796",
    ),
    "GLM-4.7-Flash-HRX": (
        "GLM-4.7-Flash-GGUF",
        "unsloth/GLM-4.7-Flash-GGUF:GLM-4.7-Flash-UD-Q4_K_XL.gguf",
        "0d32489ecb9db6d2a4fc93bd27ef01519f95474d",
        "b0d4fbc1211f891b4cfbf2a497160bfe06a49412420068904d426b7a13f4ba7f",
    ),
    "K2-Horizon-32B-HRX": (
        "K2-Horizon-32B-GGUF",
        "IFM/K2-Horizon-32B-GGUF:K2-Horizon-32B-Q4_K_M.gguf",
        "3b21146ff5b0b226b2104dc293a1796e32e3df9f",
        "a7736a63cdf2b90a27a7b7920ae7d3bf2d2db1b411ac659411729d7447d066c8",
    ),
    "Qwen3-VL-4B-Instruct-HRX": (
        "Qwen3-VL-4B-Instruct-GGUF",
        "Qwen/Qwen3-VL-4B-Instruct-GGUF:Qwen3VL-4B-Instruct-Q4_K_M.gguf",
        "1cd86afb9a95c410a6038ab3b40d8b578c892266",
        "66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a",
    ),
    "Gemma-3-4b-it-HRX": (
        "Gemma-3-4b-it-GGUF",
        "ggml-org/gemma-3-4b-it-GGUF:gemma-3-4b-it-Q4_K_M.gguf",
        "d0976223747697cb51e056d85c532013931fe52e",
        "882e8d2db44dc554fb0ea5077cb7e4bc49e7342a1f0da57901c0802ea21a0863",
    ),
    "Gemma-4-E2B-it-HRX": (
        "Gemma-4-E2B-it-GGUF",
        "unsloth/gemma-4-E2B-it-GGUF:gemma-4-E2B-it-Q4_K_M.gguf",
        "0314792d7f1f7e229411f620751375812bb9faf2",
        "740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8",
    ),
    "Gemma-4-E4B-it-HRX": (
        "Gemma-4-E4B-it-GGUF",
        "unsloth/gemma-4-E4B-it-GGUF:gemma-4-E4B-it-Q4_K_M.gguf",
        "bfc15c382204943c3a8fff0c750b94ae2364d7a3",
        "85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87",
    ),
    "Ornith-1.5-9B-HRX": (
        "Ornith-1.5-9B-GGUF",
        "ornith-ai/Ornith-1.5-9B-GGUF:Ornith-1.5-9B-Q4_K_M.gguf",
        "abdd624b12ebf020b767fff532ff44fe552b28c3",
        "70c112196e0b7023803c9762752e46d29e612a92c83f995bc3ba1ceb07e8fab6",
    ),
}

# Rows whose GGUF carries a host-side table the runtime does not put on the GPU. For these the proof's step 1
# ("GPU memory grows by more than the GGUF's size") is not the right check - it is about proving the weights the
# runtime PLACES on the GPU are there - and the adjusted check is "growth >= the weights the runtime places on the
# GPU" (file minus the host-side table). Orchestrator decision 2026-12-16 for Gemma-4-E2B-it-HRX, whose file (2,963
# MiB) carries `per_layer_token_embd.weight` (1,540 MiB Q5_K), the Gemma "effective 2B" per-layer token-embedding
# row-lookup table that stays on the host by design; the other 1,408 MiB (Q4_K 1,070 + Q6_K 205 + F32 106 + BF16 26)
# are the weights on the GPU and the measured growth is 2,274 MiB (169 -> 2,443 after three requests).
# row -> (host-side tensor name, file MiB, tensor-bytes MiB, host-side table MiB, non-PLE weights MiB, measured GPU
# growth MiB). The file and the tensor bytes differ by ~15 MiB of header/metadata (2,963 vs 2,948), so the adjusted
# arithmetic is tensor bytes minus the host-side table = the weights the runtime places on the GPU.
HOST_SIDE_TABLE_ROWS = {
    "Gemma-4-E2B-it-HRX": ("per_layer_token_embd", 2963, 2948, 1540, 1408, 2274),
    # E4B: same architecture, larger table - file 4,747 MiB, tensors 4,732, PLE 1,848 Q5_K, non-PLE 2,884, growth 3,229.
    "Gemma-4-E4B-it-HRX": ("per_layer_token_embd", 4747, 4732, 1848, 2884, 3229),
}

failures = []


def check(name, ok, detail=""):
    print(
        "[%s] %s%s"
        % (
            "PASS" if ok else "FAIL",
            name,
            (" -- " + detail) if detail and not ok else "",
        )
    )
    if not ok:
        failures.append(name)


def main():
    cat = json.load(open(CATALOGUE))
    proofs = open(PROOFS).read()
    for row, (sib, ckpt, rev, sha) in ROWS.items():
        e = cat.get(row)
        check(row + " present", e is not None)
        if e is None:
            continue
        check(row + " recipe", e.get("recipe") == "llamacpp-hrx", e.get("recipe"))
        check(
            row + " checkpoint",
            e.get("checkpoint") == ckpt,
            "%s != %s" % (e.get("checkpoint"), ckpt),
        )
        check(row + " size", isinstance(e.get("size"), (int, float)) and e["size"] > 0)
        s = cat.get(sib)
        check(row + " sibling " + sib, s is not None and s.get("recipe") == "llamacpp")
        if s is not None:
            extra = set(e.get("labels", [])) - set(s.get("labels", []))
            check(
                row + " labels from sibling",
                not extra,
                "not on the sibling: %s" % sorted(extra),
            )
        if "mmproj" not in e:
            check(
                row + " no vision label without mmproj",
                "vision" not in e.get("labels", []),
            )
        check(row + " not suggested", e.get("suggested") is False)
        check(row + " proof row", ("| " + row + " |") in proofs)
        check(row + " revision pinned", rev in proofs)
        check(row + " sha256 pinned", sha in proofs)
    # The two defects found in review, as arms so neither can come back.
    # 1) no two llamacpp-hrx rows may share a checkpoint: a second HRX row for the same file under another name is a
    #    duplicate, and that is what SmolLM3-3B-HRX was (SmolLM3-3B-128K-HRX already carried that checkpoint).
    by_ckpt = {}
    for k, v in cat.items():
        ck = v.get("checkpoint")
        if ck:
            by_ckpt.setdefault(ck, []).append((k, v))
    dupes = sorted(
        (ck, [k for k, _ in rows]) for ck, rows in by_ckpt.items()
        if sum(1 for k, v in rows if v.get("recipe") == "llamacpp-hrx") > 1
    )
    check("no two llamacpp-hrx rows share a checkpoint", not dupes, str(dupes[:3]))
    # 2) a row this test pins takes its `size` from the FILE, not from the parameter count: where another row carries
    #    the same checkpoint, the two sizes must agree (within rounding of two decimals). Scoped to ROWS because the
    #    catalogue's older llamacpp-hrx rows do not all follow this (measured: 8 of them differ from their sibling,
    #    some by rounding, some by a different file) - that is a catalogue question, not a change this PR makes.
    for name in ROWS:
        v = cat.get(name) or {}
        ck = v.get("checkpoint")
        others = [(k, o) for k, o in by_ckpt.get(ck, []) if k != name and o.get("recipe") != "llamacpp-hrx"]
        if not others:
            continue
        sib = others[0][1]
        if "mmproj" in sib:
            # A vision sibling's size is its model file PLUS the mmproj (the catalogue's convention, measured: e.g.
            # MiniCPM-V-4.6-GGUF 1.64 = 0.53 + 1.11). An HRX row carries no mmproj, so the two legitimately differ -
            # asserting equality here is what made #94 "fix" four correct sizes into the file alone.
            check(
                name + " is smaller than its vision sibling (mmproj counts there)",
                isinstance(v.get("size"), (int, float)) and v["size"] < sib.get("size", 0),
                "%r vs %r" % (v.get("size"), sib.get("size")),
            )
        else:
            check(
                name + " size matches the non-vision sibling with the same checkpoint",
                any(isinstance(o.get("size"), (int, float)) and abs(o["size"] - v.get("size", -1)) <= 0.01
                    for _, o in others),
                "size %r vs %r" % (v.get("size"), [(k, o.get("size")) for k, o in others][:3]),
            )

    # size = the row's files: a vision row carries the projector, so its size is the model plus the mmproj (measured
    # from the Hub API; the pinned upstream rows follow the same rule). This is the arm engine#4494's review asked
    # for, and it is what lemonade#94 broke.
    for row, (model_bytes, mmproj_bytes) in MMPROJ_SIZES.items():
        e = cat.get(row) or {}
        want = (model_bytes + mmproj_bytes) / 1e9
        check(
            row + " size is the model file plus its mmproj",
            isinstance(e.get("size"), (int, float)) and abs(e["size"] - want) <= 0.005,
            "size %r vs %r GB" % (e.get("size"), round(want, 3)),
        )
        check(row + " carries an mmproj", "mmproj" in e)

    # A row whose GGUF carries a host-side table: the adjusted memory check, keyed with its numbers so a second such
    # row cannot skip it.
    for row, (tensor, file_mib, tensor_mib, table_mib, non_ple_mib, growth_mib) in HOST_SIDE_TABLE_ROWS.items():
        check(row + " in ROWS", row in ROWS)
        check(
            row + " host-side table arithmetic",
            tensor_mib <= file_mib and tensor_mib - table_mib == non_ple_mib,
            "%d (tensor bytes) - %d != %d (file %d)" % (tensor_mib, table_mib, non_ple_mib, file_mib),
        )
        check(
            row + " adjusted memory check (growth >= weights on the GPU)",
            growth_mib >= non_ple_mib,
            "growth %d MiB < non-PLE weights %d MiB" % (growth_mib, non_ple_mib),
        )
        for what, needle in (
            ("tensor name", tensor),
            ("table MiB", "{:,}".format(table_mib)),
            ("non-PLE weights MiB", "{:,}".format(non_ple_mib)),
            ("measured growth MiB", "{:,}".format(growth_mib)),
        ):
            check(row + " proofs page records the " + what, needle in proofs)

    print("%d checks failed, %d rows" % (len(failures), len(ROWS)))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
