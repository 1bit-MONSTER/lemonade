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
"""A catalogue row carries `llamacpp-hrx` only when its proof entry exists in `docs/dev/hrx-catalog-proofs.md`.

Scope, stated so the gate is not read as wider than it is:
  - PROVEN rows are the ones with a proof entry in `docs/dev/hrx-catalog-proofs.md` (checked in full by
    `test_hrx_catalogue_rows.py`).
  - LEGACY are the 12 rows that already carried `llamacpp-hrx` before the engine#3741 recipe assignment
    (#116, 6ea497a4) and have no proof entry; they are frozen here, not proven by this test. Seventeen of the
    original 29 have since gained proof entries in the proofs page and left this list.
  - PENDING are the 9 rows #116 switched to `llamacpp-hrx` that stay on it pending a direct `lemond`
    proof entry each; they are NOT covered by the proof gate yet. `K2-Horizon-MoVA-36B-A4B-GGUF`,
    `Nemotron-3-Nano-30B-A3B-GGUF`, `Qwen3.6-27B-MTP-GGUF`, `Qwen3.6-27B-GGUF`, `Qwen3-Next-80B-A3B-Instruct-GGUF`,
    `Qwen3-Coder-Next-GGUF`, `gpt-oss-120b-GGUF`, `Gemma-4-31B-it-GGUF`, `Qwen3.6-35B-A3B-GGUF`,
    `Qwen3.6-35B-A3B-MTP-GGUF` and `Ornith-1.5-35B-A3B-GGUF` passed their proofs (`Qwen3-Next-80B-A3B-Instruct-GGUF` on the package of
    2026-12-16 20:18Z, engine `a6c9f5e5`, llama.cpp `ba31314c12fb`; `Qwen3-Coder-Next-GGUF`, `gpt-oss-120b-GGUF`, `Muse-Glimmer-30B-GGUF`, `Flint-GGUF`, `Gemma-4-31B-it-GGUF`, `Qwen3.6-35B-A3B-GGUF`, `Qwen3.6-35B-A3B-MTP-GGUF` and `Ornith-1.5-35B-A3B-GGUF` on the DL=ON
    package of 2026-12-17, engine `1b02c13a`, llama.cpp `0d405c59`; `Qwen3.6-27B-GGUF` and `Gemma-4-12B-it-GGUF` at `0d405c59` too);
    all carry entries in the proofs page (dropped from PENDING).
    `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF` fails a strict
    load (`SSM_SCAN` x 23 off HRX, `ggml_abort` exit 134) and is moved back to `llamacpp` in REVERTED.
    `Gemma-4-12B-it-MTP-GGUF` fails its load (its MTP head is a separate draft GGUF, which the
    `llamacpp-hrx` launch does not pass) and is moved back to `llamacpp` in REVERTED.
    `Inkling-2-Mini-GGUF` fails a strict load (`CONT` F16 4-D x 48 and `SOFT_MAX` with an F16 mask x 48
    off HRX, `why=no-matcher`) and is moved back to `llamacpp` in REVERTED.
  - The rows #116 switched to `llamacpp-hrx` that fail a direct `lemond` load/golden (engine#3741
    comment 7783942682) are reverted to `llamacpp` in #117 and listed in REVERTED; they return one at a
    time, each with its own proof entry in the proofs page. `Qwen3.5-9B-GGUF` passed its re-proof and is
    returned to `llamacpp-hrx` in #119; `Qwen2.5-VL-7B-Instruct-GGUF` passed its re-proof on the 20:18Z
    package (the strict-placement `ggml_abort` is gone) and is returned to `llamacpp-hrx` with its
    proof entry (#121); `Qwen3.5-4B-GGUF` (exit 5 at its proof: `1bit serve` redirected the file to its Loom
    card) passed its re-proof once `lemonade-hrx` passed `--no-loom` (engine #4623) and is returned to
    `llamacpp-hrx` with its proof entry; `Qwen3-Coder-30B-A3B-Instruct-GGUF` (golden FAIL against b1404 alone)
    passed under the dual-reference rule (engine#3741, orchestrator 12-17 11:20 and 13:45) and is returned to
    `llamacpp-hrx` with its proof entry.

No row outside LEGACY and PENDING may take `llamacpp-hrx` without a proof entry, and a row with a proof
entry in the page that exists in the catalogue must carry the recipe.

    python3 test/test_hrx_recipe_proof.py
"""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CATALOGUE = os.path.join(HERE, "..", "src", "cpp", "resources", "server_models.json")
PROOFS = os.path.join(HERE, "..", "docs", "dev", "hrx-catalog-proofs.md")

# Pre-#116 `llamacpp-hrx` rows with no proof entry (server_models.json at 838e582).
LEGACY = [
    "Bonsai-8B-HRX",
    "Llama-3.2-3B-Instruct-HRX",
    "Meta-Llama-3.1-8B-Instruct-HRX",
    "Mistral-Small-3.2-24B-Instruct-2506-HRX",
    "Qwen3-0.6B-HRX",
    "Qwen3-1.7B-HRX",
    "Qwen3-30B-A3B-Instruct-2507-HRX",
    "Qwen3-4B-HRX",
    "Qwen3.5-0.8B-HRX",
    "Qwen3.5-2B-HRX",
    "Qwen3.5-35B-A3B-HRX",
    "Qwen3.8-27B-HRX",
]

# Rows #116 switched to `llamacpp-hrx` that stay on it pending their own proof entry (not gated).
PENDING = [
    "Cogito-v2-llama-109B-MoE-GGUF",
    "GLM-4.5-Air-UD-Q4K-XL-GGUF",
    "Gemma-4-26B-A4B-it-GGUF",
    "Gemma-4-31B-it-MTP-GGUF",
    "Llama-4-Scout-17B-16E-Instruct-GGUF",
    "Qwen3.5-122B-A10B-GGUF",
    "Qwen3.5-122B-A10B-MTP-GGUF",
    "Qwen4-35B-A3B-GGUF",
    "gpt-oss-120b-mxfp-GGUF",
]

# Rows reverted by this PR: no proof entry, so they must not carry the recipe.
REVERTED = [
    "Gemma-4-12B-it-MTP-GGUF",
    "Qwen3-VL-8B-Instruct-GGUF",
    "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF",
    "Inkling-2-Mini-GGUF",
]


def proven_rows(proofs):
    return set(re.findall(r"^\|\s*([A-Za-z0-9][A-Za-z0-9._+-]*)\s*\|", proofs, re.M))


def main():
    d = json.load(open(CATALOGUE))
    proofs = open(PROOFS).read()
    proven = proven_rows(proofs)
    failures = []
    checked = 0

    def check(what, ok):
        nonlocal checked
        checked += 1
        if not ok:
            failures.append(what)

    for row, v in sorted(d.items()):
        if v.get("recipe") != "llamacpp-hrx":
            continue
        check(row + " llamacpp-hrx has a proof entry", row in proven or row in LEGACY or row in PENDING)
    for row in REVERTED:
        check(row + " is llamacpp (no proof entry)", d.get(row, {}).get("recipe") == "llamacpp")
        check(row + " is not in the proofs page yet", row not in proven)
    for row in sorted(proven):
        if row in d:
            check(row + " proof entry names a llamacpp-hrx row", d[row].get("recipe") == "llamacpp-hrx")
    for row in LEGACY + PENDING:
        check(row + " is still llamacpp-hrx (or moved to the proofs page)", d.get(row, {}).get("recipe") == "llamacpp-hrx" or row in proven)

    for f in failures:
        print("FAIL:", f)
    hrx = sum(1 for v in d.values() if v.get("recipe") == "llamacpp-hrx")
    print("%d checks failed, %d rows (%d proven, %d legacy, %d pending, %d reverted, %d gated)" % (
        len(failures), hrx, len(proven & set(d)), len(LEGACY), len(PENDING), len(REVERTED), hrx - len(LEGACY) - len(PENDING)))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
