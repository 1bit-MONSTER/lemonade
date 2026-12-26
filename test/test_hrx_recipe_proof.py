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
  - LEGACY is empty: all 29 rows that already carried `llamacpp-hrx` before the engine#3741 recipe
    assignment (#116, 6ea497a4) have since gained proof entries in the proofs page and left this list;
    the list is frozen here, not proven by this test.
  - PENDING are the rows #116 switched to `llamacpp-hrx` that stay on it pending a direct `lemond`
    proof entry each; they are NOT covered by the proof gate yet. `K2-Horizon-MoVA-36B-A4B-GGUF`,
    `Nemotron-3-Nano-30B-A3B-GGUF`, `Qwen3.6-27B-MTP-GGUF`, `Qwen3.6-27B-GGUF`, `Qwen3-Next-80B-A3B-Instruct-GGUF`,
    `Qwen3-Coder-Next-GGUF`, `gpt-oss-120b-GGUF`, `Gemma-4-31B-it-GGUF`, `Qwen3.6-35B-A3B-GGUF`,
    `Qwen3.6-35B-A3B-MTP-GGUF`, `Ornith-1.5-35B-A3B-GGUF`, `Gemma-4-26B-A4B-it-GGUF` and `Qwen4-35B-A3B-GGUF` passed their proofs (`Qwen3-Next-80B-A3B-Instruct-GGUF` on the package of
    2026-12-16 20:18Z, engine `a6c9f5e5`, llama.cpp `ba31314c12fb`; `Qwen3-Coder-Next-GGUF`, `gpt-oss-120b-GGUF`, `Muse-Glimmer-30B-GGUF`, `Flint-GGUF`, `Gemma-4-31B-it-GGUF`, `Qwen3.6-35B-A3B-GGUF`, `Qwen3.6-35B-A3B-MTP-GGUF`, `Ornith-1.5-35B-A3B-GGUF` and `Gemma-4-26B-A4B-it-GGUF` on the DL=ON
    package of 2026-12-17, engine `1b02c13a`, llama.cpp `0d405c59`; `Qwen3.6-27B-GGUF` and `Gemma-4-12B-it-GGUF` at `0d405c59` too);
    `Qwen4-35B-A3B-GGUF` passed on the installed package of 2026-12-18, engine `e4957ae2`, llama.cpp `e73d0230d8`;
    `Qwen3.5-122B-A10B-GGUF` passed on the installed package of 2026-12-20, engine `0f52fc4c`, llama.cpp `f8c98e95`;
    `Qwen3.5-122B-A10B-MTP-GGUF` passed on the installed package of 2026-12-20, engine `abb4f8dc`, llama.cpp
    `0cff47d0`;
    all carry entries in the proofs page (dropped from PENDING).
    `Gemma-4-12B-it-MTP-GGUF` failed its load (its MTP head is a separate draft GGUF, which the
    `llamacpp-hrx` launch did not pass) and was moved back to `llamacpp` in REVERTED; after Lemonade #173
    resolved and passed the separate MTP draft checkpoint, it passed its proof on the installed package of
    2026-12-20, engine `abb4f8dc`, llama.cpp `0cff47d0`, and is returned to `llamacpp-hrx` with its proof entry.
    `Gemma-4-31B-it-MTP-GGUF` was parked on `llamacpp` (2026-12-19) because the `llamacpp-hrx` launch did not
    pass its separate MTP draft GGUF; Lemonade #173 resolved that, and it passed its proof on the installed
    package of 2026-12-20, engine `abb4f8dc`, llama.cpp `0cff47d0` (2026-12-26), and is returned to
    `llamacpp-hrx` with its proof entry (dropped from PARKED).
    `Inkling-2-Mini-GGUF` failed a strict load (`CONT` F16 4-D x 48 and `SOFT_MAX` with an F16 mask x 48
    off HRX, `why=no-matcher`) and was moved back to `llamacpp` in REVERTED; after fork #727 (NVFP4
    4-input `MUL_MAT_ID`, per-head mask softmax, conv snapshot, graph-program-cache kind guard) it passed
    its proof on the installed package of 2026-12-20, engine `abb4f8dc`, llama.cpp `0cff47d0`, and is
    returned to `llamacpp-hrx` with its proof entry.
  - PARKED rows are measured HRX refusals closed for this release (`refused (parked)`): back on upstream
    `llamacpp`, no proof entry, measured reason recorded on the catalogue row (`hrx_status`/`hrx_reason`) and
    in the proofs page. They no longer count as PENDING and do not block engine#3741:
      * `gpt-oss-120b-mxfp-GGUF` — golden 1/20 FAIL at 1.117 nat; exact-F32 arm needs 435 GiB
        (467,316,626,688 B from 116,829,156,672 params) vs 124 GiB RAM / 150 GiB disk floor.
      * `Gemma-4-31B-it-MTP-GGUF` — launch-refused: main GGUF has no MTP tensors (833 tensors, blocks
        0-59) and the `llamacpp-hrx` server omits separate draft checkpoints.
  - The rows #116 switched to `llamacpp-hrx` that fail a direct `lemond` load/golden (engine#3741
    comment 7783942682) are reverted to `llamacpp` in #117 and listed in REVERTED; they return one at a
    time, each with its own proof entry in the proofs page. `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF` passed its re-proof after fork #677 supplied the
    `SSM_SCAN` kernel and engine #4625 pinned it, and is returned to `llamacpp-hrx` with its proof entry. `Qwen3.5-9B-GGUF` passed its re-proof and is
    returned to `llamacpp-hrx` in #119; `Qwen2.5-VL-7B-Instruct-GGUF` passed its re-proof on the 20:18Z
    package (the strict-placement `ggml_abort` is gone) and is returned to `llamacpp-hrx` with its
    proof entry (#121); `Qwen3.5-4B-GGUF` (exit 5 at its proof: `1bit serve` redirected the file to its Loom
    card) passed its re-proof once `lemonade-hrx` passed `--no-loom` (engine #4623) and is returned to
    `llamacpp-hrx` with its proof entry; `Qwen3-Coder-30B-A3B-Instruct-GGUF` (golden FAIL against b1404 alone)
    passed under the dual-reference rule (engine#3741, orchestrator 12-17 11:20 and 13:45) and is returned to
    `llamacpp-hrx` with its proof entry; `Qwen3-VL-8B-Instruct-GGUF` (exit 5: `1bit serve` chose its Loom card)
    passed its re-proof on the installed package once `lemonade-hrx` passed `--no-loom` (engine #4623) and is
    returned to `llamacpp-hrx` with its proof entry.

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
LEGACY = []

# Rows #116 switched to `llamacpp-hrx` that stay on it pending their own proof entry (not gated).
PENDING = []

# Measured HRX refusals closed for this release and parked (engine#3741 owner decision 2026-12-19): back on
# `llamacpp` with the measured reason on the catalogue row; status "refused (parked)". Not pending, not gated.
PARKED = {
    "gpt-oss-120b-mxfp-GGUF": "golden 1/20 FAIL at 1.117 nat; exact-F32 arm needs 435 GiB (467,316,626,688 B from 116,829,156,672 params) vs 124 GiB RAM / 150 GiB disk floor",
}

# Rows reverted by this PR: no proof entry, so they must not carry the recipe.
REVERTED = []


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
    for row, reason in PARKED.items():
        check(row + " is llamacpp (refused parked, no HRX recipe)", d.get(row, {}).get("recipe") == "llamacpp")
        check(row + " is not in the proofs page", row not in proven)
        check(row + " catalogue status is refused (parked)", d.get(row, {}).get("hrx_status") == "refused (parked)")
        check(row + " catalogue carries the measured reason", d.get(row, {}).get("hrx_reason") == reason)

    # Hold the Scout PROVEN WITH STATED ruling in place (engine#3741 7981611578): the entry must carry
    # the stated 19/20 (not rounded to 20/20) and the routing near-tie note.
    scout = re.search(r"^## Llama-4-Scout-17B-16E-Instruct-GGUF proof entry.*?(?=^## |\Z)", proofs, re.M | re.S)
    scout_text = scout.group(0) if scout else ""
    check("Llama-4-Scout entry carries the stated 19/20",
          "PROVEN WITH STATED 19/20" in scout_text and "19/20 stated, not rounded" in scout_text
          and "20/20:" not in scout_text and "20/20 stated" not in scout_text)
    check("Llama-4-Scout entry carries the routing near-tie note", "near-tie" in scout_text)

    for f in failures:
        print("FAIL:", f)
    hrx = sum(1 for v in d.values() if v.get("recipe") == "llamacpp-hrx")
    print("%d checks failed, %d rows (%d proven, %d legacy, %d pending, %d reverted, %d refused (parked), %d gated)" % (
        len(failures), hrx, len(proven & set(d)), len(LEGACY), len(PENDING), len(REVERTED), len(PARKED),
        hrx - len(LEGACY) - len(PENDING)))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
