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
"""The catalogue rows engine#3741 adds, plus a CPU load check for each one.

`src/cpp/resources/server_models.json` is the model list the appliance serves. The `onebit` rows are
ours: a checkpoint our engine loads, not someone else's backend. engine#3741 asked for the ten most
downloaded catalogue GGUFs that were offered only on upstream `llamacpp` and whose architecture our
llama.cpp already registers. The rows were picked by, in order: keep `llamacpp` rows only; keep the ones
whose GGUF `general.architecture` the fork registers (read from the file header, not guessed); drop the
families that already have a row on a route we own (`loom`, `ryzenai-llm`, `llamacpp-hrx`, `rocmfpx`,
`onebit`); drop the any-to-any models, whose audio tower is not a route we serve; one row per model where
two catalogue entries share a checkpoint (gpt-oss-120b); then rank by Hugging Face 30-day downloads. This
test pins two things:

  1. **the rows are there and well formed** -- our naming, a `repo` or `repo:variant` checkpoint, a
     kind label, a size, `suggested` unset (nothing is advertised as a sweet spot without a measured
     ladder at the 95 % same-top-1 bar, engine rule);
  2. **each one loads and answers on the CPU** -- opt-in, because the files are 3 GB to 78 GB and CI has
     neither the disk nor the bandwidth:

         python3 test/test_onebit_catalogue_rows.py \\
             --smoke-dir ~/models/3741 --llama build/bin/llama-cli

     Without --smoke-dir the smoke rows print SKIP with the reason, so a plain run is a catalogue check
     and a run with a directory of the files is a CPU load check.

     **It is not the onebit-route proof.** It loads the same file a served `llamacpp` row already loads,
     with `llama-cli`, so it stays green even if the `onebit` route refuses the model -- and a strict
     placement load is exactly what refuses. The route proof is the protocol in
     `docs/dev/onebit-catalog-proofs.md` (`lemonade load NAME --onebit hrx`); until a row has one it is
     recorded there as added and not proven, not claimed as proven here.

The ten files the rows name (basename in --smoke-dir):

    Qwen3.5-27B-UD-Q4_K_XL.gguf                       Qwen3.5-27B-1bit
    Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf                Qwen2.5-VL-3B-Instruct-1bit
    gemma-3-4b-it-Q4_K_M.gguf                         Gemma-3-4b-it-1bit
    DeepSeek-R1-0528-Qwen3-8B-Q4_1.gguf               DeepSeek-Qwen3-8B-1bit
    LFM2.5-8B-A1B-Q4_K_M.gguf                         LFM2.5-8B-A1B-1bit
    LFM3-VL-2B-Q4_K_M.gguf                            LFM3-VL-2B-1bit
    Qwen3-Next-80B-A3B-Instruct-UD-Q4_K_XL.gguf       Qwen3-Next-80B-A3B-Instruct-1bit
    Qwen3-Coder-Next-MXFP4_MOE.gguf                   Qwen3-Coder-Next-1bit
    gpt-oss-120b-MXFP4.gguf                           gpt-oss-120b-mxfp4-1bit
    Qwen3.5-122B-A10B-UD-Q4_K_XL-00001-of-00003.gguf  Qwen3.5-122B-A10B-1bit (all three shards beside it)
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CATALOGUE = os.path.join(HERE, "..", "src", "cpp", "resources", "server_models.json")

# engine#3741: id -> the file the row's checkpoint resolves to (basename, as it lands in --smoke-dir)
NEW_ROWS = {
    "Qwen3.5-27B-1bit": "Qwen3.5-27B-UD-Q4_K_XL.gguf",
    "Qwen2.5-VL-3B-Instruct-1bit": "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
    "Gemma-3-4b-it-1bit": "gemma-3-4b-it-Q4_K_M.gguf",
    "DeepSeek-Qwen3-8B-1bit": "DeepSeek-R1-0528-Qwen3-8B-Q4_1.gguf",
    "LFM2.5-8B-A1B-1bit": "LFM2.5-8B-A1B-Q4_K_M.gguf",
    "LFM3-VL-2B-1bit": "LFM3-VL-2B-Q4_K_M.gguf",
    "Qwen3-Next-80B-A3B-Instruct-1bit": "Qwen3-Next-80B-A3B-Instruct-UD-Q4_K_XL.gguf",
    "Qwen3-Coder-Next-1bit": "Qwen3-Coder-Next-MXFP4_MOE.gguf",
    "gpt-oss-120b-mxfp4-1bit": "gpt-oss-120b-MXFP4.gguf",
    "Qwen3.5-122B-A10B-1bit": "Qwen3.5-122B-A10B-UD-Q4_K_XL-00001-of-00003.gguf",
}

# All ten are the same checkpoint as a row the catalogue already serves: checkpoint, mmproj, labels and
# size are copied from that row rather than re-invented, so a quant directory or a shard set is named the
# way the served row names it (`repo:Q4_K_M`, `repo:UD-Q4_K_XL`) instead of pinning a file inside it, and
# no row can advertise a label its sibling does not or drop one it has.
SIBLING = {
    "Qwen3.5-27B-1bit": "Qwen3.5-27B-GGUF",
    "Qwen2.5-VL-3B-Instruct-1bit": "Qwen2.5-VL-3B-Instruct-GGUF",
    "Gemma-3-4b-it-1bit": "Gemma-3-4b-it-GGUF",
    "DeepSeek-Qwen3-8B-1bit": "DeepSeek-Qwen3-8B-GGUF",
    "LFM2.5-8B-A1B-1bit": "LFM2.5-8B-A1B",
    "LFM3-VL-2B-1bit": "LFM3-VL-2B-GGUF",
    "Qwen3-Next-80B-A3B-Instruct-1bit": "Qwen3-Next-80B-A3B-Instruct-GGUF",
    "Qwen3-Coder-Next-1bit": "Qwen3-Coder-Next-GGUF",
    "gpt-oss-120b-mxfp4-1bit": "gpt-oss-120b-mxfp-GGUF",
    "Qwen3.5-122B-A10B-1bit": "Qwen3.5-122B-A10B-GGUF",
}

# engine#3741, second tranche: the rest of the arch-registered `llamacpp` rows that neither an
# any-to-any checkpoint (Omni, MiniCPM-o: the audio tower is not a route we serve), an embedding or a
# classification model, nor a checkpoint another row already covers. Every one of them is the same
# checkpoint as a served row, so checkpoint, mmproj and labels are copies and the test enforces that;
# id -> (the served row, the file the CPU load check loads, "" when it is not downloaded here).
REST = {
    "K2-Horizon-0.9B-1bit": ("K2-Horizon-0.9B-GGUF", "K2-Horizon-1B-Q4_K_M.gguf"),
    "K2-Horizon-3.7B-1bit": ("K2-Horizon-3.7B-GGUF", "K2-Horizon-4B-Q4_K_M.gguf"),
    "K2-Horizon-7B-1bit": ("K2-Horizon-7B-GGUF", "K2-Horizon-7B-Q4_K_M.gguf"),
    "K2-Horizon-32B-1bit": ("K2-Horizon-32B-GGUF", "K2-Horizon-32B-Q4_K_M.gguf"),
    "K2-Horizon-MoVA-36B-A4B-1bit": ("K2-Horizon-MoVA-36B-A4B-GGUF", "K2-Horizon-MoVA-36B-A4B-Q4_K_M.gguf"),
    "Qwen2.5-Coder-32B-Instruct-1bit": ("Qwen2.5-Coder-32B-Instruct-GGUF", "Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf"),
    "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-1bit": ("NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF", "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL.gguf"),
    "Nemotron-3-Nano-30B-A3B-1bit": ("Nemotron-3-Nano-30B-A3B-GGUF", "Nemotron-3-Nano-30B-A3B-UD-Q4_K_XL.gguf"),
    "Llama-4-Scout-17B-16E-Instruct-1bit": ("Llama-4-Scout-17B-16E-Instruct-GGUF", "Llama-4-Scout-17B-16E-Instruct-Q4_K_S.gguf"),
    "GLM-4.5-Air-UD-Q4K-XL-1bit": ("GLM-4.5-Air-UD-Q4K-XL-GGUF", "GLM-4.5-Air-UD-Q4_K_XL-00001-of-00004.gguf"),
    "MiniCPM-V-4-1bit": ("MiniCPM-V-4-GGUF", "ggml-model-Q4_K_M.gguf"),
    "MiniCPM-V-4.5-1bit": ("MiniCPM-V-4.5-GGUF", "MiniCPM-V-4_5-Q4_K_M.gguf"),
    "MiniCPM4-8B-1bit": ("MiniCPM4-8B-GGUF", "MiniCPM4-8B-Q4_K_M.gguf"),
    "MiniCPM4.1-8B-1bit": ("MiniCPM4.1-8B-GGUF", "MiniCPM4.1-8B-Q4_K_M.gguf"),
    "LFM2-8B-A1B-1bit": ("LFM2-8B-A1B-GGUF", "LFM2-8B-A1B-Q4_K_M.gguf"),
    "LFM2-24B-A2B-1bit": ("LFM2-24B-A2B-GGUF", "LFM2-24B-A2B-Q4_K_M.gguf"),
    "granite-4.0-h-tiny-1bit": ("granite-4.0-h-tiny-GGUF", "granite-4.0-h-tiny-Q4_K_M.gguf"),
    "Devstral-Small-2507-1bit": ("Devstral-Small-2507-GGUF", "Devstral-Small-2507-Q4_K_M.gguf"),
    "Cogito-v2-llama-109B-MoE-1bit": ("Cogito-v2-llama-109B-MoE-GGUF", "Cogito-v2-preview-llama-109B-MoE-Q4_K_M.gguf"),
    "Playable1-1bit": ("Playable1-GGUF", "Playable1-q4_k_m.gguf"),
}

KINDS = {"chat", "embeddings", "reranking"}
# every label the catalogue uses, sorted, so a row cannot carry one the catalogue does not know -- and a
# served row that invents a new one fails `the catalogue's own label vocabulary is all in LABELS` below
# instead of silently widening this set
LABELS = {"3d", "audio-generation", "chat", "chat-transcription", "classification", "coding", "custom",
          "dflash", "edit", "embeddings", "hot", "image", "image-to-video", "llamacpp", "mtp",
          "on-demand", "realtime-transcription", "reasoning", "reranking", "systemone", "tool-calling",
          "transcription", "tts", "upscaling", "video", "vision", "voice-design", "zero-shot"}

failures = []
skips = []


def check(name, ok, detail=""):
    print("[%s] %s%s" % ("PASS" if ok else "FAIL", name, (" -- " + detail) if detail and not ok else ""))
    if not ok:
        failures.append(name)


def skip(name, why):
    print("[SKIP] %s -- %s" % (name, why))
    skips.append(name)


def rows(catalogue):
    return {k: v for k, v in catalogue.items()
            if isinstance(v, dict) and v.get("recipe") == "onebit"}


def static_checks(catalogue):
    one = rows(catalogue)
    check("the catalogue holds onebit rows at all", bool(one), "%d" % len(one))
    missing = [k for k in NEW_ROWS if k not in one]
    check("every engine#3741 row is in the catalogue", not missing, ", ".join(missing))

    # only this PR's rows: `flint-40b-a2.5b` predates the -1bit rule and is not renamed here
    bad_name = [k for k in NEW_ROWS if not k.endswith("-1bit")]
    check("every engine#3741 row is named -1bit", not bad_name, ", ".join(bad_name))

    bad_ck = []
    for k, v in one.items():
        ck = v.get("checkpoint")
        if ck is None and isinstance(v.get("checkpoints"), dict):
            ck = v["checkpoints"].get("main")
        if not isinstance(ck, str) or " " in ck:
            bad_ck.append(k)
            continue
        repo, _, variant = ck.partition(":")
        if repo.count("/") != 1 or not all(repo.split("/")):
            bad_ck.append(k)
        if variant and not variant.lower().endswith(".gguf") and k in NEW_ROWS and k not in SIBLING:
            # a quant tag is allowed upstream (`Q4_K_M`), but one we write names the file -- unless the
            # row copies a served sibling's string, which is checked below
            bad_ck.append(k)
    check("every onebit checkpoint is a repo or repo:variant", not bad_ck, ", ".join(bad_ck))

    diffs = []
    for mid, sibling in SIBLING.items():
        mine, theirs = one.get(mid), catalogue.get(sibling)
        if not mine or not theirs:
            diffs.append("%s: no %s to copy" % (mid, sibling))
            continue
        # the served row's own strings, field by field: a checkpoint renamed underneath a sibling, a
        # dropped label and a moved size all surface here
        for field in ("checkpoint", "mmproj", "labels", "size"):
            if mine.get(field) != theirs.get(field):
                diffs.append("%s.%s: %r vs %r" % (mid, field, mine.get(field), theirs.get(field)))
    check("every engine#3741 row copies its served row's checkpoint, mmproj, labels and size",
          not diffs, "; ".join(diffs))

    bad_lab = [k for k, v in one.items()
               if not isinstance(v.get("labels"), list) or not v["labels"]
               or not set(v["labels"]) & KINDS or set(v["labels"]) - LABELS]
    check("every onebit row names a kind and only known labels", not bad_lab, ", ".join(bad_lab))

    used = sorted({l for r in catalogue.values() if isinstance(r, dict) for l in (r.get("labels") or [])})
    unknown = [l for l in used if l not in LABELS]
    check("the catalogue's own label vocabulary is all in LABELS", not unknown, ", ".join(unknown))

    bad_size = [k for k, v in one.items()
                if not isinstance(v.get("size"), (int, float)) or v["size"] <= 0]
    check("every onebit row has a positive size in GB", not bad_size, ", ".join(bad_size))

    suggested = [k for k in NEW_ROWS if one.get(k, {}).get("suggested")]
    check("no engine#3741 row claims `suggested` without a measured ladder", not suggested, ", ".join(suggested))

    cks = [one[k]["checkpoint"] for k in NEW_ROWS if k in one]
    dups = sorted({c for c in cks if cks.count(c) > 1})
    check("the engine#3741 rows point at ten different files", not dups, ", ".join(dups))

    missing = [k for k in REST if k not in one]
    check("every second-tranche row is in the catalogue", not missing, ", ".join(missing))

    copies = []
    for mid, (served_row, _) in REST.items():
        mine, theirs = one.get(mid), catalogue.get(served_row)
        if not mine or not theirs:
            copies.append("%s: no %s to copy" % (mid, served_row))
            continue
        for field in ("checkpoint", "mmproj", "labels"):
            if mine.get(field) != theirs.get(field):
                copies.append("%s.%s: %r vs %r" % (mid, field, mine.get(field), theirs.get(field)))
        if abs(float(mine.get("size") or 0) - float(theirs.get("size") or 0)) > 0.1:
            copies.append("%s.size: %r vs %r" % (mid, mine.get("size"), theirs.get("size")))
        if mine.get("recipe") != "onebit" or mine.get("suggested"):
            copies.append("%s: recipe %r, suggested %r" % (mid, mine.get("recipe"), mine.get("suggested")))
    check("every second-tranche row copies its served row", not copies, "; ".join(copies))

    ours = [one[k] for k in list(NEW_ROWS) + list(REST) if k in one]
    cks = [r.get("checkpoint") for r in ours]
    dups = sorted({c for c in cks if cks.count(c) > 1})
    check("no two engine#3741 rows pull the same file", not dups, ", ".join(dups))


def smoke_dir_files(one, smoke_dir):
    """The files each new row's checkpoint resolves to, the first shard for a sharded file."""
    found = {}
    files = dict(NEW_ROWS)
    files.update({mid: fn for mid, (_, fn) in REST.items() if fn})
    for mid, base in files.items():
        p = os.path.join(smoke_dir, base)
        found[mid] = (p if os.path.exists(p) else None, base)
        ck = one.get(mid, {}).get("checkpoint", "")
        want = ck.partition(":")[2]
        if want and want.lower().endswith(".gguf") and want.rsplit("/", 1)[-1] != base:
            check("%s: the test's file name matches the row" % mid, False,
                  "%r vs %r" % (base, want.rsplit("/", 1)[-1]))
    return found


def smoke(one, smoke_dir, llama):
    found = smoke_dir_files(one, smoke_dir)
    for mid, (path, base) in found.items():
        name = "CPU load check: %s" % mid
        if not path:
            skip(name, "no %s in %s" % (base, smoke_dir))
            continue
        # one ceiling for a 3 GB file would call a 78 GB three-shard model "timed out" over a size that
        # is the model, not the load: 300 s plus 40 s per GB leaves the small files the same budget
        size = float((one.get(mid) or {}).get("size") or 0)
        timeout = int(300 + 40 * size)
        # -c 4096: a 128k-trained model would otherwise size its KV cache from the file and the
        # check would be measuring the box's RAM, not whether the checkpoint loads
        cmd = [llama, "-m", path, "-p", "The capital of France is", "-n", "8",
               "--temp", "0", "-s", "1", "-st", "-c", "4096"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            check(name, False, "timed out after %d s" % timeout)
            continue
        out = (r.stdout or "") + (r.stderr or "")
        low = out.lower()
        # a working model can print the word "error" in its own text (a prompt echo, a warning), so this
        # is the exit code plus llama.cpp's own failure lines, not a substring hunt over the transcript
        broke = [m for m in ("failed to load", "error loading", "failed to allocate",
                             "unknown model architecture", "error: unable to") if m in low]
        ok = r.returncode == 0 and not broke
        detail = "rc=%d%s" % (r.returncode, ("; " + ", ".join(broke)) if broke else "")
        tail = " ".join(out.split()[-12:]) if out else "(no output)"
        check(name, ok, "%s; ...%s" % (detail, tail[-200:]))


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke-dir", help="directory holding the files; enables the CPU load check")
    ap.add_argument("--llama", default="llama-cli", help="llama-cli to smoke with (default: from PATH)")
    ap.add_argument("--cli-binary", help="accepted for the CI matrix's shared arguments; unused")
    a = ap.parse_args(argv)

    with open(CATALOGUE, encoding="utf-8") as f:
        catalogue = json.load(f)
    one = rows(catalogue)
    static_checks(catalogue)

    if not a.smoke_dir:
        for mid in NEW_ROWS:
            skip("CPU load check: %s" % mid, "no --smoke-dir (the files are 3-78 GB; see the docstring)")
    elif not shutil.which(a.llama) and not os.path.exists(a.llama):
        check("the smoke binary exists", False, a.llama)
    else:
        smoke(one, a.smoke_dir, a.llama)

    print("\n%d checks failed, %d skipped, %d onebit rows"
          % (len(failures), len(skips), len(one)))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
