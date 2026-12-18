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
"""Exact-F32 tie-break for a quantized-weight row that FAILS the golden first check (engine#3741).

Rule (orchestrator ruling of 2026-12-18 05:45 AST under the owner's delegation; docs/dev/hrx-catalog-proofs.md,
"Quantized-weight rows: the exact-F32 tie-break"):
  - the golden threshold (1.0 nat) against the normal CPU / reference base stays the first check;
  - only when a row fails it, the tie-break base is the same file dequantized to F32, run on the CPU
    (F32 weights x F32 activations);
  - the row passes if HRX is within the threshold of that exact value at every failing position, and the
    report prints all three (HRX, CPU base, exact) per position;
  - no tie-break without a failing position; it is never used to skip the first check.

"Within the threshold of the exact value" is read with the harness's own near-tie measure: at the failing
position, on the shared prefix, the route's token is at most THRESHOLD nat below the exact arm's top token in
the exact arm's distribution.

Input: one JSON file per row, written from the harness's failed result:

    {"row": "<catalogue row>", "threshold_nats": 1.0, "exact_file": "<the F32 GGUF>",
     "positions": [{"prompt": "...", "position": 43, "prefix_ids": [...],   # prompt ids + the common prefix
                    "route_token": 16448, "base_token": 28, "base_name": "cpu-f32",
                    "hrx_top": {"<id>": logprob, ...},      # the route, teacher-forced on prefix_ids
                    "base_top": {"<id>": logprob, ...},     # the first-check base at the same prefix
                    "exact_top": {"<id>": logprob, ...}}]}  # filled by the exact subcommand

    python3 test/hrx_golden_tiebreak.py exact POSITIONS.json --server <llama-server> --gguf <F32.gguf> [--backend-path <libggml-*.so>]
    python3 test/hrx_golden_tiebreak.py check POSITIONS.json
    python3 test/hrx_golden_tiebreak.py --self-test

exact starts the server on the CPU (--device none -ngl 0 -t 4; run it under the box's thermal wrapper) and asks
for the top log-probs of the next token after each prefix_ids. check exits 0 on PASS, 1 on FAIL, 2 when the
tie-break does not apply (no failing position, or a position that passes the first check).
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

# The sampler pinned in the request, as the golden runs pin it on every side.
GREEDY = {
    "temperature": 0,
    "top_k": 1,
    "top_p": 1.0,
    "min_p": 0.0,
    "repeat_penalty": 1.0,
    "frequency_penalty": 0,
    "presence_penalty": 0,
    "cache_prompt": False,
}


class NotApplicable(Exception):
    pass


def as_top(d):
    return {int(k): float(v) for k, v in (d or {}).items()}


def gap_to_top(top, token):
    """Nat from the distribution's top token down to token; None when token is not listed."""
    return (max(top.values()) - top[token]) if top and token in top else None


def fmt_top(top, n=5):
    return (
        " | ".join(
            "%d %.3f" % (t, lp)
            for t, lp in sorted(top.items(), key=lambda x: -x[1])[:n]
        )
        or "(missing)"
    )


def evaluate(doc):
    """-> (passed, report lines). Raises NotApplicable when the tie-break may not be used."""
    thr = float(doc.get("threshold_nats", 1.0))
    positions = doc.get("positions") or []
    if not positions:
        raise NotApplicable(
            "no failing position: the tie-break is not used (the first check decides)"
        )
    lines = [
        "row %s: exact-F32 tie-break, threshold %.1f nat, exact file %s"
        % (doc.get("row", "?"), thr, doc.get("exact_file", "(not named)"))
    ]
    passed = True
    for p in positions:
        route, base_tok = int(p["route_token"]), p.get("base_token")
        hrx, base, exact = (
            as_top(p.get("hrx_top")),
            as_top(p.get("base_top")),
            as_top(p.get("exact_top")),
        )
        base_gap = gap_to_top(base, route)
        if base and base_gap is not None and base_gap <= thr:
            raise NotApplicable(
                "position %s of %r passes the first check (gap %.3f nat to the %s base): "
                "the tie-break is never used to skip it"
                % (
                    p.get("position"),
                    str(p.get("prompt", ""))[:40],
                    base_gap,
                    p.get("base_name", "CPU"),
                )
            )
        exact_gap = gap_to_top(exact, route)
        why = None
        if not hrx or not base or not exact:
            why = "the report cannot print all three (missing: %s)" % ", ".join(
                n for n, t in (("HRX", hrx), ("base", base), ("exact", exact)) if not t
            )
        elif exact_gap is None:
            why = "the route's token is outside the exact arm's listed tokens"
        elif exact_gap > thr:
            why = "the route's token is %.3f nat below the exact arm's top" % exact_gap
        ok = why is None
        passed = passed and ok
        lines.append(
            "position %s, prompt %r: route token %d, base token %s"
            % (p.get("position"), str(p.get("prompt", ""))[:40], route, base_tok)
        )
        lines.append("  HRX       : " + fmt_top(hrx))
        lines.append(
            "  %-10s: %s" % (str(p.get("base_name", "CPU base"))[:10], fmt_top(base))
        )
        lines.append("  exact F32 : " + fmt_top(exact))
        lines.append(
            "  first check: FAIL (%s); exact gap: %s -> %s"
            % (
                (
                    "base gap %.3f nat" % base_gap
                    if base_gap is not None
                    else "route token outside the base's listed tokens"
                ),
                "%.3f nat" % exact_gap if exact_gap is not None else "n/a",
                "PASS" if ok else "FAIL: " + why,
            )
        )
    lines.append(
        "verdict: %s (%d failing position%s)"
        % (
            "PASS" if passed else "FAIL",
            len(positions),
            "" if len(positions) == 1 else "s",
        )
    )
    return passed, lines


def post(url, body, timeout=900):
    req = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def next_top(base, ids, n_probs):
    r = post(
        base + "/completion",
        dict(GREEDY, prompt=ids, n_predict=1, n_probs=n_probs, return_tokens=True),
    )
    cp = r.get("completion_probabilities") or []
    return {t["id"]: t["logprob"] for t in cp[0]["top_logprobs"]} if cp else {}


def fill_exact(doc, server, gguf, backend_path, port, n_probs):
    env = dict(os.environ)
    env.pop("GGML_HRX_STRICT", None)
    if backend_path:
        env["GGML_BACKEND_PATH"] = backend_path
    p = subprocess.Popen(
        [
            server,
            "-m",
            gguf,
            "--device",
            "none",
            "-ngl",
            "0",
            "-t",
            "4",
            "--ctx-size",
            "4096",
            "--port",
            str(port),
            "--parallel",
            "1",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = "http://127.0.0.1:%d" % port
    try:
        for _ in range(900):
            if p.poll() is not None:
                raise RuntimeError(
                    "the exact arm's server exited with %s" % p.returncode
                )
            try:
                with urllib.request.urlopen(base + "/health", timeout=2) as r:
                    if b"ok" in r.read():
                        break
            except Exception:
                time.sleep(1)
        else:
            raise RuntimeError("the exact arm's server did not come up")
        for pos in doc["positions"]:
            pos["exact_top"] = {
                str(k): v for k, v in next_top(base, pos["prefix_ids"], n_probs).items()
            }
    finally:
        p.terminate()
        p.wait(60)
    doc["exact_file"] = os.path.basename(gguf)


def self_test():
    failures = []

    def ok(cond, what):
        if not cond:
            failures.append(what)

    def pos(**kw):
        d = {
            "prompt": "p",
            "position": 43,
            "route_token": 2,
            "base_token": 1,
            "base_name": "cpu-f32",
            "hrx_top": {"2": -0.97, "1": -1.18},
            "base_top": {"1": -0.30, "2": -2.14},
            "exact_top": {"2": -0.97, "1": -1.17},
        }
        d.update(kw)
        return d

    ok(evaluate({"positions": [pos()]})[0], "route = exact top must pass")
    ok(
        evaluate({"positions": [pos(exact_top={"1": -0.5, "2": -1.4})]})[0],
        "0.9 nat below the exact top must pass",
    )
    ok(
        not evaluate({"positions": [pos(exact_top={"1": -0.3, "2": -1.4})]})[0],
        "1.1 nat below the exact top must fail",
    )
    ok(
        not evaluate({"positions": [pos(exact_top={"1": -0.3, "3": -1.4})]})[0],
        "token unlisted by the exact arm must fail",
    )
    ok(
        not evaluate({"positions": [pos(), pos(exact_top={"1": -0.1, "2": -3.0})]})[0],
        "every failing position must pass",
    )
    for missing in ("hrx_top", "exact_top"):
        ok(
            not evaluate({"positions": [pos(**{missing: {}})]})[0],
            "missing %s must fail (all three are printed)" % missing,
        )
    lines = evaluate({"positions": [pos()]})[1]
    ok(
        sum(1 for l in lines if l.startswith("  HRX")) == 1
        and sum(1 for l in lines if "exact F32 :" in l) == 1
        and sum(1 for l in lines if l.startswith("  cpu-f32")) == 1,
        "the report prints HRX, base and exact per position",
    )
    for bad, what in (
        ({"positions": []}, "no failing position"),
        (
            {"positions": [pos(base_top={"1": -0.6, "2": -0.9})]},
            "a position that passes the first check",
        ),
    ):
        try:
            evaluate(bad)
            ok(False, what + " must not be tie-broken")
        except NotApplicable:
            pass
    ok(
        evaluate(
            {
                "threshold_nats": 2.0,
                "positions": [
                    pos(
                        base_top={"1": -0.1, "2": -3.0},
                        exact_top={"1": -0.3, "2": -1.9},
                    )
                ],
            }
        )[0],
        "the threshold is read from the file",
    )
    for f in failures:
        print("FAIL:", f)
    print("%d self-test checks failed" % len(failures))
    return 1 if failures else 0


def main():
    if "--self-test" in sys.argv[1:]:
        return self_test()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("positions")
    e = sub.add_parser("exact")
    e.add_argument("positions")
    e.add_argument("--server", required=True)
    e.add_argument("--gguf", required=True)
    e.add_argument("--backend-path")
    e.add_argument("--port", type=int, default=18397)
    e.add_argument("--n-probs", type=int, default=10)
    a = ap.parse_args()
    doc = json.load(open(a.positions))
    if a.cmd == "exact":
        if not doc.get("positions"):
            print(
                "NOT APPLICABLE: no failing position: the tie-break is not used (the first check decides)"
            )
            return 2
        fill_exact(doc, a.server, a.gguf, a.backend_path, a.port, a.n_probs)
        json.dump(doc, open(a.positions, "w"), indent=1)
        print(
            "exact arm recorded for %d position(s) in %s"
            % (len(doc["positions"]), a.positions)
        )
        return 0
    try:
        passed, lines = evaluate(doc)
    except NotApplicable as x:
        print("NOT APPLICABLE:", x)
        return 2
    print("\n".join(lines))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
