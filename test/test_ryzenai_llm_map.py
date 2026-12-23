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
"""Every `ryzenai-llm` catalogue entry is mapped in `docs/dev/ryzenai-llm-on-linux.md` (engine#3741 item 3).

The recipe is Windows-only, so on the Linux appliance each entry is either served through one of our own routes or
waived with a stated reason. This test holds the page to the catalogue:
  - every `ryzenai-llm` entry appears in the page's entry table exactly once, with its catalogue checkpoint;
  - every entry in the table is still a `ryzenai-llm` entry;
  - every route the table names exists in the catalogue with the recipe the table states;
  - a "shipped" entry names an NPU row on the `onebit` recipe;
  - the summary counts equal the statuses in the entry table.
Run: python3 test/test_ryzenai_llm_map.py (no device, no network).
"""

import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CATALOGUE = os.path.join(HERE, "..", "src", "cpp", "resources", "server_models.json")
PAGE = os.path.join(HERE, "..", "docs", "dev", "ryzenai-llm-on-linux.md")
STATUSES = ("shipped", "waived, GPU route", "waived, no route", "waived, follow-up")


def section(text, heading):
    m = re.search(
        r"^## " + re.escape(heading) + r"\n(.*?)(?=^## |\Z)", text, re.M | re.S
    )
    return m.group(1) if m else ""


def table_rows(block):
    rows = []
    for line in block.splitlines():
        if line.startswith("|") and not re.match(r"^\|\s*-", line):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows[1:]  # drop the header row


def main():
    d = json.load(open(CATALOGUE))
    page = open(PAGE).read()
    failures = []

    def check(what, ok):
        if not ok:
            failures.append(what)

    entries = table_rows(section(page, "Entries"))
    seen = collections.Counter()
    status_count = collections.Counter()
    for cells in entries:
        if len(cells) != 5:
            check("entry row has 5 cells: %r" % cells, False)
            continue
        name, ckpt, status, route, _pack = cells
        name, ckpt = name.strip("`"), ckpt.strip("`")
        seen[name] += 1
        status_count[status] += 1
        row = d.get(name, {})
        check(
            name + " is a ryzenai-llm catalogue entry",
            row.get("recipe") == "ryzenai-llm",
        )
        check(name + " checkpoint matches the catalogue", row.get("checkpoint") == ckpt)
        check(name + " status is one of " + ", ".join(STATUSES), status in STATUSES)
        for other, recipe in re.findall(r"`([^`]+)` \(([a-z0-9-]+)[,)]", route):
            check(
                "%s route %s exists with recipe %s" % (name, other, recipe),
                d.get(other, {}).get("recipe") == recipe,
            )
        if status == "shipped":
            m = re.match(r"`([^`]+)` \(onebit, NPU\)$", route)
            check(
                name + " shipped route is one onebit NPU row",
                bool(m) and "NPU" in m.group(1),
            )
        if status == "waived, GPU route":
            check(name + " GPU-route waiver names a route", "`" in route)

    for name, v in sorted(d.items()):
        if v.get("recipe") == "ryzenai-llm":
            check(name + " appears in the page exactly once", seen[name] == 1)

    summary = {
        cells[0]: cells[1]
        for cells in table_rows(section(page, "Summary"))
        if len(cells) >= 2
    }
    for status in STATUSES:
        check(
            "summary count for '%s' matches the table" % status,
            summary.get(status) == str(status_count[status]),
        )

    for f in failures:
        print("FAIL:", f)
    total = sum(1 for v in d.values() if v.get("recipe") == "ryzenai-llm")
    print(
        "%d checks failed; %d ryzenai-llm entries; %s"
        % (
            len(failures),
            total,
            ", ".join("%s %d" % (s, status_count[s]) for s in STATUSES),
        )
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
