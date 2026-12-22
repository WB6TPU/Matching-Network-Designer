"""Combine the matchnet package into one self-contained script.

    python tools/build_single.py            # writes matchnet_designer.py

The package stays the source of truth; this script regenerates the single
file from it.  Steps:
  1. concatenate the modules in dependency order
  2. drop every package-relative import (including lazy ones inside
     functions) — the names they referred to are now globals
  3. hoist and de-duplicate the external imports to the top
  4. resolve the three top-level name clashes between modules
  5. keep each module's docstring as a section banner
"""
from __future__ import annotations

import ast
import datetime
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PKG = os.path.join(ROOT, "matchnet")
OUT = os.path.join(ROOT, "matchnet_designer.py")

ORDER = ["rf", "linebase", "networks", "microstrip", "lines", "parts", "touchstone", "wideband",
         "optimizer", "manual", "markers", "montecarlo", "discontinuities", "layout", "smith", "schematic", "tuning",
         "manual_panel", "mc_panel", "calculator", "gui"]

# per-module renames of clashing top-level names (word-boundary regex → new name)
RENAMES = {
    "networks": {r"\b_finish\b": "_finish_lumped", r"\bwb\.": ""},   # wb.* came from `import wideband as wb`
    "wideband": {r"\b_finish\b": "_finish_wideband"},
    "microstrip": {r"\bPRESETS\b": "MICROSTRIP_PRESETS"},
    "lines": {r"\bPRESETS\b": "LINE_PRESETS"},
    "calculator": {r"\b_spin\b": "_calc_spin"},
}


def module_parts(name: str):
    src = open(os.path.join(PKG, name + ".py"), encoding="utf-8").read()
    tree = ast.parse(src)
    lines = src.splitlines()
    drop = set()                       # 0-based line numbers to remove
    hoisted = []
    doc = ast.get_docstring(tree, clean=False)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.level or 0) > 0:
            drop.update(range(node.lineno - 1, node.end_lineno))
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)) and not (
                isinstance(node, ast.ImportFrom) and (node.level or 0) > 0):
            seg = "\n".join(lines[node.lineno - 1:node.end_lineno])
            if "__future__" not in seg:
                hoisted.append(seg)
            drop.update(range(node.lineno - 1, node.end_lineno))
        if (node is tree.body[0] and isinstance(node, ast.Expr)
                and isinstance(getattr(node, "value", None), ast.Constant) and isinstance(node.value.value, str)):
            drop.update(range(node.lineno - 1, node.end_lineno))
        # the package's own entry point guard is re-added once at the end
        if (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                and getattr(node.test.left, "id", "") == "__name__"):
            drop.update(range(node.lineno - 1, node.end_lineno))
    body = "\n".join(l for i, l in enumerate(lines) if i not in drop).strip("\n")
    for pat, rep in RENAMES.get(name, {}).items():
        body = re.sub(pat, rep, body)
    body = re.sub(r"\n{4,}", "\n\n\n", body)
    return doc, hoisted, body


STDLIB = {"cmath", "itertools", "math", "os", "re", "sys", "dataclasses", "functools", "typing"}


def merge_imports(segments) -> str:
    """Merge import statements: one `import x` per module and one
    `from m import ...` per module, stdlib first then third-party."""
    plain, froms = [], {}
    for seg in segments:
        node = ast.parse(seg).body[0]
        if isinstance(node, ast.Import):
            for a in node.names:
                txt = a.name + (f" as {a.asname}" if a.asname else "")
                if txt not in plain:
                    plain.append(txt)
        else:
            names = froms.setdefault(node.module, [])
            for a in node.names:
                txt = a.name + (f" as {a.asname}" if a.asname else "")
                if txt not in names:
                    names.append(txt)

    def is_std(mod):
        return mod.split(".")[0] in STDLIB

    out = []
    for std in (True, False):
        for txt in sorted(t for t in plain if is_std(t.split()[0]) == std):
            out.append(f"import {txt}")
        for mod in sorted(m for m in froms if is_std(m) == std):
            names = sorted(froms[mod], key=str.lower)
            line = f"from {mod} import " + ", ".join(names)
            if len(line) > 99:
                line = f"from {mod} import (" + ",\n    ".join(names) + ")"
            out.append(line)
        out.append("")
    return "\n".join(out).strip() + "\n"


def main() -> int:
    version = re.search(r'__version__\s*=\s*"([^"]+)"',
                        open(os.path.join(PKG, "__init__.py")).read()).group(1)
    all_imports, sections = [], []
    for m in ORDER:
        doc, imps, body = module_parts(m)
        for imp in imps:
            if imp not in all_imports:
                all_imports.append(imp)
        banner = f"# {'=' * 76}\n# {m}.py\n# {'=' * 76}\n"
        if doc:
            banner += "\n".join(("# " + l).rstrip() for l in doc.strip().splitlines()) + "\n"
        sections.append(banner + "\n" + body + "\n")

    today = datetime.date.today().isoformat()
    header = f'''#!/usr/bin/env python3
"""
@author: wb6tpu

{os.path.basename(OUT)}
{today}  version {version}

Developed by Ray Anderson WB6TPU with assistance from Claude.ai
wb6tpu@gmail.com


    Copyright (C) 2026  Raymond E. Anderson

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.


Matching Network Designer {version} — single-file edition.

Design lumped (L, Pi, T, multi-section L) and distributed (single/series/
double stub, N-section quarter-wave, Klopfenstein taper) impedance-matching
networks, view them on an interactive Smith chart, optimise them over a band,
model lossy microstrip/stripline/CPW/coax lines with discontinuities, and
export PCB layouts (DXF, Gerber, Excellon).

Requirements:  pip install PySide6 matplotlib numpy scipy
Run:           python matchnet_designer.py [load.s1p]
Library use:   import matchnet_designer as mn; mn.design("L", 50, 10-15j, 100e6)

This file is generated from the matchnet package by tools/build_single.py.
"""
from __future__ import annotations

'''
    text = (header + merge_imports(all_imports) + f'\n\n__version__ = "{version}"\n\n\n'
            + "\n\n".join(sections)
            + '\n\nif __name__ == "__main__":\n    sys.exit(main())\n')
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"wrote {os.path.relpath(OUT)} ({text.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
