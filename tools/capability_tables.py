#!/usr/bin/env python3
"""Write the docs capability tables from the capability registry.

    python tools/capability_tables.py            # writes docs/_generated/capabilities.md
    python tools/capability_tables.py --check    # exit 1 if the file is out of date
    python tools/capability_tables.py --stdout   # print instead of writing

The tables come from ``garnet/capabilities.py`` (``markdown_tables()``), which
follows the code; ``tests/verification/test_capability_matrix.py`` checks that
the file is current and that every cell does what it says. The registry module
is loaded on its own (it imports nothing from the package at module level), so
this tool does not import numpy or the solvers.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "garnet" / "capabilities.py"
OUTPUT = ROOT / "docs" / "_generated" / "capabilities.md"


def load_registry():
    spec = importlib.util.spec_from_file_location("_garnet_capabilities", REGISTRY)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module          # dataclasses look the module up
    spec.loader.exec_module(module)
    return module


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="exit 1 if the generated file is out of date")
    parser.add_argument("--stdout", action="store_true", help="print the tables")
    args = parser.parse_args(argv)
    text = load_registry().markdown_tables()
    if args.stdout:
        sys.stdout.write(text)
        return 0
    if args.check:
        current = OUTPUT.read_text() if OUTPUT.exists() else ""
        if current != text:
            print(f"{OUTPUT.relative_to(ROOT)} is out of date: run tools/capability_tables.py")
            return 1
        return 0
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(text)
    print(f"wrote {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
