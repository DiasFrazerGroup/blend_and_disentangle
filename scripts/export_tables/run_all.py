#!/usr/bin/env python3
"""Export all publication data tables."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "make_megascale_table.py",
    "make_human_subset_table.py",
    "make_mcsa_table.py",
    "make_cancer_tables.py",
    "make_human_gof_lof_tables.py",
]


def main() -> None:
    here = Path(__file__).resolve().parent
    for name in SCRIPTS:
        path = here / name
        print(f"\n=== {name} ===")
        subprocess.run([sys.executable, str(path)], check=True)
    print("\nAll tables exported to blend_and_disentangle/data/")


if __name__ == "__main__":
    main()
