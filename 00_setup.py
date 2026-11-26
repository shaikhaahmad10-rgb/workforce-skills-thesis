"""00_setup.py — Print the environment banner (versions) for the verification report.

Packages are installed separately via uv; this script just confirms what's available.
"""
from __future__ import annotations

import sys


def main() -> None:
    print(f"python = {sys.version.split()[0]} ({sys.executable})")
    mods = ["numpy", "pandas", "sklearn", "statsmodels", "matplotlib", "seaborn", "docx", "nltk", "openpyxl", "scipy"]
    for m in mods:
        try:
            mod = __import__(m)
            print(f"{m} = {getattr(mod, '__version__', '?')}")
        except Exception as e:
            print(f"{m} = MISSING ({type(e).__name__})")


if __name__ == "__main__":
    main()
