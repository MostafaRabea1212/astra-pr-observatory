"""
Simple master runner that executes all 8 per-algorithm notebooks (01 -> 08) in order
and regenerates docs/ASTRA_PR_Report.pdf.

Note: You do NOT need to run this script to use Streamlit!
All trained models are already saved in models/, so just run:
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
NOTEBOOKS_DIR = BASE_DIR / "notebooks"


def run_notebook(nb_path: Path) -> None:
    """Execute all code cells of a single .ipynb notebook from notebooks/ directory."""
    print(f"\n================ Running {nb_path.name} ================")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    namespace: dict = {}
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            code = "".join(cell["source"])
            exec(code, namespace)


def main() -> None:
    orig_cwd = os.getcwd()
    os.chdir(NOTEBOOKS_DIR)
    try:
        for nb_path in sorted(NOTEBOOKS_DIR.glob("*.ipynb")):
            run_notebook(nb_path)
    finally:
        os.chdir(orig_cwd)

    print("\nAll 8 notebooks finished cleanly and saved their models into models/!")


if __name__ == "__main__":
    main()
