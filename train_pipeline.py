"""
Simple runner that executes all 9 per-student notebooks (01 -> 09) in order
to produce the 7 saved model files inside models/.

You do NOT need to run this script to launch Streamlit!
All 7 trained models are already saved in models/, so just run:
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
NOTEBOOKS_DIR = BASE_DIR / "notebooks"


def main() -> None:
    orig_cwd = os.getcwd()
    os.chdir(NOTEBOOKS_DIR)
    try:
        for nb_path in sorted(NOTEBOOKS_DIR.glob("*.ipynb")):
            print(f"\n================ {nb_path.name} ================")
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            ns: dict = {}
            for cell in nb["cells"]:
                if cell["cell_type"] == "code":
                    exec("".join(cell["source"]), ns)
    finally:
        os.chdir(orig_cwd)

    print("\nDone! All 7 pure models saved inside models/.")


if __name__ == "__main__":
    main()
