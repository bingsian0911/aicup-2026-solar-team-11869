"""Combine the rebuilt localization stage with scores recomputed from weights."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import OUT

if __name__ == "__main__":
    subprocess.run(
        [sys.executable, str(ROOT / "src/A_chain/run_chain.py"), "--mode", "regen",
         "--start", str(Path(OUT) / "C_raw/v139a.json"), "--tag", "fromC"],
        cwd=ROOT,
        check=True,
    )
