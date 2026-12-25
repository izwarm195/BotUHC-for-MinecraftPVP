"""Run training/show.py without installing websockets.

The default Python 3.13 has torch and numpy, but not websockets. An existing
local virtual environment (C:\\Users\\wzm\\.bagua\\venv) already has a working
websockets package. It is appended to sys.path after the default environment,
so torch/numpy still come from the default Python while only websockets is
reused. No package is installed or modified.

Example:
    python singleplayer/run_show.py --port 25599 --nazwa pvp7 --z_losowaniem --lag --przedmioty --etap6
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAINING = ROOT / "training"

candidates = [
    Path.home() / ".bagua" / "venv" / "Lib" / "site-packages",
    Path.home() / ".bagua" / "venv" / "lib" / "python3.12" / "site-packages",
]
for candidate in candidates:
    if (candidate / "websockets").is_dir():
        sys.path.append(str(candidate))
        break
else:
    raise SystemExit(
        "websockets was not found in the existing .bagua venv. "
        "Install it or pass another existing site-packages directory to sys.path."
    )

os.chdir(TRAINING)
sys.path.insert(0, str(TRAINING))
sys.argv = ["show.py", *sys.argv[1:]]
runpy.run_path(str(TRAINING / "show.py"), run_name="__main__")
