"""Bare3D 桌面应用根目录启动脚本。"""

import os
import sys
from pathlib import Path

if "--self-test" in sys.argv:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bare3d.app import main


if __name__ == "__main__":
    sys.exit(main())
