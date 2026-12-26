# ===== Run this ONCE in a notebook cell. It creates BhashaShield.command, a file you can double-click. =====
import os, sys, stat, subprocess
from pathlib import Path

BASE = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
assert (BASE / "app.py").exists(), f"app.py not found in {BASE}. Save app.py in the BhashaShield folder first."

subprocess.run([sys.executable, "-m", "pip", "install", "flask", "-q"], check=True)

launcher = BASE / "BhashaShield.command"
launcher.write_text(f'#!/bin/bash\ncd "$(dirname "$0")"\n"{sys.executable}" app.py\n')
launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
print("Done. Double-click BhashaShield.command in your BhashaShield folder.")
