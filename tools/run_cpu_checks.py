"""Run the existing CPU checks; preserve and return their real failure status."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
env = os.environ.copy()
env["CUDA_VISIBLE_DEVICES"] = ""
env["PYTHONPATH"] = str(ROOT / "source") + os.pathsep + env.get("PYTHONPATH", "")
checks = [
    ([sys.executable, "-m", "unittest", "test_allocator", "-v"],
     ROOT / "experiments/round11/learned-budget-v215"),
    ([sys.executable, "-m", "pytest", "source/tests/test_contact_adhesion.py",
      "source/tests/test_native_cube_contact_model.py", "-q"], ROOT),
]
failed = False
for command, cwd in checks:
    result = subprocess.run(command, cwd=cwd, env=env)
    failed = failed or result.returncode != 0
raise SystemExit(1 if failed else 0)
