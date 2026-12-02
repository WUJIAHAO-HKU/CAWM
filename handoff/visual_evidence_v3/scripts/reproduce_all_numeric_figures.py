"""Regenerate numerical figures in an isolated copy, preserving the paper."""
from pathlib import Path
import shutil,subprocess,sys
R=Path(__file__).resolve().parents[1];W=R/'reproduced'
shutil.copytree(R/'paper',W/'paper',dirs_exist_ok=True)
shutil.copytree(R/'sources',W/'sources',dirs_exist_ok=True)
shutil.copytree(R/'sources/synthetic',W/'qawm-project-handoff-20261104/synthetic',dirs_exist_ok=True)
for name in ['plot_results.py','plot_legacy_placeholders.py','plot_synthetic_task2_controls.py','plot_synthetic_pairs.py','plot_v225_release_diagnostics_portable.py']:
    subprocess.run([sys.executable,str(W/'paper/scripts'/name)],check=True)
print('Reproduced all quantitative paper figures; originals unchanged.')
