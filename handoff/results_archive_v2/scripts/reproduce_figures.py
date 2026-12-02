"""Run archived plotting code against archived authored values, no GPU needed."""
from pathlib import Path
import shutil,subprocess,sys
from recompute import ROOT

work=ROOT/'reproduced/source_snapshot'
shutil.copytree(ROOT/'source_snapshot',work,dirs_exist_ok=True)
scripts=[work/'qawm-project-handoff-20261104/synthetic/render_synthetic.py',
         work/'qawm-contact-paper-cvpr2026/scripts/plot_synthetic_task2_controls.py',
         work/'qawm-contact-paper-cvpr2026/scripts/plot_synthetic_pairs.py']
for script in scripts:subprocess.run([sys.executable,str(script)],check=True)
print('Recreated four original handoff charts and two current paper figures in reproduced/source_snapshot')
