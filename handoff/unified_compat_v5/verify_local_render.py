from pathlib import Path
import subprocess,json,hashlib,sys,io
import numpy as np,matplotlib,PIL
from PIL import Image
R=Path(__file__).resolve().parent;V=R.parent/'visual_evidence_v3'
exe=Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin/pdftoppm.exe'
checks=[]
for entry in json.loads((V/'reports/figure_raster_comparison.json').read_text()):
    name=entry['figure'];ims=[]
    for root in (V/'paper',V/'reproduced/paper'):
        p=subprocess.run([str(exe),'-scale-to','1200','-singlefile','-png',str(root/'figures'/name)],capture_output=True,check=True)
        ims.append(np.asarray(Image.open(io.BytesIO(p.stdout)).convert('RGB')))
    ok=ims[0].shape==ims[1].shape and np.array_equal(ims[0],ims[1])
    checks.append(dict(figure=name,pixels_exact=bool(ok),original_dimensions=list(ims[0].shape),reproduced_dimensions=list(ims[1].shape)))
out=dict(status='PASS' if all(c['pixels_exact'] for c in checks) else 'FAIL',python=sys.version,matplotlib=matplotlib.__version__,numpy=np.__version__,pillow=PIL.__version__,pdftoppm=str(exe),fonts={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (V/'paper/fonts').glob('*.ttf')},checks=checks)
(R/'LOCAL_RENDER_CHECK.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(out,indent=2));assert out['status']=='PASS'
