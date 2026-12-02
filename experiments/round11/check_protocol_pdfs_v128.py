import json
from pathlib import Path
import pymupdf
L=Path(__file__).resolve().parent;root=L.parent;out=L/'public-stop-pdf-qa-v126'
report={}
for name in ['main','supplementary']:
 doc=pymupdf.open(root/(name+'.pdf'));pages=[]
 for i,page in enumerate(doc):
  txt=page.get_text()
  if ('Task 2' in txt or 'Task2' in txt or '300' in txt or 'one-second' in txt) and ('observation' in txt or 'pick' in txt.lower()):
   image=out/(name+'-page-%02d.png'%(i+1));page.get_pixmap(matrix=pymupdf.Matrix(1.45,1.45)).save(image)
   pages.append(dict(page=i+1,image=str(image),text=txt))
 report[name]=dict(pages=len(doc),rendered=pages,
  fonts=sorted({f[3] for page in doc for f in page.get_fonts()}))
(out/'PDF_QA_V128.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({k:dict(pages=v['pages'],rendered=[p['page'] for p in v['rendered']],fonts=v['fonts']) for k,v in report.items()},indent=2))
