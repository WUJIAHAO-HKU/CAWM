"""Use installed Microsoft Word for PDF conversion, bundled renderer for PNG QA."""
from pathlib import Path
import importlib.util,os,subprocess,json
D=Path(__file__).resolve().parent
HOME=Path.home()
skill=HOME/'.codex/plugins/cache/openai-primary-runtime/documents/26.1104.22356/skills/documents'
poppler=HOME/'.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin'
os.environ['PATH']=str(poppler)+os.pathsep+os.environ['PATH']
spec=importlib.util.spec_from_file_location('bundled_docx_renderer',skill/'render_docx.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
def word_convert(doc_path,user_profile,convert_tmp_dir,stem,verbose=False):
    pdf=Path(convert_tmp_dir)/(stem+'.pdf')
    result=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',
        str(D/'word_render.ps1'),'-InputFile',str(Path(doc_path).resolve()),'-OutputFile',str(pdf)],
        capture_output=True,timeout=150)
    if result.returncode or not pdf.exists():
        raise RuntimeError(result.stdout.decode(errors='replace')+result.stderr.decode(errors='replace'))
    return str(pdf),'Native Microsoft Word export; LibreOffice not installed on this Windows host'
module.convert_to_pdf=word_convert
pages=module.rasterize(str(D/'QAWM_Contact_Project_Handoff.docx'),str(D/'qa'),120,False,True)
(D/'qa/RENDER.json').write_text(json.dumps({'renderer':'bundled render_docx.py rasterize with Microsoft Word PDF conversion',
    'pages':len(pages),'files':pages},indent=2),encoding='utf-8')
print('Rendered pages:',len(pages))
