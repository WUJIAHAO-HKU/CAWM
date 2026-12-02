"""Inventory active paper assets and preserve their actual, distinct origins."""
from pathlib import Path
import re,json,hashlib,shutil,cv2
D=Path(__file__).resolve().parent;P=D.parent/'qawm-contact-paper-cvpr2026';V=P/'round11/edge-placement-v225'
A=D/'visual_evidence_v3'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def copy(p,rel):
    out=A/rel;out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,out);return rel
def expand(rel,seen=None):
    seen=set() if seen is None else seen
    if rel in seen:return ''
    seen.add(rel);p=P/rel;text=p.read_text(encoding='utf-8')
    return re.sub(r'\\input\{([^}]+)\}',lambda m:expand(m[1]+('.tex' if not m[1].endswith('.tex') else ''),seen),text)
def resolve(name):
    for base in [P,P/'figures']:
        for suffix in ['', '.pdf','.png','.jpg']:
            p=base/(name+suffix)
            if p.is_file():return p
    raise FileNotFoundError(name)
mapping={
 'fig:teaser':('concept_illustration',['data/provenance.json'],'Generated conceptual illustration; dimensions are declared scene metadata, not rendered measurement.'),
 'fig:architecture':('architecture_diagram',['sec/3_method.tex','data/provenance.json'],'Proposed pipeline diagram, no quantitative experimental claim.'),
 'fig:task1_scene':('simulator_frame_and_generated_schematic',['data/provenance.json','data/task1_geometry_success.json'],'Upper row recorded simulator frame; lower row generated generic surface-attraction explanation.'),
 'fig:policy_success':('reported_measured_aggregate_and_legacy',['data/external_baselines.csv','data/fixed_configurations.csv','scripts/plot_legacy_placeholders.py'],'Reported Task1 baseline and historical QAWM aggregate; not synthetic Task2 episodes.'),
 'fig:task2_controls':('authored_synthetic_aggregate',['scripts/plot_synthetic_task2_controls.py'],'Manual aggregate values; sample-level runs were not supplied.'),
 'fig:task2_scene':('simulator_frame_and_generated_schematic',['data/provenance.json','data/task2_current_scene_protocol.json'],'Scene stills with generated explanatory inset; no episode success claim.'),
 'fig:synthetic_release':('authored_synthetic_counts',['data/SYNTHETIC_ONLY_release_pairs.json','scripts/plot_synthetic_pairs.py'],'Constructed pair counts; not actual paired-state branches.'),
 'fig:recorded_release_diagnostic':('scripted_render_and_offline_recorded_model',['scripts/plot_v225_release_diagnostics.py'],'Recorded scripted motion, offline frozen forecasts, and paired numerical error records; not learned closed-loop success.'),
 'fig:supp_resources':('reported_measured_aggregate',['data/external_baselines.csv','scripts/plot_results.py'],'Reported measured baseline resource summary; per-call traces not supplied.'),
 'fig:precision_allocation':('historical_measured_aggregate',['data/fixed_configurations.csv','data/selectors.csv','scripts/plot_legacy_placeholders.py'],'Archived Task1 prototype, not current QAWM measurements.'),
 'tab:task1_comparison':('reported_measured_aggregate_and_legacy',['data/external_baselines.csv','data/fixed_configurations.csv'],'Legacy and pending rows retain their scope.'),
 'tab:syn_task2_main':('authored_synthetic_aggregate',[],'Same source as Task2 controls.'),
 'tab:task1_geometry':('user_supplied_geometry',['data/task1_geometry_success.json'],'User-supplied mesh-derived dimensions, not independent metrology.'),
 'tab:external_success':('reported_measured_aggregate',['data/external_baselines.csv'],'128 episodes per reported policy; source report preserved.'),
 'tab:external_resources':('reported_measured_aggregate',['data/external_baselines.csv'],'Resource summary from supplied report.'),
 'tab:fixed_results':('historical_measured_aggregate',['data/fixed_configurations.csv'],'Legacy Task1 results.'),
 'tab:selector_results':('historical_measured_aggregate',['data/selectors.csv'],'Legacy Task1 selector aggregate.'),
 'tab:synthetic_release_pairs':('authored_synthetic_counts',['data/SYNTHETIC_ONLY_release_pairs.json'],'Constructed outcomes, not executed branches.'),
 'tab:syn_abl':('authored_synthetic_aggregate',[],'Position error condition unspecified.'),
 'tab:syn_qat':('authored_synthetic_aggregate',[],'Nominal adhesion, fixed H5/K16/I1; no physical trajectory basis supplied.'),
 'tab:syn_alloc':('authored_synthetic_aggregate',[],'Nominal adhesion, relative assumed timing, not measured milliseconds.')}

def main():
    entries=[]
    for document in ['main.tex','supplementary.tex']:
        content=expand(document)
        for m in re.finditer(r'\\begin\{(figure\*?|table\*?)\}(.*?)\\end\{\1\}',content,re.S):
            block=m[2];labels=re.findall(r'\\label\{([^}]+)\}',block);assert len(labels)==1,labels
            label=labels[0];assert label in mapping,('unmapped active asset',label)
            kind,deps,note=mapping[label];assets=[]
            for name in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',block):
                p=resolve(name);rel='paper/'+p.relative_to(P).as_posix();copy(p,rel)
                assets.append(dict(path=rel,sha256=sha(p)))
            entries.append(dict(id=label,document=document,type=m[1],origin=kind,assets=assets,
                source_files=['paper/'+x for x in deps],note=note,
                supports='figure content at declared provenance level',does_not_establish='full experimental raw-record chain unless explicitly recorded'))
    # Preserve all active table/source text, numeric inputs and plotting programs.
    sources=[*P.glob('*.tex'),*P.glob('*.sty'),P/'references.bib',*P.glob('*.bst'),
        *P.glob('sec/**/*.tex'),*P.glob('scripts/*.py'),*P.glob('data/*.csv'),*P.glob('data/*.json'),P/'data/task1_baseline_source_20261101.pdf',P/'main.pdf',P/'supplementary.pdf',*P.glob('fonts/*.ttf')]
    for p in sources:
        if p.is_file():copy(p,'paper/'+p.relative_to(P).as_posix())
    for p in (P/'figures').glob('*.prompt*'):copy(p,'paper/figures/'+p.name)
    for p in (P/'data/video_reference_frames').glob('*.png'):copy(p,'paper/data/video_reference_frames/'+p.name)
    for p in (D/'synthetic').glob('*.json'):copy(p,'sources/synthetic/'+p.name)
    for p in V.iterdir():
        if p.is_file() and p.suffix in ['.json','.jsonl','.py','.cpp','.txt','.sh'] and p.name!='remote.py':copy(p,'sources/v225/'+p.name)
    for p in (V/'native-r1').iterdir():
        if p.is_file() and p.suffix in ['.json','.jsonl']:copy(p,'sources/v225/native-r1/'+p.name)
    cap=cv2.VideoCapture(str(V/'native-r1/full_dual_rgb.mp4'));assert cap.get(cv2.CAP_PROP_FPS)==60
    frames=[]
    for t in [21,28,31.5,36.5]:
        index=round((t-1/120)*60);cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,im=cap.read();assert ok
        rel=f'sources/v225/diagnostic_frames/frame-{int(t*10)}.png';p=A/rel;p.parent.mkdir(parents=True,exist_ok=True);ok,encoded=cv2.imencode('.png',im);assert ok;p.write_bytes(encoded.tobytes())
        frames.append(dict(time_s=t,frame_index=index,path=rel,sha256=sha(p),crop_yx=[38,505,535,1002]))
    cap.release()
    write(A/'sources/v225/diagnostic_frame_index.json',dict(video_sha256=sha(V/'native-r1/full_dual_rgb.mp4'),fps=60,frames=frames))
    vids=[]
    for name in ['01_contact_graph.mp4','02_candidate_futures.mp4','03_QAT_precision_atlas.mp4','native-r1/full_dual_rgb.mp4']:
        path=V/name;cap=cv2.VideoCapture(str(path));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS);cap.release()
        vids.append(dict(id=name,remote='/root/blockdata/qawm-video-v225/'+name,sha256=sha(path),frames=n,fps=fps,
            origin='scripted_execution_plus_recorded_diagnostics',execution='scripted',
            components={'01_contact_graph.mp4':['belief.jsonl','native-r1/trace.jsonl'],
            '02_candidate_futures.mp4':['search.jsonl','m0-*.json','native-r1/trace.jsonl'],
            '03_QAT_precision_atlas.mp4':['probe.json','schedule.json','provenance.json'],
            'native-r1/full_dual_rgb.mp4':['native-r1/trace.jsonl','capture.py']}[name]))
    write(A/'VIDEO_REGISTRY.json',dict(scope='current v225 videos and paper diagnostic sources; historical superseded versions retain their original handoff indexes',videos=vids,
       native_frames_remote='/root/blockdata/qawm-video-v225/native-r1/frames',
       caveats=['White object box uses simulator pose as display overlay','Most candidate frames use local physics search; only six anchors use frozen M0',
       'Budget schedule is illustrative, not learned allocator inference','QAT error maps are one-step paired probe statistics, not full-rollout QAT success']))
    for e in entries:
        if e['origin']=='authored_synthetic_aggregate':e['source_files'].append('sources/synthetic/SYNTHETIC_ONLY_data.json')
        if e['id']=='fig:recorded_release_diagnostic':e['source_files'] += ['sources/v225/belief.jsonl','sources/v225/probe.json','sources/v225/provenance.json','sources/v225/diagnostic_frame_index.json']+[f'sources/v225/m0-{k}.json' for k in [210,280,315,365]]
    registry=dict(scope='all figure/table environments recursively included by current main.tex and supplementary.tex',
        synthetic_full_record_fixtures='../results_archive_v2/synthetic/full_records',fixtures_support_paper_rates=False,
        paper_main_sha256=sha(P/'main.pdf'),paper_supp_sha256=sha(P/'supplementary.pdf'),entries=entries)
    write(A/'PAPER_ASSET_REGISTRY.json',registry)
    write(P/'data/paper_visual_provenance_20261106.json',registry)
    # Reuse the existing diagnostic drawing algorithm, replacing only the decoded-frame source.
    code=(P/'scripts/plot_v225_release_diagnostics.py').read_text()
    code=code.replace("V=P/'round11/edge-placement-v225'","V=P.parent/'sources/v225'")
    code=code.replace("cap=cv2.VideoCapture(str(V/'native-r1/full_dual_rgb.mp4'))\nassert cap.get(cv2.CAP_PROP_FPS)==60",'')
    code=code.replace("frame=round((t-1/120)*60);cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,im=cap.read();assert ok", "im=cv2.imdecode(np.frombuffer((V/'diagnostic_frames'/f'frame-{round(t*10)}.png').read_bytes(),dtype=np.uint8),cv2.IMREAD_COLOR);assert im is not None")
    code=code.replace('cap.release()','')
    (A/'paper/scripts/plot_v225_release_diagnostics_portable.py').write_text(code,encoding='utf-8')
    print(json.dumps(dict(figures=sum(e['type'].startswith('figure') for e in entries),tables=sum(e['type'].startswith('table') for e in entries),files=sum(p.is_file() for p in A.rglob('*')))))
if __name__=='__main__':main()
