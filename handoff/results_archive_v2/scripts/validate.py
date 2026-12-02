"""Standard-library audit of provenance, source values, paper tables and hashes."""
from pathlib import Path
import json,hashlib,math,sys,argparse,re
from recompute import read,compute,ROOT

def validate(root, empirical=False):
    checks=[]
    def check(name,ok,detail=''):
        checks.append(dict(check=name,passed=bool(ok),detail=detail))
    pkg=json.loads((root/'PACKAGE.json').read_text(encoding='utf-8'))
    for rel in ['README_zh.txt','specifications/recording_contract.json','specifications/episode_manifest.schema.json',
                'specifications/paper_protocol.json','specifications/figure_sources.json','reports/missing_real_records.json',
                'templates/episode_manifest.NOT_A_RECORD.json','scripts/validate_episode.py']:
        check('required file '+rel,(root/rel).is_file())
    check('package explicitly synthetic',pkg['data_origin']=='synthetic' and not pkg['contains_measured_episode_data'])
    if empirical:check('eligible as measured results',False,'Authored aggregates do not establish real experimental outcomes')
    rows,counts=read(root)
    check('metric count',len(rows)==pkg['source_records']==56)
    check('unique metric IDs',len(set(r['record_id'] for r in rows))==len(rows))
    for r in rows:
        name=r['record_id']
        check(name+' provenance',r['data_origin']=='synthetic' and r['execution_source']=='authored_aggregate')
        check(name+' no invented denominator or checkpoint',all(r[k] is None for k in ['numerator','denominator','seed','checkpoint_sha256']))
        v=json.loads((root/r['source_file']).read_text(encoding='utf-8'))
        for k in r['source_pointer']:v=v[k]
        check(name+' source exact',r['value']==v)
        check(name+' numeric finite',isinstance(r['value'],(float,int)) and math.isfinite(r['value']))
        if r['unit']=='percent':check(name+' percent range',0<=r['value']<=100)
        else:check(name+' nonnegative',r['value']>=0)
        if r['study']=='qat':check(name+' fixed QAT protocol',(r['H'],r['K'],r['I'],r['condition'])==(5,16,1,'task2_nominal'))
        if r['study'].startswith('allocation'):check(name+' allocation nominal only',r['condition']=='task2_nominal')
        if r['metric']=='H10_position_error':check(name+' unknown error scenario preserved',r['condition']=='unspecified')
    raw=json.loads((root/'source_snapshot/qawm-contact-paper-cvpr2026/data/SYNTHETIC_ONLY_release_pairs.json').read_text())
    check('all pair methods/splits present',len(counts)==10 and {(r['method'],r['split']) for r in counts}=={(m,s) for m in raw['methods'] for s in raw['splits']})
    for r in counts:
        vv=list(r['counts'].values());j=raw['splits'].index(r['split'])
        check(r['method']+'/'+r['split']+' pair counts',vv==raw['methods'][r['method']][j] and sum(vv)==r['n_pairs']==64 and all(type(v) is int and v>=0 for v in vv))
        check(r['method']+'/'+r['split']+' synthetic pair provenance',r['data_origin']=='synthetic' and r['execution_source']=='authored_counts' and r['pair_ids'] is None and r['snapshot_ids'] is None)
    summary=compute(root)
    full=summary['paired_release'][0]
    check('paper 91/128 pairs and 213/256 states',(full['pairs_correct'],full['n_pairs'],full['states_correct'],full['n_states'])==(91,128,213,256))
    for method,expected in [('Fixed high',1.0),('Learned allocator',.54)]:
        check(method+' latency component sum',math.isclose(summary['latency_breakdown'][method]['total'],expected,abs_tol=1e-12))
    # Parse actual archived LaTeX row cells rather than only trusting fixed expected values.
    sec=root/'source_snapshot/qawm-contact-paper-cvpr2026/sec'
    main=(sec/'results_tables/synthetic_task2_main.tex').read_text()
    ctrl=(sec/'results_tables/synthetic_task2_controls.tex').read_text()
    pairtex=(sec/'paired_release_protocol.tex').read_text()
    def tabnums(tex,label):
        matches=[line for line in tex.splitlines() if '&' in line and any(cell.strip()==label for cell in line.split('&'))]
        if len(matches)!=1:return []
        cells=matches[0].split('&');idx=next(i for i,c in enumerate(cells) if c.strip()==label)
        values=[]
        for cell in cells[idx+1:]:
            cell=cell.replace('\\\\','').replace('$','').strip()
            if cell=='---':values.append(None)
            else:
                try:values.append(float(cell))
                except ValueError: return []
        return values
    for item,label in zip(summary['policy_comparison'],['RGB policy','Visual world model','Adaptive QAWM']):
        vals={r['condition']:r['value'] for r in item['values']}
        expect=[vals['task2_nominal'],vals['task2_persistent'],item['persistent_minus_nominal_pp'],None]
        check('main table '+label,tabnums(main,label)==expect)
    for item,label in zip(summary['ablation'],['Full model','No history','Pooled relations','Residual off']):
        vals={r['condition']:r['value'] for r in item['values']}
        check('main ablation '+label,tabnums(main,label)==[vals['task2_nominal'],vals['task2_persistent'],item['persistent_minus_nominal_pp'],vals['unspecified']])
        check('supp ablation '+label,tabnums(ctrl,label)==[vals['task2_nominal'],vals['task2_persistent'],vals['unspecified']])
    for item,label in zip(summary['qat'],['FP32 reference','FP16 shared QAT','INT8 PTQ','INT8 ordinary QAT','INT8 contact QAT']):
        v={r['metric']:r['value'] for r in item['values']}
        check('supp QAT '+label,tabnums(ctrl,label)==[v['episode_success_percent'],v['order_reversal_percent'],v['relative_latency']])
    for item in summary['allocation']:
        v={r['metric']:r['value'] for r in item['values']}
        check('supp budget '+item['method'],tabnums(ctrl,item['method'])==[v['episode_success_percent'],v['relative_total_latency']])
    for item,label in zip(summary['paired_release'],['Full QAWM-Contact','Single time step','Robot and action history','Past contact regions masked','Always withdraw']):
        line=next((x for x in pairtex.splitlines() if x.startswith(label+' &')),'')
        actual=re.findall(r'\d+/\d+/\d+/\d+',line)
        expected=['/'.join(str(x) for x in r['counts'].values()) for r in item['splits']]
        check('supp paired table '+label,actual==expected)
    # Check the two independent copies used by the handoff and paper agree.
    a=root/'source_snapshot/qawm-project-handoff-20261104/synthetic/SYNTHETIC_ONLY_release_pairs.json'
    check('paired source copies match',json.loads(a.read_text())==raw)
    if (root/'MANIFEST.json').exists():
        manifest=json.loads((root/'MANIFEST.json').read_text())
        known={f['path'] for f in manifest['files']}
        actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()
                and p.name!='MANIFEST.json' and '__pycache__' not in p.parts
                and not p.relative_to(root).as_posix().startswith(('reports/validation','reports/remote','reproduced/'))}
        check('immutable file inventory exact',known==actual)
        for f in manifest['files']:
            path=root/f['path']
            check('hash '+f['path'],path.is_file() and path.stat().st_size==f['bytes'] and hashlib.sha256(path.read_bytes()).hexdigest()==f['sha256'])
    else:check('manifest exists',False)
    return dict(status='PASS' if all(c['passed'] for c in checks) else 'FAIL',
        scope='synthetic provenance and aggregate reproduction, NOT experimental validity',
        n_checks=len(checks),failures=[c for c in checks if not c['passed']],checks=checks)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT);parser.add_argument('--require-measured',action='store_true');parser.add_argument('--report',default='reports/validation.json')
    args=parser.parse_args()
    try:result=validate(args.root,args.require_measured)
    except Exception as e:result=dict(status='FAIL',failures=[dict(error=str(e))])
    dest=args.root/args.report;dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='checks'},ensure_ascii=False))
    sys.exit(0 if result['status']=='PASS' else 1)
