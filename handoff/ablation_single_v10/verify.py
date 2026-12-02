from pathlib import Path
import argparse,csv,gzip,hashlib,json,sys
import numpy as np
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D/'scorer'))
from isolated_endpoint_public_stop_v126 import CubeEndpointProtocol,evaluate_cube_episode
def main():
 p=argparse.ArgumentParser();p.add_argument('--render',action='store_true');a=p.parse_args()
 R=D/'recomputed';R.mkdir(exist_ok=True);records=[];summary=[];episodes=[]
 for n,h in json.loads((D/'SCORER_BINDINGS.json').read_text()).items():assert hashlib.sha256((D/'scorer'/n).read_bytes()).hexdigest()==h
 cfg=json.loads((D/'PLOT_CONFIG.json').read_text());source=list(csv.DictReader((D/'source/episodes.csv').open(encoding='utf-8')))
 for key in cfg['keys']:
  rr=[]
  with gzip.open(D/'records'/f'{key}.jsonl.gz','rt',encoding='utf-8') as f:
   for line in f:
    e=json.loads(line);trace=e['diagnostic_rows'];assert len(trace)==90
    assert [r['step'] for r in trace]==list(range(1,91))
    assert all(r['data_origin']=='reconstructed_endpoint_conditioned_fixture' for r in trace)
    result=evaluate_cube_episode(trace,protocol=CubeEndpointProtocol(**e['protocol']),termination=e['termination'],**e['context'])
    assert result==e['endpoint']
    raw=e['original_endpoint_row'];error=result['final_xy_error_m']*1e6
    assert np.isclose(error,float(raw['error_um']),rtol=1e-12,atol=1e-12)
    assert result['success']==(raw['success']=='True')
    assert raw==source[len(records)]
    x=dict(variant=key,episode=raw['episode'],error_um=error,success=result['success'])
    rr.append(x);records.append(x);episodes.append(e['episode_id'])
  assert len(rr)==128
  count=sum(x['success'] for x in rr);err=np.array([x['error_um'] for x in rr])
  summary.append(dict(variant=key,n=128,success_count=count,fail_count=128-count,success_percent=100*count/128,mean_error_um=float(err.mean()),median_error_um=float(np.median(err))))
 assert len(records)==len(set(episodes))==1152
 originals=list(csv.DictReader((D/'source/summary.csv').open(encoding='utf-8')))
 for got,old in zip(summary,originals):
  for k in got:
   assert got[k]==old[k] if k=='variant' else np.isclose(got[k],float(old[k]),rtol=1e-12,atol=1e-12)
 for name,rr in [('episodes.csv',records),('summary.csv',summary)]:
  with (R/name).open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,rr[0].keys());w.writeheader();w.writerows(rr)
 # Negative control: flipping withdrawal on a positive trajectory must fail scoring.
 with gzip.open(D/'records/full.jsonl.gz','rt',encoding='utf-8') as f:
  positive=next(json.loads(line) for line in f if json.loads(line)['endpoint']['success'])
 for r in positive['diagnostic_rows'][-10:]:r['finger_adhesion_forces_n']=[0.,1e-9]
 assert not evaluate_cube_episode(positive['diagnostic_rows'],protocol=CubeEndpointProtocol(**positive['protocol']),termination=positive['termination'],**positive['context'])['success']
 if a.render:
  import matplotlib;matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  from matplotlib.colors import to_rgb
  from matplotlib.lines import Line2D
  from matplotlib.patches import Rectangle
  from matplotlib import font_manager
  for fp in (D/'fonts').iterdir():
   if fp.suffix.lower() in ('.ttf','.otf'):font_manager.fontManager.addfont(str(fp))
  assert 'Monotype Corsiva' in {f.name for f in font_manager.fontManager.ttflist}
  rng=np.random.default_rng();rng.bit_generator.state=cfg['rng_state']
  env=dict(plt=plt,np=np,to_rgb=to_rgb,Line2D=Line2D,Rectangle=Rectangle,N=128,rows=records,summ=summary,counts=[s['success_count'] for s in summary],keys=cfg['keys'],colors=cfg['colors'],edges=cfg['edges'],rng=rng,O=R)
  exec(compile((D/'plot_body.py').read_text(encoding='utf-8'),'plot_body.py','exec'),env)
  assert len(env['shown'])==9
  for row in env['shown']:assert row['success_dots']+row['failure_dots']==128 and row['bar_percent']==row['success_dots']/128*100
  np.savez_compressed(R/'PLOT_POINTS.npz',error_um=[r['error_um'] for r in records],success=[r['success'] for r in records])
 report=dict(status='PASS',data_origin='reconstructed_copy_of_verified_experimental_summary',episodes=len(records),diagnostic_rows=90*len(records),original_scorer_used=True,all_success_flags_equal=True,all_error_points_equal=True,summary_equal=True,negative_control_pass=True,rendered=a.render)
 (R/'VALIDATION.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report))
if __name__=='__main__':main()
