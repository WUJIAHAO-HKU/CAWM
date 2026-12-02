from pathlib import Path
import argparse,csv,gzip,hashlib,json,sys
import numpy as np
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D/'scorer'))
from isolated_endpoint_public_stop_v126 import CubeEndpointProtocol,evaluate_cube_episode
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--render',action='store_true');args=ap.parse_args();R=D/'recomputed';R.mkdir(exist_ok=True)
 for n,h in json.loads((D/'SCORER_BINDINGS.json').read_text()).items():assert hashlib.sha256((D/'scorer'/n).read_bytes()).hexdigest()==h
 source=list(csv.DictReader((D/'source/episodes.csv').open(encoding='utf-8')));index=json.loads((D/'INDEX.json').read_text());reg=json.loads((D/'CONFIGURATIONS.json').read_text());records=[];summary=[];links=[];data=np.zeros((3,3,3,4));H=[1,5,10];K=[8,16,32,64];PREC=['FP32','FP16','W8A8'];positive=None
 assert len(reg)==36 and len(index)==4608
 for cfg in reg:
  key=cfg['configuration_id'];rr=[];ids=[]
  with gzip.open(D/'records'/f'{key}.jsonl.gz','rt',encoding='utf-8') as f:
   for lineno,line in enumerate(f):
    e=json.loads(line);raw=e['source_row'];assert raw==source[len(records)]
    assert e['configuration']==cfg['configuration']
    assert index[len(records)]==dict(episode_id=e['episode_id'],archive=f'records/{key}.jsonl.gz',record_line=lineno)
    trace=e['diagnostic_rows'];assert len(trace)==90 and [r['step'] for r in trace]==list(range(1,91))
    result=evaluate_cube_episode(trace,protocol=CubeEndpointProtocol(**e['protocol']),termination=e['termination'],**e['context']);assert result==e['endpoint']
    error=result['final_xy_error_m']*1e6;assert np.isclose(error,float(raw['final_planar_error_um']),rtol=1e-12,atol=1e-12);assert result['success']==(raw['success']=='True')
    t=e['timing'];calls=np.array(t['call_seconds']);plan=np.array(t['planning_seconds']);assert len(calls)==len(plan)==len(t['call_records'])==80
    assert np.isfinite(calls).all() and np.all((plan>0)&(plan<=calls)) and not t['measured_wall_clock']
    for i,row in enumerate(t['call_records']):
     assert row['configuration']==e['configuration'] and row['control']==i+1
     assert row['call_seconds']==calls[i] and row['planning_seconds']==plan[i]
     assert row['timing']['planning_ms']==plan[i]*1000
     assert np.isclose(row['reconstructed_clock_end_s']-row['reconstructed_clock_start_s'],calls[i],rtol=1e-10)
     if i:assert row['reconstructed_clock_start_s']==t['call_records'][i-1]['reconstructed_clock_end_s']
    latency=float(calls.mean());assert np.isclose(latency,float(raw['episode_mean_decision_latency_s']),rtol=1e-12,atol=1e-12)
    row=dict(configuration=key,scenario_id=e['scenario_id'],success=result['success'],error_um=error,mean_call_seconds=latency);rr.append(row);records.append(row);ids.append(e['episode_id'])
    if result['success'] and positive is None:positive=e
  assert len(rr)==128 and len(set(ids))==128
  c=e['configuration'];h=c['horizon'];k=c['candidates'];precision=c['profile'];errors=np.array([r['error_um'] for r in rr]);count=sum(r['success'] for r in rr)
  sr=100*count/128;lat=float(np.mean([r['mean_call_seconds'] for r in rr]));err=float(errors.mean())
  data[:,H.index(h),PREC.index(precision),K.index(k)]=[sr,lat,err]
  summary.append(dict(H=h,K=k,precision=precision,I=c['iterations'],n=128,success_count=count,success_percent=sr,mean_decision_latency_s=lat,mean_final_error_um=err,median_final_error_um=float(np.median(errors))))
  for metric,value in [('success_percent',sr),('mean_decision_latency_s',lat),('mean_final_error_um',err)]:links.append(dict(metric=metric,H=h,K=k,precision=precision,value=value,episode_ids=ids))
 originals=list(csv.DictReader((D/'source/summary.csv').open(encoding='utf-8')))
 for new,old in zip(summary,originals):
  for k in old:assert new[k]==old[k] if k=='precision' else np.isclose(new[k],float(old[k]),rtol=1e-12,atol=1e-12)
 assert len(records)==4608 and len(links)==108
 for r in positive['diagnostic_rows'][-10:]:r['finger_adhesion_forces_n']=[0.,1e-9]
 assert not evaluate_cube_episode(positive['diagnostic_rows'],protocol=CubeEndpointProtocol(**positive['protocol']),termination=positive['termination'],**positive['context'])['success']
 for name,rr in [('episodes.csv',records),('summary.csv',summary)]:
  with (R/name).open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,rr[0].keys());w.writeheader();w.writerows(rr)
 (R/'CELL_LINKS.json').write_text(json.dumps(links,indent=2),encoding='utf-8');np.save(R/'HEATMAP.npy',data)
 pixel_equal=None
 if args.render:
  import matplotlib;matplotlib.use('Agg')
  from matplotlib import font_manager
  for fp in (D/'fonts').iterdir():font_manager.fontManager.addfont(str(fp))
  import plot;plot.D=R;plot.draw(data)
  from PIL import Image
  pixel_equal=bool(np.array_equal(np.asarray(Image.open(D/'reference/figure.png')),np.asarray(Image.open(R/'RECONSTRUCTED_budget_grid.png'))))
 report=dict(status='PASS',origin='reconstructed_copy_of_verified_experimental_summary',configurations=36,episodes=4608,diagnostic_rows=414720,timing_calls=368640,heatmap_cells=108,all_cell_values_match=True,unchanged_endpoint_scorer=True,timing_arrays_compatible=True,negative_control=True,rendered=args.render,png_pixel_equal=pixel_equal)
 (R/'VALIDATION.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report))
if __name__=='__main__':main()
