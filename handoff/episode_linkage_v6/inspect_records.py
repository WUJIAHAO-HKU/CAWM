"""Inspect links or export a single synthetic episode without a native runtime."""
from pathlib import Path
import argparse,sqlite3,json
import numpy as np
from engine import unpack_trace,unpack_plans
from storage import open_database
D=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser();p.add_argument('--metric');p.add_argument('--episode');p.add_argument('--out',type=Path);a=p.parse_args()
    db=open_database(D);db.row_factory=sqlite3.Row
    if a.metric:
        rows=[dict(r) for r in db.execute('SELECT e.id,e.model_id,e.condition,e.case_index,e.success,l.role FROM links l JOIN episodes e ON e.id=l.episode_id WHERE l.metric_id=? ORDER BY e.id',(a.metric,))]
        print(json.dumps(dict(metric=a.metric,episodes=rows,count=len(rows),successes=sum(r['success'] for r in rows)),ensure_ascii=False,indent=2))
    if a.episode:
        r=db.execute('SELECT * FROM episodes WHERE id=?',(a.episode,)).fetchone()
        if r is None:raise SystemExit('Episode not found')
        record={k:r[k] for k in r.keys() if k not in ('trace','plans')}
        print(json.dumps(record,ensure_ascii=False,indent=2))
        if a.out:
            a.out.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.out/'trace.npz',**unpack_trace(r['trace']))
            plans=unpack_plans(r['plans'])
            for q in plans:q['predicted_state']=q['predicted_state'].tolist()
            (a.out/'candidates.json').write_text(json.dumps(plans),encoding='utf-8')
            (a.out/'episode.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
            cfg=db.execute('SELECT definition_json FROM models WHERE id=?',(r['model_id'],)).fetchone()[0]
            (a.out/'synthetic_controller.json').write_text(cfg,encoding='utf-8')
            ledger=[dict(x) for x in db.execute('SELECT * FROM costs WHERE episode_id=? ORDER BY plan_index,component',(a.episode,))]
            (a.out/'assumed_costs.json').write_text(json.dumps(ledger,indent=2),encoding='utf-8')
    db.close()
if __name__=='__main__':main()
