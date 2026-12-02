"""Compare independently measured resolution probes; never manufacture pass flags."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def compare(first,second):
    a=json.loads(Path(first).read_text());b=json.loads(Path(second).read_text())
    ca=json.loads((Path(first).parent/'scene-manifest.json').read_text())
    cb=json.loads((Path(second).parent/'scene-manifest.json').read_text())
    source_a=json.loads((Path(first).parent/'scene-source-hashes.json').read_text())
    source_b=json.loads((Path(second).parent/'scene-source-hashes.json').read_text())
    if source_a!=source_b:raise ValueError('Paired convergence requires identical scene source hashes')
    allowed={'physics_hz'}
    difference={k:[ca.get(k),cb.get(k)] for k in set(ca)|set(cb) if ca.get(k)!=cb.get(k)}
    if set(difference)-allowed:raise ValueError('Paired probe configs differ beyond timestep: '+str(difference))
    if max(ca['physics_hz'],cb['physics_hz'])!=2*min(ca['physics_hz'],cb['physics_hz']):raise ValueError('Need exact2x timestep refinement')
    metrics={};checks={}
    for probe in ['table_support']:
        pa=np.asarray(a['physics_evidence'][probe]['object_position_m']);pb=np.asarray(b['physics_evidence'][probe]['object_position_m'])
        metrics[probe+'_position_difference_m']=float(np.linalg.norm(pa-pb))
    for stage in ['contact','separated']:
        ga=np.asarray(a['physics_evidence']['adhesive_break'][stage]['finger_gaps_m'])
        gb=np.asarray(b['physics_evidence']['adhesive_break'][stage]['finger_gaps_m'])
        metrics[stage+'_gap_max_difference_m']=float(np.max(np.abs(ga-gb)))
        metrics[stage+'_worst_penetration_m']=float(max(0.,-min(ga.min(),gb.min())))
    va=a['physics_evidence']['freefall']['vz_m_s'];vb=b['physics_evidence']['freefall']['vz_m_s']
    metrics['freefall_velocity_relative_difference']=abs(va-vb)/max(abs(vb),1e-12)
    checks['support_agreement']=metrics['table_support_position_difference_m']<=1e-6
    checks['contact_agreement']=metrics['contact_gap_max_difference_m']<=1e-6
    checks['separation_agreement']=metrics['separated_gap_max_difference_m']<=2e-6
    checks['bounded_penetration']=max(metrics['contact_worst_penetration_m'],metrics['separated_worst_penetration_m'])<=1e-6
    checks['freefall_agreement']=metrics['freefall_velocity_relative_difference']<=.03
    checks['both_contact_probes_pass']=all(r['physics_checks'].get('adhesive_break') is True for r in [a,b])
    return dict(checks=checks,passed=all(checks.values()),metrics=metrics,configuration_difference=difference,
        inputs=[dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest()) for p in [first,second]])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('first');p.add_argument('second');p.add_argument('--output',required=True);a=p.parse_args()
    out=Path(a.output)
    if out.exists():raise FileExistsError('Preserve prior comparison')
    out.write_text(json.dumps(compare(a.first,a.second),indent=2))
