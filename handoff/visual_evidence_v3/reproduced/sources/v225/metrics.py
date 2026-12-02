import numpy as np,json,sys
from pathlib import Path
def audit(trace,estimate):
    # Truth is consulted here only, after per-frame visual inference.
    truth=[json.loads(l) for l in Path(trace).read_text().splitlines()]
    data=[json.loads(l) for l in Path(estimate).read_text().splitlines()]
    vals=[]
    for d in data:
        y=truth[round(d['t']*120)-1]['y']
        vals.append([d['t'],d['valid'],d['score'] if d['valid'] else -1,y[23],y[24]])
    a=np.array(vals);v=a[:,1]==1;s=a[:,3]>.01
    def counts(mask):
        return dict(n=int(mask.sum()),available=int((mask&v).sum()),supported=int((mask&s).sum()),
            TP=int((mask&v&s&(a[:,2]>=.5)).sum()),FN=int((mask&v&s&(a[:,2]<.5)).sum()),
            FP=int((mask&v&~s&(a[:,2]>=.5)).sum()),TN=int((mask&v&~s&(a[:,2]<.5)).sum()))
    return dict(all=counts(np.ones(len(a),bool)),initial=counts(a[:,0]<6),airborne=counts(a[:,4]>10),
        stable_tail=counts(a[:,0]>a[-1,0]-1),example=data[0],
        missed_times=a[(s&((~v)|(a[:,2]<.5))),0].tolist(),false_positive_times=a[(~s&v&(a[:,2]>=.5)),0].tolist())
if __name__=='__main__':
    report=audit(sys.argv[1],sys.argv[2]);Path(sys.argv[3]).write_text(json.dumps(report,indent=2));print(json.dumps(report)[:1600])
