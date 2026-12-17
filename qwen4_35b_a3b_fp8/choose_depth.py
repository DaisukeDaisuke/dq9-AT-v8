"""Lock candidate tap points from diagnostic clips only. No frame labels from validation.
Rank completed-block readouts by keeping the anchor, then number of five true instances
(known timepoints), then fewer false-region boxes, then shallower depth. No thresholds
are tuned. The first observed rescue of the anchor is included for separate
comparison. Compare both models at all these taps in the same pipeline.
"""
import argparse,hashlib,json
from pathlib import Path

def read(p):return json.loads(Path(p).read_bytes())
def rank(x):
    return x[1],x[2],-x[3],-x[0]
def row(cases,point):
    assert sum(v['type']==1 for v in cases.values())==5
    assert sum(v['type']==2 for v in cases.values())==5
    assert sum(v['type']==3 for v in cases.values())==5
    scores={k:x['solo'][str(point)]['local_confirmed']for k,x in cases.items()}
    return [point,int(scores['T0']>0),sum(scores[k]>0 for k,x in cases.items()if x['type']==1),
            sum(scores[k]for k,x in cases.items()if x['type']!=1),
            sum(scores[k]for k,x in cases.items()if x['type']==2),sum(scores[k]for k,x in cases.items()if x['type']==3)]
def pick(inputs,out):
    probes=read('depth_probe.json')
    assert len(probes)==15 and {x['key'].rsplit('_',1)[0]for x in probes}=={'4697_4910','7121_7419'}
    assert {x['case']for x in probes if x['type']==1}=={'T0','T1','T2','T3','T4'}
    tables={};points={};fingerprint={}
    for model,src in inputs.items():
        src=Path(src)
        fingerprint[model]=hashlib.sha256(src.read_bytes()).hexdigest()
        d=read(src);assert d['unchanged'] and set(d['cases'])=={x['case']for x in probes}
        trial=[row(d['cases'],j)for j in range(21)]
        early=max(trial[1:11],key=rank)[0];middle=max(trial[11:20],key=rank)[0]
        anchor=next((s[0]for s in trial if s[1]),20)
        points[model]=dict(early=early,middle=middle,first_anchor=anchor)
        tables[model]=trial
    common=sorted({10,20,110}|{j for point in points.values()for j in point.values()})
    lock=dict(aligned=common,by_model=points,discovery_counts=tables,fingerprints=fingerprint)
    target=Path(out)
    with target.open('x')as f:json.dump(lock,f,indent=1)
    print(json.dumps(dict(aligned=common,by_model=points),indent=1))
    return lock
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--out',default='depth_choice.json');a.add_argument('--q4',default='depth4_trace.json')
    a.add_argument('--q38',default='depth38_trace.json')
    p=a.parse_args();pick({'4':p.q4,'38':p.q38},p.out)
if __name__=='__main__':main()

