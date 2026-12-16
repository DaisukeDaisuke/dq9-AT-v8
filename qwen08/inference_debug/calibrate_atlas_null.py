"""Post-hoc neutral-control subtraction for the fixed Atlas hybrid.
No inference, no fitting, no access to future frames.
"""
from pathlib import Path
import argparse,json,math
from frozen_retrieve import frames
from score_retrieval import grade,anchors

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('cache','max_final','atlas','null','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    labels,_=frames(a.cache,'real')
    prior=anchors(a.max_final,'real',labels)
    ai=json.loads(a.atlas.read_text())
    blank=json.loads(a.null.read_text())['combined']
    assert all(set(r['merged'])==set(blank) for r in ai['candidates'])
    final=[list(row)for row in prior]
    accepted=[]
    for r in ai['candidates']:
        i=r['i'];q=r['raw'];typ=str(q['species'])
        assert r['clip']==labels[i]['clip'] and r['tick']==labels[i]['tick']
        gain={k:r['merged'][k]-blank[k]for k in blank}
        top=sorted(gain,key=lambda k:-gain[k])
        gap=gain[top[0]]-gain[top[1]]
        if top[0]!=typ or gain[typ]<=0 or gap<.25:continue
        final[i]=[v for v in final[i] if v['species']is not None or math.dist(v['foot'],q['foot'])>18]+[q]
        accepted.append(dict(i=i,foot=q['foot'],species=q['species'],gain=gain[typ],margin=gap))
    result=dict(accepted=accepted,mode='existing Max raw candidate, then neutral-subtracted Qwen atlas agreement',
                thresholds=dict(min_gain=0,min_margin=.25),prior={},hybrid={})
    for k in (18,26):
        for code,pred in [('prior',prior),('hybrid',final)]:
            row=grade(labels,[[x for x in q if x['species']is not None]for q in pred],k)
            row['position']=grade(labels,pred,k)['position']
            result[code][str(k)]=row
            print(code,k,row['typed'],row['position'],flush=True)
    print('accepted',accepted,flush=True)
    a.out.write_text(json.dumps(result))

