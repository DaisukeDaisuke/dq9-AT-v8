"""Summaries of observed layer transfers and the query-only patch.
Writes only numerical, anonymized aggregates to the public results directory.
Per-frame labels, feature vectors and edit bytes remain in private inputs.
"""
import argparse, json
from pathlib import Path
from score4 import unique,full,sample,wire,truth,group,compare,met,triple
from score_depth import read,output,rects

def summarize(trace):
    assert trace['unchanged']
    result={}
    for tag,mode in ((0,'solo'),(1,'pair')):
        z={}
        for k,case in trace['cases'].items():
            r=case[mode]
            rows=[]
            for j in range(21):
                q=r[str(j)]
                a=[j,q['s'],q['n'],q['r'],q['margin'],q['winner'],q['roi_vote'],q['cell_component'],
                  q['local_components'],q['local_raw'],q['local_icon'],q.get('local_confirmed',None)]
                if 'block' in q:
                    a.extend(([v[3]for v in q['block']],q['attn'][:1],q['mlp'][:1],q['recon_error']))
                def compact(v):
                    if isinstance(v,(tuple,list)):return [compact(x)for x in v]
                    if isinstance(v,float):return round(v,6)
                    return v
                rows.append(compact(a))
            att=r['10'].get('attention_readout')
            z[k]=dict(probe_type=case['type'],taps=rows,attention10=[att[n]for n in ('s','n','r','margin','winner',
                'roi_vote','cell_component','local_raw','local_icon','local_confirmed')if n in att] if att else None)
        result[tag]=z
    return result
def patch_eval(patch,probes,details):
    assert details['unchanged']
    base=read('q4_fields.json');j=str(details['layer']);assert set(patch)==set(base)
    rr=unique(full+sample)
    key=next(r['key']for r in probes if r['case']=='T0')
    assert sum(wire(w)==key for w in rr)==1
    outs={}
    for mode in ('raw','icon','confirmed'):
        b={k:dict(pred=v[j][mode])for k,v in base.items()}
        c={k:dict(pred=v[mode])for k,v in patch.items()}
        d={}
        for tag,pts in [('all220',rr),('other219',[w for w in rr if wire(w)!=key]),('matched_validation100',[w for w in rr if w['clip'] in ('4374_4427','7534_8253')]),
                        ('anchor1',[w for w in rr if wire(w)==key])]:
            d[tag]=dict(base=group(pts,b),patched=group(pts,c),transitions=compare(pts,b,c),
                         changed_geometry=sum(rects(b[wire(w)]['pred'])!=rects(c[wire(w)]['pred'])for w in pts))
        evidence={}
        for k,records in b.items():
            # Numerical score only; this collection survives no private file publication.
            if k not in {r['key']for r in probes if r['type'] in (2,3)}:continue
            evidence[k]=[records['pred'],c[k]['pred']]
        def alias(box,pp):
            l,t,r,b=box
            return sum(c0==3 and l<=(a[0]+a[2])/2<=r and t<=(a[1]+a[3])/2<=b for c0,_,a in pp)
        regions={r['case']:[alias(r['box'],pred)for pred in evidence[r['key']]]for r in probes if r['type'] in (2,3)}
        outs[mode]=dict(samples=d,probe_false_region=regions)
        print(mode,[(k,triple(v['base']['center']),triple(v['patched']['center']),v['base']['metal'],v['patched']['metal'])
                    for k,v in d.items()],flush=True)
    return outs
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace4',type=Path,default=Path('depth4_trace.json'))
    p.add_argument('--trace38',type=Path,default=Path('depth38_trace.json'))
    p.add_argument('--transfer',type=Path,default=Path('depth_transfer_numeric.json'))
    p.add_argument('--patch',type=Path);p.add_argument('--probe',type=Path,default=Path('depth_probe.json'))
    p.add_argument('--edit',type=Path,default=Path('patch_depth_diagnostic.json'))
    p.add_argument('--patch-out',type=Path,default=Path('depth_patch_numeric.json'))
    a=p.parse_args()
    output({'4':summarize(read(a.trace4)),'38':summarize(read(a.trace38))},a.transfer)
    if a.patch:output(patch_eval(read(a.patch),read(a.probe),read(a.edit)),a.patch_out)
if __name__=='__main__':main()

