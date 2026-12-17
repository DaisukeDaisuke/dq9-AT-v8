"""Retrospective, explicitly selected on 220. Remove only the three ROM views traced at all seven false center-based ID-3 outputs.
Reroute to the strongest surviving reference. This diagnostic is not used in detect.py."""
from retrieval import *
from footprint import Coverage
from evaluate import summary,unique,full,sample,truth,match,read
@torch.inference_mode()
def run():
    r=read('metal_paths.json')
    exclude=sorted({w['positive_ref'][0]for w in r if w['group']=='extra'})
    assert exclude==['train-d04-c@168','train-d04-c@192','train-d04-c@200']
    idx=Matcher();rule=Coverage()
    idmap={r['idx']:k for k,rr in idx.meta.items()for r in rr}
    masked=np.array([idmap[ix]in exclude for ix in idx.geom[:,1]])
    assert (idx.geom[masked,0]==3).all()
    keep=np.where(~masked)[0]
    print('removed',int(masked.sum()),'patches',exclude)
    p=idx.p[keep]
    base=read('prefix12_footprint.json')
    d={};checks={}
    for k in plan():
        with np.load(cache/f'prefix12_{k}.npz')as a:
            q={f:a[f].copy()for f in a.files}
        assert rule.apply(q)[2]==base[k]['pred']
        use=masked[q['ix']]
        if use.any():
            f=desc(load(k,12))[use]
            alt,i=(f@p.T).max(-1)
            q['ix'][use]=keep[i.numpy()]
            q['s'][use]=alt.numpy()
            q['m'][use]=(q['s'][use]-q['n'][use])/np.maximum(1.e-6,1-q['n'][use])
        _,_,z,e=rule.apply(q)
        d[k]=dict(pred=z)
        if z!=base[k]['pred']:checks[k]=dict(base=base[k]['pred'],counterfactual=z)
    Path('metal_drop3.json').write_text(json.dumps(d))
    Path('metal_drop3_changes.json').write_text(json.dumps(dict(excluded=exclude,masked_count=int(masked.sum()),changes=checks),indent=1))
    for mode in ('typed','typed_point'):
        a=summary(unique(full+sample),d,mode)
        print(mode,a)
if __name__=='__main__':run()
