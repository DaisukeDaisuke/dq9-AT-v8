"""Counterfactual transfer of the fixed post-hoc reference deletion to block 10.
No re-selection or fitting at 10. Same recordings as block 12; not a held-out validation."""
from branch import *
from footprint import Coverage
@torch.inference_mode()
def run():
    source=json.loads(Path('metal_drop3_changes.json').read_text())['excluded']
    meta=json.loads(Path('ref.json').read_text())
    t=Tower(10);ix=Index();rule=Coverage()
    names={r['idx']:k for k,rr in meta.items()for r in rr}
    def feat(p):
        return t([cv.imread(p)])[10][0].half().float()
    s=time.perf_counter()
    for i,(k,objs)in enumerate(meta.items()):
        ix.append(feat('refs/'+k+'.png'),objs)
        if i%25==0:print('ROM',i,round(time.perf_counter()-s,2),flush=True)
    ix.finalize()
    mask=np.array([names[j]in source for j in ix.geom[:,1]])
    kept=np.flatnonzero(~mask);p=ix.p[kept]
    print('removed patches',int(mask.sum()))
    out={};base=json.loads(Path('prefix10_footprint.json').read_text());different=[];changes={}
    def boxes(pred):return [(c,b)for c,v,b in pred]
    for i,k in enumerate(plan()):
        z=feat('frames/'+k+'.png')
        q=dict(zip(['s','n','m','ix'],ix.similarity(z)))
        raw=rule.apply(q)[2]
        if boxes(raw)!=boxes(base[k]['pred']):different.append(k)
        take=mask[q['ix']]
        if take.any():
            alt,j=(desc(z)[take]@p.T).max(-1)
            q['ix'][take]=kept[j.numpy()]
            q['s'][take]=alt.numpy()
            q['m'][take]=(q['s'][take]-q['n'][take])/np.maximum(1.e-6,1-q['n'][take])
        pred=rule.apply(q)[2]
        out[k]=dict(pred=pred)
        if boxes(pred)!=boxes(raw):changes[k]=dict(base=raw,counterfactual=pred)
        if i%25==0:print('MKV',i+1,round(time.perf_counter()-s,2),flush=True)
    Path('metal_transfer10.json').write_text(json.dumps(out))
    Path('metal_transfer10_changes.json').write_text(json.dumps(dict(excluded=source,masked_count=int(mask.sum()),changes=changes,baseline_different_ids_boxes=different),indent=1))
    print('done',len(out),'changes',len(changes),'baseline differences',different)
if __name__=='__main__':run()
