"""Test the *unchanged* temporal embedding + split attention and one explicit, weight-frozen cross-pair diagnostic.
Newest pair alone is scored at the last time. All inference inputs are at or before t. Selected cases, not a holdout."""
from gallery10 import *
from tower import raster
import history
from evaluate import truth,unique,full,sample,match,read,iou
def pack_pairs(t,images):
    pix,grid=t.prep(images);assert len(images)==4 and grid.tolist()==[[1,24,32]]*4
    a=pix.view(4,768,3,2,16,16)
    assert torch.equal(a[:,:,:,0],a[:,:,:,1])
    pairs=a[:,:,:,0].view(2,2,768,3,16,16).permute(0,2,3,1,4,5).reshape(1536,-1)
    return pairs,grid.new_tensor([[2,24,32]])
def rel(a,b):
    return float((a-b).norm()/(a.norm()+1.e-8))
def scores(records):
    g={wire(w):truth(w)for w in unique(full+sample)}
    res={}
    for method in ('single','native','linked10'):
        tp=fp=fn=0;hits=[];extra=[]
        for k,row in records.items():
            t=[p for p in g[k]if p[0]==3];p=[p for p in row[method]if p[0]==3]
            a=match(t,p,'typed_point');tp+=len(a);fn+=len(t)-len(a);fp+=len(p)-len(a)
            if a:hits.append(k)
            if len(p)>len(a):extra.append(k)
        res[method]=dict(tp=tp,fp=fp,fn=fn,hits=hits,extras=extra)
    return res
@torch.inference_mode()
def run():
    data=history.rows();base=read('prefix10_footprint.json')
    t=Tower(10);ix=index(t);rule=Coverage();blk=t.model.blocks[-1]
    records={};s=time.perf_counter()
    def preds(z):return predict(ix,rule,raster(z)[0])[0]
    def norm(p):return [(c,b)for c,v,b in p]
    def snap(_,args,kwargs):
        trace['z']=args[0].clone();trace['kw']=dict(kwargs)
    for i,k in enumerate(data):
        images=history.load4(k)
        single=predict(ix,rule,t([images[-1]])[10][0])[0]
        assert norm(single)==norm(base[k]['pred']),k
        pixels,grid=pack_pairs(t,images)
        trace={}
        h=blk.register_forward_pre_hook(snap,with_kwargs=True)
        try:y=t.model(pixels,grid_thw=grid).last_hidden_state
        finally:h.remove()
        cu=trace['kw']['cu_seqlens'];assert cu.tolist()==[0,768,1536]
        z=trace['z'];kw=trace['kw']
        def changed(z):
            # Only block 10's attention scope changes. Positions and all weights are unchanged.
            return blk(z,**dict(kw,cu_seqlens=cu[[0,2]]))[-768:]
        native=y[-768:];linked=changed(z)
        # Keep the newest two frames fixed; replace both older frames with copies of this pair.
        # The first nine blocks use split attention, so repeated blocks can be reused in the cross-pair control.
        ablated=t.model(pixels[-768:].repeat(2,1),grid_thw=grid).last_hidden_state[-768:]
        ablated_linked=changed(z[-768:].repeat(2,1))
        row=dict(single=single,native=preds(native),linked10=preds(linked),
                 split=cu.tolist(),native_old_pair_rel=rel(native,ablated),native_old_pair_max=float((native-ablated).abs().max()),
                 linked_old_pair_rel=rel(linked,ablated_linked),linked_control_rel=rel(native,ablated_linked))
        records[k]=row
        print(i,k,*(str([a[0]for a in row[m]])for m in ('single','native','linked10')),row['native_old_pair_rel'],row['linked_old_pair_rel'],round(time.perf_counter()-s,2),flush=True)
        Path('temporal10.json').write_text(json.dumps(dict(records=records,metal=scores(records)),indent=1))
    print(scores(records),flush=True)
if __name__=='__main__':run()
