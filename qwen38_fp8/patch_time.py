"""Temporal-only model copy: exact equal-frame preservation at the entrance; no frame after the decision."""
from patch_ops import *
from temporal10 import scores
from history import rows,load4
from evaluate import match,truth,wire,unique,full,sample
from icon10 import count
from patch_cache9 import home,path
def summarize(records):
    labels={wire(w):truth(w)for w in unique(full+sample)};ghost=get('ghost10.json')
    stats={};direct=scores({k:dict(single=v['single'],native=v['native'],linked10=v['skew'])for k,v in records.items()})
    for j in ('single','native','skew'):
        a=direct['linked10' if j=='skew'else j]
        prev=[]
        for k in a['extras']:
            p=[q for q in records[k][j]if q[0]==3];g=[q for q in labels[k]if q[0]==3]
            matches=match(g,p,'typed_point')
            for i,(c,s,b)in enumerate(p):
                if not any(h==i for _,h in matches)and confirmed(b,ghost[k]['previous']):prev.append(k)
        stats[j]=dict(tp=a['tp'],fp=a['fp'],fn=a['fn'],extras=a['extras'],previous_at_same_position=prev)
    return stats
@torch.inference_mode()
def run():
    t=Tower(10);prior=hash_state(t);edited=independent(t);info=skew(edited)
    ix=index(t);rule=Coverage();records={}
    old=get('temporal10.json')['records']
    home.mkdir(mode=0o700,parents=True,exist_ok=True)
    for i,k in enumerate(rows()):
        past,now=load4(k)[-2:]
        row={field:old[k][field]for field in ('single','native')}
        for name,model in [('native',t),('skew',edited)]:
            pix,g=pack_two(model,past,now)
            memo={}
            def save(_,a):memo['z']=a[0]
            h=model.model.blocks[-1].register_forward_pre_hook(save)
            try:f=raster(model.model(pix,grid_thw=g).last_hidden_state)[0]
            finally:h.remove()
            np.save(home/(name+'_'+k+'.npy'),memo['z'].cpu().numpy(),allow_pickle=False)
            p,q=grid_outputs(ix,rule,f)
            if name=='native':assert normalize(p)==normalize(row['native']),k
            else:row['skew']=p
        records[k]=row
        print(i,k,normalize(row['native']),normalize(row['skew']),flush=True)
    checks=state_check(t,prior,edited,['patch_embed.proj.weight'])
    summary=summarize(records)
    base=get('icon_vectors.json')
    for k,v in records.items():base[k]['pred']=[p for p in base[k]['pred']if p[0]!=3 or confirmed(p[2],v['skew'])]
    out=dict(records=records,comparison=summary,static_with_icon_and_skew_confirmation=count(base),weights=checks,transfer=info)
    Path('patch_time.json').write_text(json.dumps(out,indent=1))
    print(summary,checks,info,flush=True)
if __name__=='__main__':run()
