"""Replay a copy-only rank-one edit on the whole gallery and all fields, with unchanged decoder, thresholds and classes.
Only the direction of a selected cell is edited at construction. The saved outputs contain no weight vectors."""
from patch_ops import *
from patch_cache9 import load,home
from retrieval import plan
from branch import Index
from evaluate import read,truth,match,full,sample,unique,wire,summary
from compare_max import compare
from icon10 import count
from history import rows,load4
from detect import decode
import os,time
def stats(d):
    kept=[w for w in unique(full+sample)if wire(w)!=recipe()['key']]
    left=[w for w in kept if wire(w)not in rows()]
    return dict(all=count(d),paired209=compare(full,d),paired209_metal=compare(full,d,metal=True),non_anchor=summary(kept,d,'typed_point'),outside14=summary(left,d,'typed_point'))
def diff(a,b):
    return {k:dict(old=a[k]['pred'],new=b[k]['pred'])for k in a if normalize(a[k]['pred'])!=normalize(b[k]['pred'])}
def before(k):
    if k in rows():return load4(k)[-2:]
    d=Path('patch_history');d.mkdir(exist_ok=True)
    cur=cv.imread('frames/'+k+'.png');filename=d/(k+'.png')
    if filename.is_file():return cv.imread(str(filename)),cur
    clip,tick=k.rsplit('_',1);tick=int(tick);assert tick>=8
    path=Path(os.environ['MKVS'])/(clip+'.mkv')
    (_,old),(_,fresh)=decode(path,[tick-7.5,tick])
    assert np.array_equal(fresh,cur)and cv.imwrite(str(filename),old)
    return old,cur
def stage_two(k,t,variant='native'):
    path=home/(variant+'_'+k+'.npy')
    if k in rows()and path.is_file():return torch.from_numpy(np.load(path,allow_pickle=False))
    past,now=before(k)
    memo={}
    def store(_,a):memo['z']=a[0]
    h=t.model.blocks[-1].register_forward_pre_hook(store)
    try:pair(t,past,now)
    finally:h.remove()
    return memo['z']
def cell(q,ix,xy):
    x,y=(v//8 for v in xy)
    return dict(s=float(q['s'][y,x]),n=float(q['n'][y,x]),m=float(q['m'][y,x]),winner=int(ix.geom[q['ix'][y,x],0]),
                prototype_id=int(q['ix'][y,x]))
def staged(t,z,kw):return raster(t.model.blocks[-1](z,**kw))[0]
@torch.inference_mode()
def run():
    s=time.perf_counter()
    base=Tower(10);prior=hash_state(base);copy1=independent(base)
    kw=last_kw(base,cv.imread('frames/'+recipe()['key']+'.png'))
    ex=from_cache(load);info,key=edit(base,copy1,ex,kw)
    print('patch',info,flush=True)
    ix0=index(base);ix=Index();rule=Coverage();meta=get('ref.json')
    for i,(k,objs)in enumerate(meta.items()):
        z=load('rom',k)
        y=staged(copy1,z,kw);ix.append(y,objs)
        if i%50==0:print('ROM',i,round(time.perf_counter()-s,2),flush=True)
    ix.finalize();assert np.array_equal(ix.geom,ix0.geom)
    d0=get('prefix10_footprint.json');a0=get('icon_vectors.json')
    icon=icon_bank(copy1,icons()[0])
    copy2=independent(copy1);skew(copy2)
    names=['raw','icon','confirmed','confirmed_skew'];out={n:{}for n in names}
    replay=[];extra={};leaks={};ixcells={}
    qset=set(rows());order=list(dict.fromkeys([recipe()['key']]+rows()+plan()))
    linked=get('gate10.json')['native_and_icon']['predictions']
    for i,k in enumerate(order):
        if not (home/('field_'+k+'.npy')).exists():raise FileNotFoundError('run patch_cache9.py first')
        z=load('field',k)
        # Same untouched prefix in both arms; run the unedited last block for every field as a replay check.
        p0,q0=predict(ix0,rule,staged(base,z,kw))
        if normalize(p0)!=normalize(d0[k]['pred']):replay.append(k)
        f,h=capture_last(copy1,z,kw)
        response=(h-h.mean((0,1)))@key
        leaks[k]=[float(response.abs().max()),float(response.abs().mean())]
        p,q=predict(ix,rule,f)
        out['raw'][k]=dict(pred=p)
        p,qicon=grid_outputs(ix,rule,f,icon);out['icon'][k]=dict(pred=p)
        if k==recipe()['key']:
            x=recipe()['xy']
            ixcells['single_before']=cell(q0,ix0,x);ixcells['single_after']=cell(q,ix,x)
        if any(c==3 for c,v,b in p)or k in qset:
            rec={}
            for variant,t,tag in [('native',copy1,'confirmed'),('skew',copy2,'confirmed_skew')]:
                zx=stage_two(k,t,variant)
                v,w=capture_last(t,zx,kw);video,cq=predict(ix,rule,v)
                rec[variant]=video
                if k==recipe()['key']:
                    x=recipe()['xy'];ixcells[variant+'_after']=cell(cq,ix,x)
                    ixcells[variant+'_transfer']=float(local(w,x)@key)
                    beforeq=predict(ix0,rule,staged(base,zx,kw))[1];ixcells[variant+'_before']=cell(beforeq,ix0,x)
                out[tag][k]=dict(pred=[a for a in p if a[0]!=3 or confirmed(a[2],video)])
            extra[k]=rec
            if k==recipe()['key']:print('target',ixcells,p,rec,flush=True)
        else:
            for tag in ('confirmed','confirmed_skew'):out[tag][k]=dict(pred=p)
        if i%25==0 or i==13:
            print('MKV',i+1,round(time.perf_counter()-s,2),'differences',len(replay),'metal sites',len(extra),flush=True)
            Path('patch_local_progress.json').write_text(json.dumps(dict(cell=ixcells,stream=out,temporal=extra)))
    assert len(order)==226 and not replay,replay
    ck1=state_check(base,prior,copy1,['blocks.9.mlp.linear_fc2.weight'])
    ck2=state_check(base,prior,copy2,['blocks.9.mlp.linear_fc2.weight','patch_embed.proj.weight'])
    for k,d in out.items():Path('patch_'+k+'.json').write_text(json.dumps(d))
    bases={'raw':d0,'icon':a0,'confirmed':linked,'confirmed_skew':linked}
    changed={name:diff(bases[name],out[name])for name in names}
    indicators={name:stats(out[name])for name in names}
    out=dict(patch=info,control=ck1,combined_control=ck2,baseline_replay_differences=replay,
         original={k:stats(v)for k,v in bases.items()if k!='confirmed_skew'},metrics=indicators,
         changed=changed,cell=ixcells,activity=leaks,temporal=extra)
    Path('patch_local_result.json').write_text(json.dumps(out,indent=1))
    print('done',len(order),ck1,ck2,flush=True)
    for n in names:print(n,len(changed[n]),indicators[n]['all']['metal'],indicators[n]['all']['center'],flush=True)
if __name__=='__main__':run()
