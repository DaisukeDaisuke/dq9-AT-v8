"""Passive native ViT readouts for Qwen4 / Qwen3.8. No optimization or model edits.
Trace and compare only the first <=20 fully loaded visual blocks. Labelled positions
are accepted solely by the diagnostic command; infer accepts only a frame schedule.
"""
import argparse, hashlib, json, os, time
from pathlib import Path
import cv2 as cv
import numpy as np
import torch
from match4 import Index, Coverage, confirmed, desc, read, plan
from rom_icon import icons
from gallery_cache import readonly_member

def raster(x):
    assert x.shape==(24*32,1152)
    return x.reshape(12,16,2,2,-1).permute(0,2,1,3,4).reshape(24,32,-1)

def prefix(x):
    a=x.view(2,768,3,2,16,16)
    assert torch.equal(a[:,:,:,0],a[:,:,:,1])
    return a[:,:,:,0].permute(1,2,0,3,4).reshape(768,-1)

class TapComplete(Exception):
    pass

class Native:
    def __init__(self,model,depth):
        self.variant=model;self.depth=depth
        if model=='4':
            from vision4 import Vision
            self.v=Vision((depth,),expected=Path('fingerprint20.json'))
            self.m=self.v.m
        else:
            from tower38 import Tower
            self.v=Tower(depth)
            self.m=self.v.model

    def digest(self):
        h=hashlib.sha256()
        for name,p in self.m.named_parameters():
            h.update(name.encode());h.update(p.detach().cpu().numpy())
        return h.hexdigest()

    @torch.inference_mode()
    def run(self,images,outs,branches=False,drop=None,full=False,xy=None):
        req=set(outs)
        assert (not branches or (xy is not None and drop is None))
        assert len(images) in (1,2) and all(x.shape==(192,256,3) and x.dtype==np.uint8 for x in images)
        if self.variant=='4':
            pixels,grid=self.v.prep(images)
        else:
            pixels,grid=self.v.prep(images)
            if len(images)==2:pixels,grid=prefix(pixels),grid[:1]
        output={};states={};fcs={};handles=[];live={}
        stop=max((2*j if j<100 else 2*(j-100)-1 for j in req),default=0)
        def tap(k,z,where):
            output[k]=raster(z)
            if not full and not branches and where==stop and stop<2*self.depth:
                raise TapComplete
        if 0 in req or branches:
            def stem(_,a):tap(0,a[0],0)
            handles.append(self.m.blocks[0].register_forward_pre_hook(stem))
        for j,block in enumerate(self.m.blocks,1):
            if j in req or branches:
                def end(_,a,y,j=j):
                    if branches:
                        assert torch.equal(live['middle']+live[2],y)
                        live.clear()
                    tap(j,y,2*j)
                handles.append(block.register_forward_hook(end))
            if 100+j in req or branches:
                def middle(_,a,j=j):
                    if branches:
                        assert torch.equal(live['input']+live[1],a[0])
                        live['middle']=a[0]
                        states[j]=cell(raster(a[0]),*xy)
                    if 100+j in req or branches and j==10:tap(100+j,a[0],2*j-1)
                handles.append(block.norm2.register_forward_pre_hook(middle))
            if branches:
                def entry(_,a):live['input']=a[0]
                handles.append(block.register_forward_pre_hook(entry))
                for code,proj in ((1,block.attn.proj),(2,block.mlp.linear_fc2)):
                    def project(mod,a,y,j=j,code=code):
                        live[code]=y
                        # One observed cell, centered over the complete feature field.
                        # Large intermediate tensors are not retained past their block.
                        fcs[j,code]=(mod,cell(as_grid(a[0]),*xy),cell(raster(y),*xy))
                    handles.append(proj.register_forward_hook(project))
            if drop and j==drop[0]:
                proj=block.attn.proj if drop[1]==1 else block.mlp.linear_fc2
                handles.append(proj.register_forward_hook(lambda mod,a,z:torch.zeros_like(z)))
        try:
            end=self.m(pixels,grid_thw=grid).last_hidden_state
            assert end.shape==(768,1152)
            if self.depth in output:assert torch.equal(output[self.depth],raster(end))
        except TapComplete:
            assert set(output)==req
        finally:
            for h in handles:h.remove()
        if branches:
            assert not live and len(states)==self.depth and len(fcs)==2*self.depth
            return output,states,fcs
        return output

def as_grid(x):
    assert x.shape[0]==768 and x.ndim==2
    return x.reshape(12,16,2,2,-1).permute(0,2,1,3,4).reshape(24,32,-1)

def feats_sha(im):
    return hashlib.sha256(im.tobytes()).hexdigest()

def write(path,value):
    path=Path(path)
    tmp=path.with_suffix('.writing')
    tmp.write_text(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n')
    tmp.replace(path)

def image(path):
    a=cv.imread(str(path))
    assert a is not None and a.shape==(192,256,3) and a.dtype==np.uint8, str(path)
    return a

class Gallery:
    def __init__(self,net,outs,model_sig,cache,use_icons=True):
        self.ix={j:Index() for j in outs}
        self.rule=Coverage()
        self.bank={}
        meta=read('ref.json')
        paths={j:cache/('gallery_%03d.npz'%j)for j in outs}if cache else {}
        content=hashlib.sha256(Path('ref.json').read_bytes())
        refs={k:Path('refs')/(k+'.png')for k in meta}
        for src in refs.values():content.update(src.read_bytes())
        content.update(model_sig.encode())
        content.update(str(use_icons).encode())
        if use_icons:
            sprites,description=icons()
            content.update(json.dumps(description,sort_keys=True).encode())
        sig=content.hexdigest()
        miss=[]
        for j in outs:
            if j not in paths or not paths[j].is_file():miss.append(j);continue
            with np.load(paths[j],allow_pickle=False)as d:
                assert int(d['point'])==j and str(d['sig'])==sig
                g=self.ix[j]
                g.p=torch.from_numpy(readonly_member(paths[j],'p'));g.n=torch.from_numpy(readonly_member(paths[j],'n'));g.geom=readonly_member(paths[j],'geom')
                if use_icons:self.bank[j]=torch.from_numpy(readonly_member(paths[j],'icons'))
        if miss:
            start=time.monotonic()
            for i,(k,obj) in enumerate(meta.items(),1):
                for j,x in net.run([image(refs[k])],miss).items():self.ix[j].append(x,obj)
                if i==1 or i%20==0 or i==len(meta):
                    print('ROM',i,round(time.monotonic()-start,2),flush=True)
            for j in miss:
                self.ix[j].finalize()
                self.ix[j].pos.clear();self.ix[j].neg.clear()
            if use_icons:
                banks={j:[]for j in miss}
                empty=[k for k,v in meta.items()if not v]
                for n,bg in enumerate(empty[:2]):
                    im=image(refs[bg]);mask=np.zeros(im.shape[:2],np.bool_)
                    for i,(b,m)in enumerate(sprites.values()):
                        x=64+128*(i%2)+4*n-12;y=48+96*(i//2)+4*n-12
                        im[y:y+24,x:x+24][m]=b[m];mask[y:y+24,x:x+24]=m
                    active=mask.reshape(24,8,32,8).sum((1,3))>=20
                    for j,f in net.run([im],miss).items():banks[j].append(desc(f.half().float())[active])
                self.bank.update({j:torch.cat(v)for j,v in banks.items()})
            for j,p in paths.items():
                if j not in miss:continue
                g=self.ix[j]
                bank={'icons':self.bank[j].numpy()} if use_icons else {}
                tmp=p.with_suffix('.writing.npz')
                np.savez(tmp,p=g.p.numpy(),n=g.n.numpy(),geom=g.geom,sig=sig,point=j,**bank)
                tmp.replace(p)
        for g in self.ix.values():
            assert g.p.shape==(2957,1152) and g.n.shape==(9216,1152)
            assert np.array_equal(g.geom[:,0],self.rule.ids)

    def match(self,point,z):
        q=dict(zip(('s','n','m','ix'),self.ix[point].similarity(z.half().float())))
        return self.rule.apply(q),q

    def veto(self,point,z,q):
        sim=(desc(z.half().float())@self.bank[point].T).amax(-1).numpy()
        w=q.copy();w['m']=q['m'].copy();w['m'][sim>q['s']]=-1
        return self.rule.apply(w)[2],sim

def fixed_index(x,y,b):
    a=np.arange(32)*8+4;c=np.arange(24)*8+4
    m=(a>=b[0])&(a<=b[2]);n=(c>=b[1])&(c<=b[3])
    out=m[None,:]&n[:,None]
    assert out[y,x], (x,y,b)
    return out

def center_match(box,pred,sid=3):
    return sum(c==sid and box[0]<=(p[0]+p[2])/2<=box[2] and box[1]<=(p[1]+p[3])/2<=box[3]for c,v,p in pred)

def cell(z,x,y):
    return z[y,x]-z.mean((0,1))

def unit(z):
    return z/z.norm().clamp_min(1e-12)

def branch_values(d,p,n,r):
    z=unit(d)
    return [float(z@p),float(z@n),float(z@r),
            float((z@p-z@n)/(1-z@n).clamp_min(1e-6)),float(z@(p-r)),float(d.norm())]

def projected(mod,a,d,axis,den,heads=False):
    c=a*(mod.weight.T@axis)/den
    y0=float(d@axis/den)
    err=abs(float(c.sum())-y0)
    assert err<1e-4,err
    balance=c.reshape(16,-1).sum(-1) if heads else c
    return [y0,int(balance.argmax()),float(balance.max()),int(balance.argmin()),float(balance.min()),err]

def inspect(g,j,z,x,y,b,stable=None):
    (components,kept,pred,evidence),q=g.match(j,z)
    ix=g.ix[j]
    a=desc(z.half().float())
    f=a[y,x]
    pos=ix.p@f;neg=ix.n@f
    ismetal=torch.as_tensor(ix.geom[:,0]==3)
    p=int(pos.masked_fill(~ismetal,-2).argmax());r=int(pos.masked_fill(ismetal,-2).argmax());n=int(neg.argmax())
    m=float((pos[p]-neg[n])/(1-neg[n]).clamp_min(1e-6))
    active=(q['s']>=.35)&(q['m']>=.075)
    _,cc,stat,_=cv.connectedComponentsWithStats(active.astype(np.uint8),8)
    ci=int(cc[y,x]);area=int(stat[ci,4])if ci else 0
    winner=ix.geom[q['ix'],0]
    sim_m=(a[stable]@ix.p[ismetal].T).amax(-1).numpy()
    mr=(sim_m-q['n'][stable])/np.maximum(1-q['n'][stable],1e-6)
    veto,ico=g.veto(j,z,q)
    v=dict(s=float(pos[p]),n=float(neg[n]),r=float(pos[r]),margin=m,winner=int(winner[y,x]),
           rival=int(ix.geom[r,0]),p=p,neg=n,rival_ref=r,roi_m=float(np.max(mr)),
           roi_vote=int(np.count_nonzero(((winner==3)&active)[stable])),
           cell_component=area,singleton_reject=bool(area==1 and q['m'][y,x]<.25),
           ion=float(ico[y,x]),cell_icon=bool(ico[y,x]>q['s'][y,x]),local_components=center_match(b,components),
           local_raw=center_match(b,pred),local_icon=center_match(b,veto),raw=pred,icon=veto)
    return v,(ix.p[p],ix.n[n],ix.p[r])

def context(g,trace,x,y,b):
    all_out,middles,fcs=trace
    roi=fixed_index(x,y,b)
    target={}
    for j in range(21):
        z=all_out[j]
        v,(p,n,r)=inspect(g,j,z,x,y,b,roi)
        if j:
            inz,at,ot=cell(all_out[j-1],x,y),middles[j],cell(z,x,y)
            t,ta,tn=fcs[j,1];m,ma,mn=fcs[j,2]
            den=ot.norm().clamp_min(1e-12)
            axis=p-.75*n
            att=projected(t,ta,tn,axis,den,True)
            mlp=projected(m,ma,mn,axis,den)
            if j==10:
                # Independent readout with references from exactly the attention tap.
                v['attention_readout']=inspect(g,100+j,all_out[100+j],x,y,b,roi)[0]
            v['block']=[branch_values(z0,p,n,r)for z0 in (inz,at,ot)]
            v['attn']=att;v['mlp']=mlp
            v['recon_error']=abs(float((ot-inz)@axis/den)-att[0]-mlp[0])
            assert v['recon_error']<1e-4
        target[j]=v
    return target

def images(k):
    now=image(Path('frames')/(k+'.png'))
    for d in ('history','history38','depth_extra_history'):
        p=Path(d)/(k+'_-30.png')
        if p.is_file():return image(p),now
    from match4 import decode
    clip,tick=k.rsplit('_',1);t=int(tick)
    src=Path(os.environ['MKVS'])/(clip+'.mkv')
    (_,old),(_,checked)=decode(src,[t-7.5,t])
    assert np.array_equal(now,checked),'frame does not match the frozen query'
    p=Path('depth_extra_history')/(k+'_-30.png')
    p.parent.mkdir(mode=0o700,exist_ok=True)
    assert cv.imwrite(str(p),old)
    return old,now

def diagnosis(net,g,args,sig):
    cases=read(args.probes)
    out={}
    for row in cases:
        k=row['key'];old,now=images(k);x,y=[q//8 for q in row['xy']];b=row['box']
        a=out[row['case']]=dict(type=row['type'],frames=[feats_sha(old),feats_sha(now)])
        for mode,ims in (('solo',[now]),('pair',[old,now])):
            a[mode]=context(g,net.run(ims,range(21),True,xy=(x,y)),x,y,b)
            for j in range(21):
                if mode=='solo':continue
                v=a['solo'][j]
                v['local_confirmed']=center_match(b,[q for q in v['icon'] if q[0]!=3 or confirmed(q[2],a['pair'][j]['raw'])])
                if j==10:
                    att=v['attention_readout']
                    aux=a['pair'][j]['attention_readout']
                    att['local_confirmed']=center_match(b,[q for q in att['icon'] if q[0]!=3 or confirmed(q[2],aux['raw'])])
        print('TRACE',row['case'],[(j,a['solo'][j]['winner'],round(a['solo'][j]['margin'],3),a['solo'][j]['local_confirmed'])for j in (6,9,10,12,15,17,20)],flush=True)
        write(args.out,dict(cases=out,unchanged=False))
    assert net.digest()==sig
    write(args.out,dict(cases=out,unchanged=True))

def infer(net,g,args,sig):
    keys=plan() if args.frame_plan is None else read(args.frame_plan)
    assert len(keys)==len(set(keys))
    out={};s=time.monotonic()
    for i,k in enumerate(keys,1):
        now=image(Path('frames')/(k+'.png'))
        v={};verify=set()
        readouts=net.run([now],args.points)
        if i==1:
            all_blocks=net.run([now],args.points,full=True)
            assert set(readouts)==set(all_blocks) and all(torch.equal(v,all_blocks[j])for j,v in readouts.items())
            print('identity: early exit and full prefix produce exactly the same tapped outputs',flush=True)
        for j,z in readouts.items():
            (_,_,plain,_),q=g.match(j,z)
            icon,_=g.veto(j,z,q)
            v[j]=dict(raw=plain,icon=icon,confirmed=icon)
            if any(c==3 for c,_,_ in icon):verify.add(j)
        if verify:
            old,_=images(k)
            for j,z in net.run([old,now],verify).items():
                pair=g.match(j,z)[0][2]
                v[j]['pair']=pair
                v[j]['confirmed']=[p for p in v[j]['icon']if p[0]!=3 or confirmed(p[2],pair)]
        out[k]=v
        if i==1 or i%15==0 or i==len(keys):
            print('SCORED',i,len(keys),round(time.monotonic()-s,2),flush=True)
            write(args.out,out)
    assert net.digest()==sig

def depth(p):
    return p-100 if p>=100 else p

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=('4','38'),required=True)
    p.add_argument('--probes',type=Path);p.add_argument('--frame-plan',type=Path)
    p.add_argument('--cache',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--points',nargs='+',type=int)
    p.add_argument('--loaded-depth',type=int,help='keep a fixed native prefix for private gallery cache reuse')
    a=p.parse_args()
    if bool(a.probes)==bool(a.points):p.error('specify --probes or --points')
    if a.probes:a.points=list(range(21))+[110]
    if any(not 0<=depth(j)<=20 or j==100 for j in a.points):p.error('bad check point')
    L=max(max(map(depth,a.points)),1)
    if a.loaded_depth is not None:
        if not L<=a.loaded_depth<=20:p.error('incompatible loaded depth')
        L=a.loaded_depth
    net=Native(a.model,L)
    sig=net.digest()
    print('WEIGHTS',sig,flush=True)
    if a.cache:a.cache.mkdir(parents=True,exist_ok=True,mode=0o700)
    g=Gallery(net,a.points,sig,a.cache)
    if a.probes:diagnosis(net,g,a,sig)
    else:infer(net,g,a,sig)
if __name__=='__main__':main()

