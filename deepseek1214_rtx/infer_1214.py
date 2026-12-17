"""DeepSeek 1214 image-only DQ9 full-field replay, using the earlier matcher
rules expressed in the native lattice or the exact 32x24 comparison grid.
No textual species prompts, fine tuning, patching or past-image blending.
"""
import argparse,json,time
from collections import defaultdict
from pathlib import Path
import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F
from ds_vision import Native,read,check
from rom_icon import icons
cv.setNumThreads(1)

def json_scalar(value):
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)

def dump(path,value):
    f=Path(path);p=f.with_suffix('.writing')
    p.write_text(json.dumps(value,separators=(',',':'),allow_nan=False,default=json_scalar)+'\n')
    p.replace(f)
def descriptor(x):
    y=x.half().float()
    return F.normalize(y-y.mean((0,1)),dim=-1)
def imread(f):
    x=cv.imread(str(f))
    check(x is not None and x.shape==(192,256,3),str(f))
    return x
def overlap(dst,src):
    x=np.maximum(0,np.minimum(dst[1:,None],src[None,1:])-np.maximum(dst[:-1,None],src[None,:-1]))
    return x/np.diff(dst)[:,None]
def scale(y):
    return 1.08+.005*y
def inside(box,q,sid=3):
    a,b,c,d=box
    return int(sum(s==sid and a<=(p[0]+p[2])/2<=c and b<=(p[1]+p[3])/2<=d for s,v,p in q))

class GeometryLookup:
    def __init__(self,g,meta):
        self.g=g
        self.factor_y=overlap(g.edges_y,np.arange(25)*8)
        self.factor_x=overlap(g.edges_x,np.arange(33)*8)
        self.raw_y=overlap(g.edges_y,np.arange(193))
        self.raw_x=overlap(g.edges_x,np.arange(257))
        self.shape=(g.rows,g.cols)
        self.allowed=((g.centers_y>=0)&(g.centers_y<192))[:,None]&((g.centers_x>=0)&(g.centers_x<256))[None,:]
        self.objects={};stats=defaultdict(list);seq=[]
        for k,rows in meta.items():
            use=[]
            for r in rows:
                q=np.asarray(r['mask'],dtype=np.float64)/64
                m=(self.factor_y@q@self.factor_x.T>=20/64-1e-12)&self.allowed
                s=r['sid'];a,b,c,d=r['box'];u=scale((b+d)/2)
                if m.any():
                    stats[s].append([m.sum()/u**2,(c-a)/u,(d-b)/u])
                    use.append((s,m))
                    seq.extend([s]*int(m.sum()))
            self.objects[k]=use
        self.med={s:np.median(x,axis=0)for s,x in stats.items()}
        self.ids=np.asarray(seq,dtype=np.int32)
        self.count_empty=sum(1 for rows in meta.values()if not rows)
    def icon_mask(self,m):
        a=(self.raw_y@m.astype(np.float64)@self.raw_x.T)>=20/64-1e-12
        return a&self.allowed
    def candidates(self,s,n,m,index):
        g=self.g;sid=self.ids[index]
        groups,where,stats,_=cv.connectedComponentsWithStats(((m>=.075)&(s>=.35)&self.allowed).astype(np.uint8),8)
        out=[];details=[]
        for i in range(1,groups):
            x,y,w,h,count=map(int,stats[i]);z=where==i
            peak=float(m[z].max())
            if count<2 and peak<.25:continue
            votes=np.bincount(sid[z],weights=m[z]);c=int(votes.argmax())
            u=max(0,float(g.edges_x[x]));v=max(0,float(g.edges_y[y]))
            a=min(256,float(g.edges_x[x+w]));b=min(192,float(g.edges_y[y+h]))
            cx,cy=(float(g.edges_x[x])+float(g.edges_x[x+w]))/2,(float(g.edges_y[y])+float(g.edges_y[y+h]))/2
            factor=scale(cy);expect,ww,hh=self.med[c]*np.array([factor*factor,factor,factor])
            left=max(0,cx-ww/2);top=max(0,cy-hh/2)
            right=min(256,cx+ww/2);bottom=min(192,cy+hh/2)
            expect*= (right-left)*(bottom-top)/(ww*hh)
            keep=bool(votes[c]>=.075*expect)
            details.append([c,count,peak,float(votes[c]),float(expect),keep])
            if keep:out.append([c,peak,[min(left,u),min(top,v),max(right,a),max(bottom,b)]])
        return out,details

class Atlas:
    def __init__(self,root,net,mode,points,with_icon,cache):
        self.points=points;self.g=net.geoms[mode];self.mode=mode
        source=root/'ref.json';meta=read(source);self.layout=GeometryLookup(self.g,meta)
        self.p={};self.n={};self.icons={}
        start=time.monotonic()
        empty=[k for k,v in meta.items()if not v]
        pi=len(self.layout.ids);ni=self.layout.count_empty*int(self.layout.allowed.sum())
        # Never retain per-reference tensors. Populate exact-sized arrays directly.
        # File-backed caches checkpoint completed gallery rows without duplicating RAM.
        if cache is not None:
            import hashlib
            cache=Path(cache)/mode
            cache.mkdir(mode=0o700,parents=True,exist_ok=True)
            h=hashlib.sha256(source.read_bytes())
            for k in meta:h.update((root/'refs'/(k+'.png')).read_bytes())
            signature=dict(weight=net.fp,geometry=self.g.info(),input=h.hexdigest(),dtype=str(net.dtype),points=list(points))
            manifest=cache/'cursor.json'
            if manifest.exists():
                state=read(manifest);check(state['signature']==signature,'cache context mismatch')
                begin,pstart,nstart=state['cursor']
            else:
                state={'signature':signature,'cursor':[0,0,0]};begin=pstart=nstart=0
        else:
            manifest=None;state=None;begin=pstart=nstart=0
        for j in points:
            if cache is None:
                self.p[j]=torch.empty((pi,1024),dtype=torch.float32)
                self.n[j]=torch.empty((ni,1024),dtype=torch.float32)
            else:
                def allocate(k,n):
                    f=cache/('%s_%02d.npy'%(k,j));mode0='r+' if f.is_file()else 'w+'
                    with np.errstate(all='raise'):
                        a=np.lib.format.open_memmap(f,mode=mode0,dtype=np.float32,shape=(n,1024))
                    check(a.shape==(n,1024)and a.dtype==np.float32,'invalid cached shape')
                    return torch.from_numpy(a)
                self.p[j]=allocate('positive',pi);self.n[j]=allocate('negative',ni)
        a0,b0=pstart,nstart
        for i,(k,rows)in enumerate(meta.items(),1):
            if i<=begin:continue
            im=imread(root/'refs'/(k+'.png'));pos_count=sum(int(m.sum())for s,m in self.layout.objects[k])
            neg_count=int(self.layout.allowed.sum())if not rows else 0
            for j,z in net.run(im,mode,points).items():
                x=descriptor(z)
                if not rows:self.n[j][b0:b0+neg_count]=x[self.layout.allowed]
                else:
                    write_at=a0
                    for s,m in self.layout.objects[k]:
                        v=x[m];n=len(v)
                        self.p[j][write_at:write_at+n]=v;write_at+=n
                    check(write_at==a0+pos_count,'reference order mismatch')
            a0+=pos_count;b0+=neg_count
            if manifest:
                state['cursor']=[i,a0,b0];dump(manifest,state)
            if i==begin+1 or i%20==0 or i==len(meta):print('ROM',mode,i,round(time.monotonic()-start,2),flush=True)
        check(a0==pi and b0==ni,'gallery incomplete')
        if mode=='matched':check(pi==2957 and ni==9216,'different matched index geometry')
        if with_icon:
            allc,_=icons()
            ref={j:[]for j in points}
            for i,k in enumerate(empty[:2]):
                im=imread(root/'refs'/(k+'.png'));mask=np.zeros((192,256),bool)
                for n,(b,m)in enumerate(allc.values()):
                    x=64+128*(n%2)+4*i-12;y=48+96*(n//2)+4*i-12
                    im[y:y+24,x:x+24][m]=b[m];mask[y:y+24,x:x+24]=m
                keep=self.layout.icon_mask(mask)
                for j,z in net.run(im,mode,points).items():ref[j].append(descriptor(z)[keep])
            self.icons={j:torch.cat(a)for j,a in ref.items()}
        print('atlas count',mode,self.p[points[0]].shape,self.n[points[0]].shape,flush=True)

    def decode(self,j,z,probe=None):
        f=descriptor(z).flatten(0,1)
        pos=f@self.p[j].T
        s,i=pos.max(-1);neg=f@self.n[j].T;n=neg.amax(-1)
        m=(s-n)/(1-n).clamp_min(1e-6)
        shape=self.layout.shape
        v=[x.numpy().reshape(shape)for x in (s,n,m,i)]
        del pos,neg
        raw,details=self.layout.candidates(*v)
        verified=raw
        if self.icons:
            ic=(f@self.icons[j].T).amax(-1)
            alt=v.copy();alt[2]=m.masked_fill(ic>s,-1).numpy().reshape(shape)
            verified,_=self.layout.candidates(*alt)
        out=dict(raw=raw,icon=verified)
        if probe:
            box=probe['box'];c,r=self.g.cell(*probe['xy']);q=f[r*self.g.cols+c]
            pp=self.p[j]@q
            met=self.layout.ids==3
            cmax=float(pp[met].max());rmax=float(pp[~met].max());bg=float(n[r*self.g.cols+c])
            vote=(self.layout.ids[v[3]]==3)&(v[2]>=.075)&(v[0]>=.35)
            rl=(self.g.centers_x>=box[0])&(self.g.centers_x<=box[2])
            rr=(self.g.centers_y>=box[1])&(self.g.centers_y<=box[3])
            out['probe']={'xy':list(self.g.xy(c,r)),'grid_index':[c,r],
                          's':cmax,'n':bg,'rival':rmax,'margin':(cmax-bg)/max(1e-6,1-bg),
                          'winner':int(self.layout.ids[v[3][r,c]]),'roi_votes':int(np.count_nonzero(vote&rl[None,:]&rr[:,None])),
                          'raw_count':inside(box,raw),'icon_count':inside(box,verified)}
        return out

