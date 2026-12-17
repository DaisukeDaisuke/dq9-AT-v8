"""Optional depth-matched control: Qwen3.8 native Transformers 5.8.0 (not the Qwen4 5.27 environment).
Use Q38STORE to point at a locally verified 20+ block Qwen3.8-27B-FP8 prefix.
Optional PREFIX9_CACHE must have been built for these exact inputs with Qwen3.8's frozen first nine blocks.
No baseline detector or model files are changed. No Qwen3.8 weights enter Qwen4.
"""
from pathlib import Path
import hashlib,json,os,time
import cv2 as cv,numpy as np,torch
from match4 import Index,plan,Coverage,desc,confirmed,decode,read,wire
from tower38 import Tower,raster,packed
from rom_icon import icons
class Control:
    def __init__(self):
        self.net=Tower(20)
        self.layers=(10,20)
        self.ix={j:Index()for j in self.layers};self.rule=Coverage()
        self.cache=Path(os.environ['PREFIX9_CACHE']) if os.getenv('PREFIX9_CACHE')else None
        if self.cache:
            self.index={(r['kind'],r['key']):r for r in read(self.cache/'index.json')}
            assert len(self.index)==417
        self.kw={}
        def save(_,a,kwargs):self.kw.update(kwargs)
        hook=self.net.model.blocks[9].register_forward_pre_hook(save,with_kwargs=True)
        try:self.net([cv.imread('frames/4697_4910_1165.png')])
        finally:hook.remove()
    def direct(self,im):
        return {j:x[0]for j,x in self.net([im],taps=(10,)).items()}
    def process(self,kind,key,im,control=False):
        if not self.cache:return self.direct(im)
        record=self.index[kind,key]
        assert record['source_sha256']==hashlib.sha256(im.tobytes()).hexdigest()
        x=np.load(self.cache/(kind+'_'+key+'.npy'),allow_pickle=False)
        assert hashlib.sha256(x).hexdigest()==record['feature_sha256']
        z=torch.from_numpy(x);out={}
        for i in range(9,20):
            z=self.net.model.blocks[i](z,**self.kw)
            if i+1 in self.layers:out[i+1]=raster(z)[0]
        if control:
            raw=self.direct(im)
            for j,y in out.items():
                rel=float((raw[j]-y).norm()/raw[j].norm())
                print('prefix-check',j,rel,flush=True);assert rel<1e-4
        return out
    def pair(self,old,now):
        t=self.net
        pix,g=t.prep([old,now])
        a=pix.view(2,768,3,2,16,16)
        assert torch.equal(a[:,:,:,0],a[:,:,:,1])
        px=a[:,:,:,0].permute(1,2,0,3,4).reshape(768,-1)
        out={}
        def keep(_,a,y):out[10]=raster(y)[0]
        handle=t.model.blocks[9].register_forward_hook(keep)
        try:out[20]=raster(t.model(px,grid_thw=g[:1]).last_hidden_state)[0]
        finally:handle.remove()
        return out
    def gallery(self):
        meta=read('ref.json');s=time.monotonic()
        for i,(k,objects)in enumerate(meta.items(),1):
            im=cv.imread('refs/'+k+'.png')
            for j,y in self.process('rom',k,im,i==1).items():self.ix[j].append(y,objects)
            if i==1 or i%20==0 or i==len(meta):print('ROM',i,round(time.monotonic()-s,2),flush=True)
        for index in self.ix.values():index.finalize()
        items=icons()[0];empty=[k for k,v in meta.items()if not v]
        bank={j:[]for j in self.layers}
        for n,bg in enumerate(empty[:2]):
            im=cv.imread('refs/'+bg+'.png');mask=np.zeros(im.shape[:2],np.bool_)
            for i,(b,m)in enumerate(items.values()):
                x=64+128*(i%2)+4*n-12;y=48+96*(i//2)+4*n-12
                im[y:y+24,x:x+24][m]=b[m]
                mask[y:y+24,x:x+24]=m
            active=mask.reshape(24,8,32,8).sum((1,3))>=20
            for j,y in self.direct(im).items():bank[j].append(desc(y.half().float())[active])
        self.bank={j:torch.cat(v)for j,v in bank.items()}
    def match(self,j,y):
        q=dict(zip(('s','n','m','ix'),self.ix[j].similarity(y.half().float())))
        return self.rule.apply(q)[2],q
    def run(self,k,now,old,control=False):
        out={};use=[]
        features=self.process('field',k,now,control)if k else self.direct(now)
        for j,z in features.items():
            r,q=self.match(j,z)
            sim=(desc(z.half().float())@self.bank[j].T).amax(-1).numpy()
            q['m'][sim>q['s']]=-1
            p=self.rule.apply(q)[2]
            out[j]=dict(raw=r,icon=p,confirmed=p)
            if any(c==3 for c,v,b in p):use.append(j)
        if use:
            a=old()if callable(old)else old
            features=self.pair(a,now)
            for j in use:
                video=self.match(j,features[j])[0]
                out[j]['pair']=video
                out[j]['confirmed']=[v for v in out[j]['icon']if v[0]!=3 or confirmed(v[2],video)]
        return out
def previous_field(k,current):
    p=Path('history38')/(k+'_-30.png')
    if p.is_file():return cv.imread(str(p))
    prepared=Path('history')/p.name
    if prepared.is_file():return cv.imread(str(prepared))
    clip,n=k.rsplit('_',1);tick=int(n);assert tick>=8
    (_,old),(_,now)=decode(Path(os.environ['MKVS'])/(clip+'.mkv'),[tick-7.5,tick])
    assert np.array_equal(current,now);p.parent.mkdir(exist_ok=True)
    assert cv.imwrite(str(p),old)
    return old
@torch.inference_mode()
def main():
    net=Control();net.gallery()
    names=plan();out={};s=time.monotonic()
    for i,k in enumerate(names,1):
        im=cv.imread('frames/'+k+'.png')
        out[k]=net.run(k,im,lambda:previous_field(k,im),i==1)
        if i==1 or i%20==0 or i==len(names):
            print('FIELD',i,round(time.monotonic()-s,2),flush=True)
            Path('q38_fields.json').write_text(json.dumps(out))
    if Path('patch_new/schedule.json').is_file():
        extra={}
        for r in read('patch_new/schedule.json'):
            prefix='patch_new/%02d_'%r['index']
            old,cur=[cv.imread(prefix+which+'.png')for which in ('old','now')]
            assert hashlib.sha256(old.tobytes()+cur.tobytes()).hexdigest()==r['hash']
            extra[r['key']]=net.run(None,cur,old)
        Path('q38_neighbours.json').write_text(json.dumps(extra))
    print('complete',len(out),flush=True)
if __name__=='__main__':main()
