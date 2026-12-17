#!/usr/bin/env python3
"""DeepSeek-V4.1-Flash-1214's official vision prefix only. Stdlib, no code
execution or credentials from the Hub; no full shard fallback.
"""
import argparse,concurrent.futures as cf,hashlib,json,math,os,re,struct,time
from pathlib import Path
from urllib.request import Request,urlopen
ID='deepseek-ai/DeepSeek-V4.1-Flash-1214'
REV='1589ebaad349c28fa53ee02584ff0b48c1728522'
BASE=f'https://huggingface.co/{ID}/resolve/{REV}/'
INDEX_SHA='defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e'
KNOWN={'model.safetensors.index.json':INDEX_SHA,'config.json':"8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879"}
def check(x,m):
    if not x:raise ValueError(m)
def sha(x):return hashlib.sha256(x).hexdigest()
def request(file,span=None,size=None,etag=None):
    h={'Accept-Encoding':'identity','User-Agent':'dq9-1214-vision-byte-prefix/1'}
    if span is None:check(file in KNOWN,'metadata only')
    else:
        a,b=span;check(re.fullmatch(r'model-[0-9]{5}-of-00048\.safetensors',file)and
             0<=a<=b and b-a+1<=32*2**20 and (size is None or b<size),'invalid requested range')
        h['Range']=f'bytes={a}-{b}'
    for i in range(4):
        try:
            with urlopen(Request(BASE+file,headers=h),timeout=140)as r:
                check(r.geturl().startswith('https://'),'insecure redirect')
                if span is None:
                    check(r.status==200,'metadata status')
                    x=r.read(16*2**20);check(0<len(x)<16*2**20,'metadata size')
                    return x
                check(r.status==206,'HTTP range refused, no fallback')
                o=re.fullmatch(r'bytes ([0-9]+)-([0-9]+)/([0-9]+)',r.headers.get('Content-Range',''))
                check(o is not None,'Content-Range missing')
                x,y,n=map(int,o.groups());e=r.headers.get('ETag','').strip('"')
                check((x,y)==(a,b)and b<n and (size is None or n==size),'invalid Content-Range bounds')
                check(etag is None or e==etag,'ETag changed')
                check(r.headers.get('Content-Encoding','identity').lower()=='identity','payload encoding')
                check(r.headers.get('Content-Length',str(b-a+1))==str(b-a+1),'content length')
                p=r.read(b-a+2);check(len(p)==b-a+1,'short or long range')
                return p,n,e
        except ValueError:raise
        except Exception as e:
            print('retry',file,span,type(e).__name__,i,flush=True)
            if i==3:raise RuntimeError('cannot read '+file)from None
            time.sleep(1<<i)
def metadata(root,k):
    f=root/k
    if f.exists():x=f.read_bytes()
    else:
        x=request(k);check(sha(x)==KNOWN[k],'metadata digest');f.write_bytes(x)
    check(sha(x)==KNOWN[k],'metadata digest '+k)
    return json.loads(x)
def header(f):
    x,n,e=request(f,(0,7));H=int.from_bytes(x,'little')
    check(0<H<16*2**20,'header bound')
    y,_,_=request(f,(8,H+7),n,e)
    return f,dict(length=H+8,total=n,etag=e,head_sha=sha(x+y),keys=json.loads(y))
def layers(i,depth):
    sel={}
    for k,f in i.items():
        if k in ('vision.patch_embed.proj.bias','vision.patch_embed.proj.weight'):sel[k]=(f,0);continue
        m=re.fullmatch(r'vision\.blocks\.([0-9]+)\.[a-z0-9_.]+',k)
        if m and int(m[1])<depth:sel[k]=(f,int(m[1])+1)
    check(len(sel)==2+8*depth,'missing or extra selected tensor')
    return sel
def layout(pick,h):
    out={}
    for k,(f,l)in sorted(pick.items(),key=lambda a:(a[1][1],a[0])):
        x=h[f];d=x['keys'][k]
        a,b=[x['length']+t for t in d['data_offsets']]
        width={'BF16':2,'F16':2,'F32':4,'F8_E4M3':1,'F8_E5M2':1}[d['dtype']]
        check(x['length']<=a<b<=x['total'] and b-a==width*math.prod(d['shape']),'invalid tensor size')
        out[k]=dict(shard=f,a=a,b=b,layer=l,dtype=d['dtype'],shape=d['shape'])
    return out
def packed(layout):
    head={};jobs=[];cur=0
    for k,r in layout.items():
        n=r['b']-r['a'];head[k]=dict(dtype=r['dtype'],shape=r['shape'],data_offsets=[cur,cur+n])
        jobs.append((r['shard'],r['a'],r['b'],cur,k));cur+=n
    h=json.dumps(head,separators=(',',':')).encode();h+=b' '*((-len(h))%8)
    return struct.pack('<Q',len(h))+h,jobs,cur
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--layers',type=int,choices=range(5,21),default=20)
    ap.add_argument('--meta',type=Path,default=Path('official'))
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--workers',type=int,choices=range(1,9),default=6)
    ap.add_argument('--plan-only',action='store_true')
    a=ap.parse_args();a.meta.mkdir(exist_ok=True,mode=0o700);a.out.mkdir(exist_ok=True,mode=0o700)
    cc=metadata(a.meta,'config.json')['vision_config'];ix=metadata(a.meta,'model.safetensors.index.json')['weight_map']
    check((cc['num_hidden_layers'],cc['hidden_size'],cc['patch_size'])==(32,1024,14),'vision metadata')
    sel=layers(ix,a.layers)
    with cf.ThreadPoolExecutor(a.workers)as p:
        hused={}
        for f,h in p.map(header,sorted({f for f,l in sel.values()})):
            hused[f]=h;print('header',f,h['length'],h['head_sha'],flush=True)
    m=layout(sel,hused);h,job,n=packed(m)
    doc=dict(model=ID,revision=REV,layers=a.layers,config=cc,tensors=m,bytes=n,
            sources={f:{k:v for k,v in h.items()if k!='keys'}for f,h in hused.items()})
    name=a.out/('visual-%02d'%a.layers);plan=name.with_suffix('.plan.json')
    plan.write_text(json.dumps(doc,indent=1))
    print('PREFIX',a.layers,'tensors',len(m),'bytes',n,'dtypes',sorted({r['dtype']for r in m.values()}),flush=True)
    if a.plan_only:return
    out=name.with_suffix('.safetensors');part=out.with_suffix('.partial')
    with part.open('xb')as f:f.write(h);f.truncate(len(h)+n)
    # Compact adjacent ranges sourced from the same shard. Each fetched block still only contains selected tensors.
    groups=[]
    for f,x,y,dst,k in sorted(job):
        if groups and groups[-1][0]==f and groups[-1][2]==x and y-groups[-1][1]<=32*2**20:
            g=groups[-1];g[2]=y;g[3].append((x,y,dst,k))
        else:groups.append([f,x,y,[(x,y,dst,k)]])
    def fill(g):
        f,x,y,seq=g
        meta=hused[f];data,_,_=request(f,(x,y-1),meta['total'],meta['etag'])
        d={}
        with part.open('r+b')as o:
            for a,b,dst,k in seq:
                z=memoryview(data)[a-x:b-x]
                o.seek(len(h)+dst);check(o.write(z)==b-a,'failed write')
                d[k]=sha(z)
        return d
    with cf.ThreadPoolExecutor(a.workers)as p:
        for i,rows in enumerate(p.map(fill,groups),1):
            for k,d in rows.items():m[k]['sha256']=d
            print('HTTP 206 verified',i,'/',len(groups),flush=True)
    hh=hashlib.sha256()
    with part.open('rb')as f:
        check(f.read(len(h))==h,'reconstructed header')
        hh.update(h)
        for k,r in m.items():
            b=f.read(r['b']-r['a']);check(sha(b)==r['sha256'],'reconstructed tensor '+k)
            hh.update(b)
        check(not f.read(1),'unexpected trailing data')
    part.replace(out)
    doc['sha256']=hh.hexdigest()
    name.with_suffix('.json').write_text(json.dumps(doc,indent=1))
    print('verified',out.name,len(m),n,doc['sha256'])
if __name__=='__main__':main()

