#!/usr/bin/env python3
"""Reconstruct Qwen4's exact BF16 visual prefix from the public HF resolve endpoint. Python stdlib only.
No authentication, remote Python, whole-shard fallback, merger, final projection, or language weights.
Examples:
  python3 fetch_qwen4.py --layers 20 --plan-only
  python3 fetch_qwen4.py --layers 20 --out q4_weights
  python3 fetch_qwen4.py --layers 10 --out q4_weights
The destination is private. Do not redistribute it. Pass --expected if you have a previous public fingerprint.
"""
import argparse,concurrent.futures as cf,hashlib,json,math,os,pathlib,re,struct,time
import urllib.request as url
from pathlib import Path
MODEL='Qwen/Qwen4-35B-A3B-FP8'
REV='96ea0a8503cae69ab63ba4710bce595e50d2998e'
BASE=f'https://huggingface.co/{MODEL}/resolve/{REV}/'
META={'config.json':'fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f',
      'model.safetensors.index.json':'2b2c439ee21216b63d9fb49fe214c37f527077f4b40454a34c6e87ced12c0d28',
      'preprocessor_config.json':'87f21cf5bc2c54d3932ae6f9c1a7a7bae4fa08f622a78b92242ff291f1aaad3b',
      'video_preprocessor_config.json':'c84e9c5e79d3d05b7cdd19362a03d9b41cc1cc1af4c41b7ddabe399c1628a85a'}
# Pinned size, container ETag at initial download (informational), full header SHA-256.
PARTS={
 11:(1841239424,'6bb6acded50d282e4491b521a2ce15c33b89d803b35e8f6be68bb9cdeade28e6','e688cc590c40cd6733a2a91e1a2ed70cfa25e5f16a9281b526517d07b71c48e4'),
 31:(2380878184,'f119ce243dfdcb51fde667fedc3cb00be391db500f40a588b273397a3dd3f67f','2e9b9c33539d5821a0c45bfcb5b8e61c4b25ee52ee501cfe420cb11363fe9e61'),
 32:(3983573400,'f3690aa6e389afd656f32082f64755340762d359dd43d090d3d13988caab8011','93bda2fd0e5a939c443cbff7480b77762f68bf45aad92c881d8530de04eecf9d'),
 33:(1775814456,'4fce31ca90daab4d33675e5174ca05c5d5e9347f04a3cdead6d64660463ccab0','2d727cb90d27388cd3675ca20bb2bbb324dd4462918a5fa23325049cc0b952de')}
REFERENCE10=[[11,4489184,4502399],[31,560088104,660006759],[31,744706408,748245351],
             [32,3542687960,3641397495],[32,3926288536,3926290839],
             [33,1446948600,1553097271],[33,1743171896,1748480311]]
def require(cond,message):
    if not cond:raise ValueError(message)
def sha(x):return hashlib.sha256(x).hexdigest()
def name(j):return f'model-{j:05d}-of-00033.safetensors'
def request(filename,j=None,a=None,b=None):
    # Ranges have inclusive endpoints; the response is checked BEFORE reading the body.
    headers={'Accept-Encoding':'identity','User-Agent':'q4-visual-range/1'}
    if j is None:
        require(filename in META,'only named metadata may be fetched without a Range')
    else:
        require(name(j)==filename and 0<=a<=b<PARTS[j][0] and b-a+1<=64*2**20,'invalid range')
        headers['Range']=f'bytes={a}-{b}'
    for trial in range(4):
        try:
            with url.urlopen(url.Request(BASE+filename,headers=headers),timeout=180)as r:
                require(r.geturl().startswith('https://'),'insecure redirect')
                if j is not None:
                    require(r.status==206,'range refused; full shard is not allowed')
                    require(r.headers.get('Content-Range')==f'bytes {a}-{b}/{PARTS[j][0]}','wrong Content-Range')
                    require(r.headers.get('Content-Encoding','identity').lower()=='identity','compressed HTTP transfer')
                    require(r.headers.get('Content-Length',str(b-a+1))==str(b-a+1),'wrong response length')
                    x=r.read(b-a+2);require(len(x)==b-a+1,'short or overlong response')
                else:
                    require(r.status==200,'metadata unavailable')
                    x=r.read(16*2**20);require(len(x)<16*2**20,'metadata too large')
                return x
        except ValueError:raise
        except Exception as e:
            print('retry',filename,a,b,type(e).__name__,trial+1,flush=True)
            if trial==3:raise RuntimeError('network failure: '+filename)from None
            time.sleep(1<<trial)
def metadata(root,workers):
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    def obtain(k):
        j=None if isinstance(k,str)else k
        target=root/(k if j is None else name(j)+'.header')
        if target.exists():
            x=target.read_bytes()
        elif j is None:x=request(k)
        else:
            p=request(name(j),j,0,7)
            n=int.from_bytes(p,'little');require(1<=n<8*2**20,'header size')
            x=p+request(name(j),j,8,n+7)
        require(sha(x)==(META[k]if j is None else PARTS[j][2]),'metadata hash mismatch: '+target.name)
        if not target.exists():target.write_bytes(x)
        if j is None:return json.loads(x)
        require(len(x)==int.from_bytes(x[:8],'little')+8,'header length')
        return (len(x),json.loads(x[8:]))
    keys=list(META)+list(PARTS)
    with cf.ThreadPoolExecutor(workers)as ex:return dict(zip(keys,ex.map(obtain,keys)))
def inspect(meta):
    cfg=meta['config.json']['vision_config']
    require(cfg['model_type']=='qwen4_moe_vision' and cfg['depth']==27 and cfg['hidden_size']==1152,'unexpected model')
    ix=meta['model.safetensors.index.json']['weight_map']
    vis=[k for k in ix if k.startswith('model.visual.')]
    require(len(vis)==333 and {ix[k]for k in vis}=={name(j)for j in PARTS},'visual index')
    items={}
    for j in PARTS:
        h,header=meta[j]
        for k,v in header.items():
            if not k.startswith('model.visual.'):continue
            require(k not in items and ix[k]==name(j),'duplicate or misplaced visual key')
            a,b=(h+n for n in v['data_offsets'])
            require(v['dtype']=='BF16' and h<=a<b<=PARTS[j][0] and b-a==2*math.prod(v['shape']),'tensor size')
            layer=(int(k.split('.')[3])+1 if '.blocks.' in k else 0 if '.pos_embed.' in k or '.patch_embed.' in k else -1)
            require(0<=layer<=27 or '.merger.'in k,'unidentified visual tensor')
            items[k]=dict(shard=j,start=a,end=b-1,shape=v['shape'],dtype=v['dtype'],layer=layer)
    require(set(items)==set(vis),'header/index mismatch')
    return dict(sorted(items.items(),key=lambda kv:(kv[1]['shard'],kv[1]['start'])))
def chosen(rows,low,high):
    return {k:v for k,v in rows.items()if low<=v['layer']<=high}
def intervals(rows):
    ranges=[]
    for k,v in rows.items():
        j,a,b=v['shard'],v['start'],v['end']
        if ranges and j==ranges[-1][0]:
            require(a>ranges[-1][2],'overlap')
            if a==ranges[-1][2]+1:
                ranges[-1][2]=b;continue
        ranges.append([j,a,b])
    return ranges
def describe(rows,L):
    selected=chosen(rows,0,L);ranges=intervals(selected)
    require(len(selected)==12*L+3,'unexpected number of tensors')
    nbytes=sum(b-a+1 for j,a,b in ranges)
    require(nbytes==8849664+30479008*L,'unexpected payload size')
    return dict(tensors=len(selected),bytes=nbytes,ranges=ranges)
def build_header(rows):
    end=0;payload={}
    for k,v in rows.items():
        n=v['end']-v['start']+1
        payload[k]=dict(dtype=v['dtype'],shape=v['shape'],data_offsets=[end,end+n]);end+=n
    b=json.dumps(payload,separators=(',',':')).encode();b+=b' '*((-len(b))%8)
    return struct.pack('<Q',len(b))+b
def verify(target,header,selected,expected=None):
    hashes={};h=hashlib.sha256()
    with target.open('rb')as f:
        require(f.read(len(header))==header,'different output header')
        h.update(header)
        for k,v in selected.items():
            n=v['end']-v['start']+1
            b=f.read(n);require(len(b)==n,'prefix truncated')
            h.update(b);digest=sha(b)
            if expected:require(expected[k]['sha256']==digest,'payload mismatch: '+k)
            hashes[k]={**v,'sha256':digest,'nbytes':n}
        require(not f.read(1),'trailing data')
    return hashes,h.hexdigest()
def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--layers',type=int,choices=range(1,21),default=20)
    p.add_argument('--out',type=Path,default=Path('q4_weights'))
    p.add_argument('--meta',type=Path,default=Path('metadata'))
    p.add_argument('--workers',type=int,choices=range(1,9),default=4)
    p.add_argument('--chunk-mib',type=int,choices=range(1,65),default=32)
    p.add_argument('--plan-only',action='store_true')
    p.add_argument('--expected',type=Path,help='prior fingerprint JSON with a superset of the requested keys')
    a=p.parse_args()
    meta=metadata(a.meta,a.workers);rows=inspect(meta);L=a.layers
    ten=describe(rows,10);twenty=describe(rows,20)
    require(ten['ranges']==REFERENCE10,'reference 10 ranges do not match the actual headers')
    info=dict(model=MODEL,revision=REV,layers=L,meta=META,numbering='both source endpoints inclusive',
              header_sha256={str(j):PARTS[j][2]for j in PARTS},prefix10=ten,prefix20=twenty,
              additional_11_20=intervals(chosen(rows,11,20)),omitted_merger=intervals(chosen(rows,-1,-1)),
              selected=describe(rows,L))
    print(json.dumps(info['selected']),flush=True)
    a.out.mkdir(parents=True,exist_ok=True,mode=0o700)
    if a.plan_only:
        (a.out/'plan.json').write_text(json.dumps(info,indent=2));return
    expected=None
    if a.expected:
        old=json.loads(a.expected.read_bytes())
        require(old['model']==MODEL and old['revision']==REV and old['layers']>=L,'fingerprint model/depth')
        expected=old['tensors']
    selected=chosen(rows,0,L);head=build_header(selected)
    target=a.out/f'visual-{L}.safetensors'
    fingerprint=target.with_suffix('.json')
    if target.exists():
        if expected is None:
            require(fingerprint.is_file(),'no fingerprint found; use a fresh destination')
            expected=json.loads(fingerprint.read_bytes())['tensors']
        hashes,total=verify(target,head,selected,expected)
    else:
        part=target.with_suffix('.partial')
        # No full source shard is ever read. Each worker writes disjoint output offsets.
        with part.open('xb')as f:
            f.write(head);f.truncate(len(head)+info['selected']['bytes'])
        jobs=[];offset=len(head)
        for j,left,right in info['selected']['ranges']:
            while left<=right:
                end=min(right,left+(a.chunk_mib<<20)-1)
                jobs.append((j,left,end,offset))
                offset+=end-left+1;left=end+1
        require(offset==part.stat().st_size,'reconstruction layout')
        def fill(job):
            j,left,right,offset=job
            data=request(name(j),j,left,right)
            with part.open('r+b')as f:
                f.seek(offset);require(f.write(data)==len(data),'disk write')
            digest=sha(data)
            print('206',j,left,right,digest,flush=True)
            return [j,left,right,digest]
        with cf.ThreadPoolExecutor(a.workers)as ex:info['requests']=list(ex.map(fill,jobs))
        hashes,total=verify(part,head,selected,expected)
        part.replace(target)
    info.update(tensors=hashes,safetensors_sha256=total,file_size=target.stat().st_size)
    if fingerprint.exists():
        old=json.loads(fingerprint.read_bytes())
        require(old['safetensors_sha256']==total,'fingerprint conflict')
    else:fingerprint.write_text(json.dumps(info,indent=1))
    print('verified',len(hashes),info['selected']['bytes'],total,flush=True)
if __name__=='__main__':run()

