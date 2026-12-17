#!/usr/bin/env python3
"""Compare official Qwen4 original against the already-frozen FP8 repository's
BF16 visual tensors. GET metadata and checked HTTP 206 intervals only. Stream
SHA256; save no model bytes. Stdlib only, pinned original revision, no auth.
"""
import argparse,concurrent.futures as futures,hashlib,json,math,re,time
from pathlib import Path
from urllib.request import Request,urlopen
from fetch_qwen4 import require,REV,META
MODEL='Qwen/Qwen4-35B-A3B'
ORIGINAL='c93e56b88723044caa5fb44d752795e41f7a0cc8'
BASE=f'https://huggingface.co/{MODEL}/resolve/{ORIGINAL}/'
FILES={'model.safetensors.index.json','config.json','preprocessor_config.json','video_preprocessor_config.json'}

def request(name,at=None,total=None,etag=None):
    h={'Accept-Encoding':'identity','User-Agent':'q4-original-visual/1'}
    if at is None:require(name in FILES,'unexpected metadata request')
    else:
        a,b=at
        require(re.fullmatch(r'model-[0-9]{5}-of-[0-9]{5}\.safetensors',name)and
                0<=a<=b and b-a+1<=64*2**20 and (total is None or b<total),'invalid range')
        h['Range']=f'bytes={a}-{b}'
    for j in range(4):
        try:
            with urlopen(Request(BASE+name,headers=h),timeout=180)as r:
                require(r.geturl().startswith('https://'),'insecure redirect')
                if at is None:
                    require(r.status==200,'metadata unavailable')
                    data=r.read(16*2**20)
                    require(len(data)<16*2**20,'oversized metadata')
                    return data
                require(r.status==206,'range refused, no full-shard fallback')
                c=re.fullmatch(r'bytes ([0-9]+)-([0-9]+)/([0-9]+)',r.headers.get('Content-Range',''))
                require(c is not None,'missing Content-Range')
                x,y,t=map(int,c.groups())
                require((x,y)==(a,b)and b<t and (total is None or t==total),'inconsistent Content-Range')
                e=r.headers.get('ETag','').strip('"')
                require(etag is None or e==etag,'inconsistent ETag')
                require(r.headers.get('Content-Encoding','identity').lower()=='identity','compressed transfer')
                require(r.headers.get('Content-Length',str(b-a+1))==str(b-a+1),'wrong length')
                data=r.read(b-a+2)
                require(len(data)==b-a+1,'wrong payload length')
                return data,t,e
        except ValueError:raise
        except Exception as err:
            print('retry',name,at,type(err).__name__,j,flush=True)
            if j==3:raise RuntimeError('could not read '+name)from None
            time.sleep(1<<j)

def head(name):
    a,size,tag=request(name,(0,7))
    n=int.from_bytes(a,'little')
    require(1<=n<8*2**20,'invalid safetensor header length')
    b,_,_=request(name,(8,n+7),size,tag)
    h=json.loads(b)
    return name,h,n+8,size,tag,hashlib.sha256(a+b).hexdigest()

def same_header(row,original):
    return row['shape']==original['shape'] and row['dtype']==original['dtype']

def schedule(items):
    groups=[]
    for name,a,b,k in sorted(items):
        if groups and groups[-1][0]==name and groups[-1][2]==a and b-groups[-1][1]<=32*2**20:
            cur=groups[-1];cur[2]=b;cur[3].append((a,b,k))
        else:groups.append([name,a,b,[(a,b,k)]])
    return groups

def save(f,d):
    p=f.with_suffix('.writing');p.write_text(json.dumps(d,indent=1,allow_nan=False)+'\n');p.replace(f)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fp8',type=Path,default=Path('fingerprint20.json'))
    p.add_argument('--fp8-config',type=Path,default=Path('metadata/config.json'))
    p.add_argument('--out',type=Path,default=Path('q4_original_comparison.json'))
    p.add_argument('--workers',type=int,choices=range(1,9),default=4)
    p.add_argument('--all-prefix',action='store_true',help='compare all 243 tensors in the first twenty blocks plus stem')
    a=p.parse_args()
    old=json.loads(a.fp8.read_bytes());require(old['revision']==REV and old['layers']==20,'invalid reference manifest')
    rows=old['tensors'];require(len(rows)==243,'incomplete FP8 manifest')
    original_meta={k:request(k)for k in sorted(FILES)}
    original_config=json.loads(original_meta['config.json'])
    fp_config=a.fp8_config.read_bytes()
    require(hashlib.sha256(fp_config).hexdigest()==META['config.json'],'incorrect FP8 model config')
    ix=json.loads(original_meta['model.safetensors.index.json'])['weight_map']
    vis={k:v for k,v in ix.items()if k.startswith('model.visual.')}
    require(set(rows)<=set(vis),'official original has different vision key set')
    shards=sorted(set(vis.values()))
    print('vis',len(vis),'shards',shards,flush=True)
    with futures.ThreadPoolExecutor(a.workers)as ex:
        headers={name:(h,H,s,t,sha) for name,h,H,s,t,sha in ex.map(head,shards)}
    dims={};items={}
    for k,f in vis.items():
        h,H,size,tag,__=headers[f]
        v=h[k];lo,hi=(H+d for d in v['data_offsets'])
        require(H<=lo<hi<=size,'invalid payload offset')
        dims[k]=dict(dtype=v['dtype'],shape=v['shape'])
        if k in rows:
            items[k]=(f,lo,hi,k)
            if v['dtype']=='BF16':require(hi-lo==2*math.prod(v['shape']),'invalid BF16 length')
    fpv=json.loads(fp_config)['vision_config'];v=original_config['vision_config']
    summary=dict(original=MODEL,original_revision=ORIGINAL,fp8_revision=REV,
                 original_visual_tensors=len(vis),compared_headers=len(headers),header_equal=sum(same_header(rows[k],dims[k])for k in rows),
                 vision_config_equal=v==fpv,vision_config_changed=sorted(k for k in set(v)|set(fpv)if v.get(k)!=fpv.get(k)),
                 processor_equal={k:hashlib.sha256(original_meta[k]).hexdigest()==META[k]for k in FILES if k.endswith('preprocessor_config.json')},
                 source_meta_sha={k:hashlib.sha256(v).hexdigest()for k,v in original_meta.items()},
                 source_header_sha={f:y[-1]for f,y in headers.items()},
                 all_mode=a.all_prefix,results={})
    summary['checked_tensor_count']=0
    save(a.out,summary)
    sample={k for k,v in rows.items()if (v['layer']==0 or v['layer']in (1,9,10,11,12,20)and k.endswith(('attn.proj.bias','norm2.weight','mlp.linear_fc2.weight')))}
    sel=set(rows)if a.all_prefix else sample
    groups=schedule([items[k]for k in sel])
    print('range bodies',len(groups),'tensor count',len(sel),'bytes',sum(b-a for _,a,b,_ in groups),flush=True)
    def verify(job):
        f,a,b,chunks=job;_,_,t,e,_=headers[f]
        blob,_,_=request(f,(a,b-1),t,e)
        obj={}
        for lo,hi,k in chunks:
            sha=hashlib.sha256(memoryview(blob)[lo-a:hi-a]).hexdigest()
            obj[k]=dict(file=f,first=lo,last=hi-1,expected_fp8_sha=rows[k]['sha256'],original_sha=sha,nbytes=hi-lo,
                        same_header=same_header(rows[k],dims[k]),same_payload=sha==rows[k]['sha256'])
        return obj
    with futures.ThreadPoolExecutor(a.workers)as ex:
        for i,result in enumerate(ex.map(verify,groups),1):
            summary['results'].update(result)
            summary['checked_tensor_count']=len(summary['results'])
            summary['same_payload_count']=sum(v['same_payload'] for v in summary['results'].values())
            summary['data_bytes']=sum(v['nbytes'] for v in summary['results'].values())
            print('verified HTTP 206',i,'identical',summary['same_payload_count'],'/',summary['checked_tensor_count'],flush=True)
            save(a.out,summary)
    require(set(summary['results'])==sel,'incomplete comparison')
if __name__=='__main__':main()

