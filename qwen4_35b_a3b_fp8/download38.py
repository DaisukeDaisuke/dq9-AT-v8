"""Selective download of actual Qwen/Qwen3.8-27B-FP8 ViT BF16 only, no full shard."""
import json,os,sys,pathlib,re,hashlib,time,concurrent.futures as cf
import urllib.request as url
D=pathlib.Path(os.environ.get('Q38STORE','fp8'))
D.mkdir(exist_ok=True)
REV='c3a462cc3d38cf351f3b26cbd763469eeb74ef81'
SRC='https://huggingface.co/Qwen/Qwen3.8-27B-FP8/resolve/'+REV+'/'
SH='outside.safetensors'
ETAG='573efe2185786299c0931951ac42705bd35f6a557c985e8d38ab9bf4dbfd22b0'
def fetch(name,ran=None):
    for i in range(5):
        try:
            h={'Range':'bytes=%d-%d'%ran} if ran else {}
            with url.urlopen(url.Request(SRC+name,headers=h),timeout=140) as res:
                blob=None
                if ran:
                    assert res.status==206 and res.headers['Content-Range']=='bytes %d-%d/6007102112'%ran
                    assert res.headers['ETag'].strip('"')==ETAG
                    blob=res.read();assert len(blob)==ran[1]-ran[0]+1
                return blob if ran else res.read()
        except Exception as e:
            print(type(e).__name__,name,ran,i)
            if i==4:raise RuntimeError('download failed') from None
            time.sleep(2+i)
def sha(b):return hashlib.sha256(b).hexdigest()
def config(name):
    p=D/name
    if not p.exists():p.write_bytes(fetch(name))
    return json.loads(p.read_bytes())
def main(L,attention_only=False):
    if attention_only:assert L==10
    cfg=config('config.json');pp=config('preprocessor_config.json')
    assert cfg['vision_config']['depth']==27 and pp['patch_size']==16
    idx=config('model.safetensors.index.json')['weight_map']
    h=D/'header.bin'
    if not h.exists():h.write_bytes(fetch(SH,(0,38079)))
    hd=h.read_bytes()
    assert len(hd)==38080 and int.from_bytes(hd[:8],'little')==len(hd)-8
    jo=json.loads(hd[8:])
    def keep(k):
        if not k.startswith('model.visual.'):return False
        if '.blocks.' in k:
            if attention_only and k.startswith('model.visual.blocks.9.'):
                return '.attn.' in k or '.norm1.' in k
            return int(k.split('.')[3])<L
        return ('.pos_embed.' in k or '.patch_embed.' in k)
    vals={k:v for k,v in jo.items() if keep(k)}
    assert set(vals)=={k for k in idx if keep(k)} and all(idx[k]==SH for k in vals) and len(vals)==12*L+3-6*int(attention_only)
    ranges=[]
    for k,v in sorted(vals.items(),key=lambda kv:kv[1]['data_offsets'][0]):
        a,b=[p+len(hd) for p in v['data_offsets']]
        if ranges and a==ranges[-1][1] and b-ranges[-1][0]<32*(1<<20):ranges[-1][1]=b
        else:ranges.append([a,b])
    ranges.sort(key=lambda r:0 if r[-1]==6007102112 else 1)
    def pull(r):
        a,b=r
        p=D/('%d-%d.bin'%(a,b))
        if p.exists():blob=p.read_bytes();assert len(blob)==b-a
        else:blob=fetch(SH,(a,b-1));p.write_bytes(blob)
        digest=sha(blob)
        print(a,b,len(blob),digest)
        return dict(begin=a,end=b,file=p.name,sha256=digest)
    with cf.ThreadPoolExecutor(max_workers=4) as workers: chunks=list(workers.map(pull,ranges))
    out=dict(model='Qwen/Qwen3.8-27B-FP8',revision=REV,depth=L,header_sha256=sha(hd),files=chunks,
             bytes=sum(r[1]-r[0] for r in ranges))
    key='10a' if attention_only else str(L)
    (D/f'manifest_{key}.json').write_text(json.dumps(out,indent=2))
    print(out['bytes'])
if __name__=='__main__':
    arg=sys.argv[1] if len(sys.argv)>1 else '12'
    L=10 if arg=='10a' else int(arg)
    assert 0<=L<=27
    main(L,attention_only=arg=="10a")

