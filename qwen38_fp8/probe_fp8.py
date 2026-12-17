import urllib.request as url,json,concurrent.futures as cf
from pathlib import Path
D=Path('fp8_probe')
D.mkdir(exist_ok=True)
REV='c3a462cc3d38cf351f3b26cbd763469eeb74ef81'
id='Qwen/Qwen3.8-27B-FP8'
urlbase='https://huggingface.co/'
def get(k):
    p=D/k
    if not p.exists():
        u='api/models/'+id+'/revision/'+REV+'?blobs=true' if k=='api.json' else id+'/resolve/'+REV+'/'+k
        with url.urlopen(urlbase+u,timeout=120) as r:
            print(k,r.status,r.headers.get("x-repo-commit"));p.write_bytes(r.read())
    return json.loads(p.read_bytes())
with cf.ThreadPoolExecutor(max_workers=4)as pool:
    api,cfg,idx,pp=list(pool.map(get,['api.json','config.json','model.safetensors.index.json','preprocessor_config.json']))
print(api['sha']);print(cfg['vision_config'])
from collections import Counter
names=Counter(v for k,v in idx['weight_map'].items()if 'visual.' in k)
print(names);print([(v['rfilename'],v['size'],v['lfs']['sha256'])for v in api['siblings'] if v['rfilename']in names])
for file in names:
    u=urlbase+id+'/resolve/'+REV+'/'+file
    with url.urlopen(url.Request(u,headers={'Range':'bytes=0-131071'}),timeout=120)as r:
        print(r.status,r.headers.get('Content-Range'),r.headers.get('ETag'))
        assert r.status==206
        blob=r.read();l=int.from_bytes(blob[:8],'little');print('header',l)
        assert l+8<=len(blob)
        (D/'header.bin').write_bytes(blob[:l+8]);d=json.loads(blob[8:l+8])
        print(Counter(v['dtype']for k,v in d.items()if 'visual.' in k));print(Counter(v['dtype']for k,v in d.items() if k!='__metadata__'))
        print([(k,v)for k,v in d.items()if 'patch_embed' in k or 'visual.blocks.0.attn.qkv' in k])
