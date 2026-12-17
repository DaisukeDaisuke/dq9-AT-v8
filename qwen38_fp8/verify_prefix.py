"""Validate pinned partial visual tensors by dtype/shape/bytes/SHA256. Does not read/download the original model."""
from pathlib import Path
import sys,json,hashlib
def obj(p):return json.loads(Path(p).read_bytes())
def sha(x):return hashlib.sha256(x).hexdigest()
def verify(arg='12'):
    dev=Path('fp8')
    cmp=obj('comparison.json');met=obj('checkpoint.json')
    assert cmp['fp8']==met['revision']=='c3a462cc3d38cf351f3b26cbd763469eeb74ef81'
    assert cmp['fp8_tensor_hashes']==cmp['original_tensor_hashes']
    assert obj(dev/'config.json')['vision_config']==met['vision']
    assert obj(dev/'preprocessor_config.json')==met['processor']
    for k,v in obj('provenance.json')['metadata_sha256'].items():
        assert sha((dev/k).read_bytes())==v,k
    head=(dev/'header.bin').read_bytes()
    src=json.loads(head[8:]);depth=10 if arg=='10a' else int(arg)
    h=dev/('manifest_'+arg+'.json')
    if not h.is_file():
        h=min((q for q in dev.glob('manifest_*.json')if q.stem.split('_')[-1].isdigit() and int(q.stem.split('_')[-1])>=depth),key=lambda p:int(p.stem.split('_')[-1]))
    m=obj(h)
    assert m['model']==met['model']and m['revision']==met['revision'] and sha(head)==m['header_sha256']
    assert len(head)==met['header_size']
    found={}
    for r in m['files']:
        blob=(dev/r['file']).read_bytes()
        assert sha(blob)==r['sha256'] and len(blob)==r['end']-r['begin']
        for k,v in src.items():
            if k not in cmp['fp8_tensor_hashes']:continue
            if '.blocks.' in k and int(k.split('.')[3])>=depth:continue
            if arg=='10a' and k.startswith('model.visual.blocks.9.') and not ('.norm1.'in k or '.attn.'in k):continue
            a,b=[i+len(head)-r['begin'] for i in v['data_offsets']]
            if a<0 or b>len(blob):continue
            found[k]=dict(dtype=v['dtype'],shape=v['shape'],nbytes=b-a,sha256=sha(blob[a:b]))
            assert found[k]==cmp['fp8_tensor_hashes'][k], k
    nbytes=sum(e['nbytes']for e in found.values())
    assert dict(weights=len(found),bytes=nbytes)==met['prefixes'][arg]
    print('verified',arg,len(found),'tensors',nbytes,'bytes')
if __name__=='__main__':verify(sys.argv[1] if len(sys.argv)>1 else '12')
