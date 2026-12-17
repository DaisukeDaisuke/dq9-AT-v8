"""Optional byte-level comparison of the two already downloaded prefixes. Not needed for inference."""
import json,hashlib
from pathlib import Path
def digests(d):
    d=Path(d)
    m=json.loads((d/'manifest_27.json').read_bytes())
    h=(d/'header.bin').read_bytes()
    assert hashlib.sha256(h).hexdigest()==m['header_sha256']
    src=json.loads(h[8:]); out={}
    for r in m['files']:
        blob=(d/r['file']).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==r['sha256']
        for k,v in src.items():
            if not k.startswith('model.visual.') or '.merger.' in k:continue
            a,b=[i+len(h)-r['begin']for i in v['data_offsets']]
            if a<0 or b>len(blob):continue
            out[k]=dict(dtype=v['dtype'],shape=v['shape'],nbytes=b-a,sha256=hashlib.sha256(blob[a:b]).hexdigest())
    return m['revision'],out
if __name__=='__main__':
    a,av=digests('weights')
    b,bv=digests('fp8')
    c=json.load(open('fp8/config.json'));d=json.load(open('weights/config.json'))
    check=dict(original=a,fp8=b,processor_equal=json.load(open('weights/preprocessor_config.json'))==json.load(open('fp8/preprocessor_config.json')),
        vision_config_equal=c['vision_config']==d['vision_config'],equal=sum(bv[k]==av[k]for k in av),
        all_tensors=len(av),bytes=sum(q['nbytes']for q in av.values()),mismatch=[k for k in bv if av[k]!=bv[k]])
    assert len(av)==len(bv)==327
    print(check)
    Path('comparison.json').write_text(json.dumps(dict(**check,fp8_tensor_hashes=bv,original_tensor_hashes=av),indent=1))
