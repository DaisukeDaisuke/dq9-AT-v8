"""Import only public processed numerical detections and checkpoint checksums from the frozen reference branch.
Run optionally with its qwen38_fp8 directory. Inference does not consult these outputs."""
from pathlib import Path
import hashlib,json,sys
BASE='b4f5135e6e4821d68c5584bbc4121a7f72e98507add597c7cf84687ca7ace628'
def get(p):return json.loads(p.read_bytes())
def safe(o):
    if isinstance(o,dict):
        for v in o.values():safe(v)
    elif isinstance(o,list):
        for v in o:safe(v)
    else:assert isinstance(o,(int,float))or o is None
def dump(p,d):p.write_text(json.dumps(d,separators=(',',':'))+'\n')
def import_baseline(root):
    src=root/'results'
    checks={k:h for h,k in (line.split('  ',1)for line in (root/'PUBLIC.sha256').read_text().splitlines())}
    def checked(p):
        assert hashlib.sha256(p.read_bytes()).hexdigest()==checks[p.relative_to(root).as_posix()]
        return get(p)
    a=checked(root/'comparison.json')
    assert a['fp8']=='c3a462cc3d38cf351f3b26cbd763469eeb74ef81'
    fp=get(Path('fingerprint20.json'))
    oldhash=a['fp8_tensor_hashes']
    chk={}
    for n in [10,20]:
        q={k:r for k,r in fp['tensors'].items()if r['layer']<=n}
        assert all(r[v]==oldhash[k][v] for k,r in q.items() for v in ('shape','dtype','nbytes'))
        chk[n]={'tensors':len(q),'bytes':sum(x['nbytes']for x in q.values()),
            'same_hash':sum(r['sha256']==oldhash[k]['sha256']for k,r in q.items())}
    dump(Path('compare_hashes.json'),dict(baseline_commit=BASE,base_model_revision=a['fp8'],target_revision=fp['revision'],prefixes=chk))
    data={'raw':checked(src/'prefix10_footprint.json'),'icon':checked(src/'icon_vectors.json'),
          'confirmed':checked(src/'temporal_scores.json')['gate10']['native_and_icon']['predictions'],
          'copy_confirmed':checked(src/'patch_confirmed.json')}
    for name,d in data.items():assert len(d)==(220 if name=='confirmed'else 226)
    safe(data);dump(Path('baseline10.json'),data)
    print(chk)
if __name__=='__main__':import_baseline(Path(sys.argv[1]))
