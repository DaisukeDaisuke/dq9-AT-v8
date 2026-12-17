"""Read/verify or create a private test pack. Never commit the pack, labels, or extracted files."""
from pathlib import Path,PurePosixPath
import argparse,json,hashlib,zipfile
CORE=['all.json','sample.json','truth.json','schedule.json','held.json','far_boxes.json','probe_cases.json','roi_recipe.json','ref.json','witness/pairs.json','witness/erased.json']
MAN='PRIVATE.sha256'
def digest(blob):return hashlib.sha256(blob).hexdigest()
def expected(read):
    obj=lambda f:json.loads(read(f))
    q=obj('sample.json')+obj('all.json')
    frames={r['clip']+'_'+str(r['tick'])for r in q}
    frames.update('7534_8253_'+str(j)for j in range(6972,6988,3))
    refs=obj('ref.json');pairs=obj('witness/pairs.json');erase=obj('witness/erased.json')
    assert len(frames)==226 and len(refs)==191 and len(pairs)==11 and len(erase)==16
    assert len(obj('held.json'))==174 and len(obj('sample.json'))==47
    assert digest(read('ref.json'))==obj('roi_recipe.json')['ref_sha']
    names=set(CORE)
    names.update('frames/'+k+'.png'for k in frames)
    names.update('refs/'+k+'.png'for k in refs)
    names.update('witness/'+k+'-off.png'for k in erase)
    names.update('witness/'+r['key']+'-'+t+'.png'for r in pairs for t in ['on','off'])
    for x in names:
        p=PurePosixPath(x)
        assert '..'not in p.parts and not p.is_absolute() and '\\'not in x and ':' not in x
        assert x in CORE or (len(p.parts)==2 and p.parts[0]in ('refs','frames','witness') and p.suffix=='.png')
    return sorted(names)
def manifest(read):
    return ''.join(digest(read(q))+'  '+q+'\n'for q in expected(read)).encode()
def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['create','install','verify','check'])
    p.add_argument('file',type=Path,nargs='?')
    a=p.parse_args()
    disk=lambda f:Path(f).read_bytes()
    if a.mode=='check':
        assert manifest(disk)==Path(MAN).read_bytes()
        print('checked every extracted input');return
    if not a.file:p.error('specify the private ZIP')
    if a.mode=='create':
        with zipfile.ZipFile(a.file,'x',zipfile.ZIP_DEFLATED,compresslevel=5)as z:
            for f in expected(disk):z.writestr(f,disk(f))
            z.writestr(MAN,manifest(disk))
    with zipfile.ZipFile(a.file)as z:
        assert len(z.namelist())==len(set(z.namelist()))
        members=expected(z.read)
        assert sorted(z.namelist())==sorted(members+[MAN])
        assert manifest(z.read)==z.read(MAN)and z.testzip()is None
        if a.mode=='install':
            for f in members+[MAN]:
                p=Path(f)
                assert not p.is_symlink()and not p.parent.is_symlink()
                if p.exists():assert p.read_bytes()==z.read(f),'different existing input: '+f
            for f in members+[MAN]:
                p=Path(f);p.parent.mkdir(exist_ok=True)
                if not p.exists():p.write_bytes(z.read(f))
            assert manifest(disk)==Path(MAN).read_bytes()
        print('checked',len(members),'private input files','archive sha256',digest(a.file.read_bytes()),'manifest sha256',digest(z.read(MAN)))
if __name__=='__main__':run()
