"""Explicit code and numerical data allowlist. Do not stage the private working tree."""
import ast,hashlib,json,sys
from pathlib import Path
CODE='benchmark4 bundle_inputs control38 detect4 download38 evaluate fetch_qwen4 make_refs match4 prior release4 rom_icon score4 tower38 vision4 audit_inputs test_fetch4 evidence4 support4 test_support4 support38 transfer4 transfer_rocks trace_depth choose_depth score_depth evidence_depth test_depth residual_depth patch_depth4 adjacent_depth fog_depth fog_ds_story fog_native_score depth_metrics compare_original4 gallery_cache'.split()
META=['fingerprint20.json','compare_hashes.json','baseline10.json']
DOC=['README.md','.gitignore','requirements.txt','requirements38.txt']
def numbers(obj):
    if isinstance(obj,dict):
        assert not set(obj)&{'truth','labels','image','mask','ground_truth','file_id','token','projection','features'}
        for v in obj.values():numbers(v)
    elif isinstance(obj,list):
        for v in obj:numbers(v)
    else:assert obj is None or isinstance(obj,(int,float))
def release(out):
    out.mkdir(exist_ok=False);(out/'results').mkdir()
    def put(name,b):
        t=b.decode()
        deny=['/'+q+'/'for q in ('workspace','tmp','home')]+['lib'+'file_','data'+':image','x-amz-'+'signature=']
        assert all(v not in t for v in deny),name
        (out/name).write_bytes(b)
    for f in CODE:
        s=Path(f+'.py').read_bytes();ast.parse(s.decode());put(f+'.py',s)
    for n in DOC+META:put(n,Path(n).read_bytes())
    numbers(json.loads(Path('baseline10.json').read_bytes()))
    for tag in ('q4_fields','q38_fields','q4_neighbours','q38_neighbours','q4_scores','q4_support','q4_support_neighbours','q38_support','q38_support_neighbours','q4_live_check','pixel_check','transfer4','transfer_rocks','transfer_occlusion','depth_transfer_numeric','depth_scores','depth_patch_numeric','depth_fog4','depth_fog38','depth_fog_pixels_only','depth_fog_synthetic4'):
        f=Path(tag+'.json')
        if not f.exists():continue
        data=json.loads(f.read_bytes())
        if tag.endswith('_fields')and len(data)!=226:continue
        if tag.endswith('_neighbours')and len(data)!=22:continue
        if tag=='q4_scores'and not any(k.startswith('q4_')for k in data['all']):continue
        if tag.endswith('_support')and len(data)!=226:continue
        numbers(data)
        put('results/'+f.name,(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n').encode())
    f=Path('q4_original_comparison.json')
    if f.exists():
        v=json.loads(f.read_bytes())
        if v.get('all_mode') and v.get('checked_tensor_count')==243 and len(v['results'])==243:
            assert v['original']=='Qwen/Qwen4-35B-A3B'
            assert all(row['file'].startswith('model-') and len(row['original_sha'])==len(row['expected_fp8_sha'])==64 for row in v['results'].values())
            put('results/'+f.name,(json.dumps(v,separators=(',',':'),allow_nan=False)+'\n').encode())
    files=sorted(p for p in out.rglob('*')if p.is_file())
    put('PUBLIC.sha256',''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(out).as_posix()+'\n'for p in files).encode())
    print('files',len(files)+1)
if __name__=='__main__':release(Path(sys.argv[1]))

