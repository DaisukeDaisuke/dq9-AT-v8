"""Build a clean local code+numeric-results release. No network. Explicit allowlist; inspect before any external publication."""
import json,hashlib,csv,sys,ast
from pathlib import Path
PY='''audit_paths branch bundle_inputs capture causal compare compare_max detect download download_fp8 evaluate export_inputs
footprint frames10 intervene make_refs metal metal_control metal_erasure position prepare probe_fp8 reference_recipe references
release retrieval singletons smoke summarize ten ten_audit ten_trace tower trace514 transfer10 verify_prefix'''.split()
PRED='''prefix9 prefix9_footprint shared9 attention10 attention10_footprint prefix10 prefix10_footprint prefix12 prefix12_support
prefix12_footprint project514 edgecut12 metal_drop3 max209'''.split()
def obj(f):return json.loads(Path(f).read_bytes())
def safe_numbers(o):
    if isinstance(o,dict):
        forbidden={'truth','truth_box','box','image','mask','file_id','url','xattrs','footage','token','data','weights','projected_weight'}
        assert not set(o)&forbidden
        for v in o.values():safe_numbers(v)
    elif isinstance(o,list):
        for v in o:safe_numbers(v)
    else:assert isinstance(o,(float,int))or o is None
def run(root,docs='README-public.md'):
    root.mkdir(exist_ok=False)
    (root/'results').mkdir()
    def put(name,s):
        blocked=['/'+k+'/'for k in ('workspace','home','tmp')]+['lib'+'file_','data'+':image','x-amz-'+'signature=','file_'+'00000000']
        assert all(x not in s for x in blocked),name
        (root/name).write_bytes(s.encode())
    def emit(name,d):
        s=json.dumps(d,ensure_ascii=False,separators=(',',':'),allow_nan=False)
        put(name,s+'\n')
    for k in PY:
        name=k+'.py';s=Path(name).read_text()
        ast.parse(s)
        put(name,s)
    for k in ('.gitignore','requirements.txt'):put(k,Path(k).read_text())
    put('README.md',Path(docs).read_text())
    for k in ('checkpoint','comparison','provenance'):emit(k+'.json',obj(k+'.json'))
    for k in PRED+(['metal_transfer10']if Path('metal_transfer10.json').exists()else []):
        d=obj(k+'.json')
        assert len(d)==(209 if k=='max209'else 226)
        arr={key:{'pred':r['pred']}for key,r in d.items()}
        for key,row in arr.items():
            assert all(x.isdigit()for x in key.split('_'))
            for c,v,b in row['pred']:assert len(b)==4
        safe_numbers(arr);emit('results/'+k+'.json',arr)
    d=obj('paired_scores.json')
    safe_numbers(d);emit('results/paired_scores.json',d)
    desc={}
    with open('comparison_scores.csv')as f:
        for r in csv.DictReader(f):
            tag=r.pop('name');group=r.pop('group')
            desc.setdefault(tag,{})[group]={k:int(v)for k,v in r.items()}
    safe_numbers(desc);emit('results/overview.json',desc)
    a=obj('trace514.json');b=obj('ten_trace.json')
    summary=dict(total=b['total'],weight={k:v for k,v in a['weight'].items()if k!='weights'},
                 recovered_peak_count_by_condition={k:sum(q['stats'][k]['peak']for q in {r['pair_sha256']:r for r in a['rows']}.values())for k in a['rows'][0]['stats']})
    if Path('ten_audit.json').exists():
        log=obj('ten_audit.json')
        summary['ten_diagnostic']=[dict(peak=q['peak'],retained_on_cut=q['retained_on_cut'],
         voters=[dict(sid=z['sid'],margin=z['m'],channel514=z['channel514'],terms=[dict(layer=t['layer'],margin=t['margin'],is_mlp=t['part']=='mlp')for t in z['terms']])for z in q['voters']])for q in log['extra']]
    safe_numbers(summary);emit('results/diagnostics.json',summary)
    files=sorted(q for q in root.rglob('*')if q.is_file())
    put('PUBLIC.sha256',''.join(hashlib.sha256(q.read_bytes()).hexdigest()+'  '+q.relative_to(root).as_posix()+'\n' for q in files))
    print('public files',len(files)+1,'code',len(PY),'bytes',sum(q.stat().st_size for q in files))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2]if len(sys.argv)>2 else 'README-public.md')
