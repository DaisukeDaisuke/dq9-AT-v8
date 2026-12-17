"""Build a clean local code+numeric-results release. No network. Explicit allowlist; inspect before any external publication."""
import json,hashlib,csv,sys,ast
from pathlib import Path
PY='''audit_paths branch bundle_inputs capture causal compare compare_max detect download download_fp8 evaluate export_inputs
footprint frames10 intervene make_refs metal metal_control metal_erasure position prepare probe_fp8 reference_recipe references
release retrieval singletons smoke summarize ten ten_audit ten_trace tower trace514 transfer10 verify_prefix
context10 confirm10 test_confirm10 cross4 diagnose10 frames_context gallery10 gate10 ghost10 history icon10 rom_icon temporal10
patch_copy patch_ops patch_probe10 patch_time patch_cache9 patch_local patch_new_frames patch_neighbours patch_verify patch_review'''.split()
PRED='''prefix9 prefix9_footprint shared9 attention10 attention10_footprint prefix10 prefix10_footprint prefix12 prefix12_support
prefix12_footprint project514 edgecut12 metal_drop3 max209 patch_raw patch_icon patch_confirmed patch_confirmed_skew'''.split()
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
    put('README.md',(Path(docs) if Path(docs).is_file()else Path('README.md')).read_text())
    for k in ('checkpoint','comparison','provenance'):emit(k+'.json',obj(k+'.json'))
    for k in PRED+[v for v in ('metal_transfer10','icon_pixel','icon_vectors')if Path(v+'.json').is_file()]:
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
    causal={}
    for source in ('temporal10','cross4'):
        if not Path(source+'.json').exists():continue
        d=obj(source+'.json');assert len(d['records'])==14
        causal[source]={'records':d['records'],'metal':{k:{f:v[f]for f in ('tp','fp','fn')}for k,v in d['metal'].items()}}
        if 'kernel'in d:causal[source]['kernel']=d['kernel']
    if Path('gate10.json').exists():
        d=obj('gate10.json')
        causal['gate10']={k:dict(scores=v['scores'],predictions=v['predictions'])for k,v in d.items()}
        assert all(len(v['predictions'])==220 for v in d.values())
    for tag in ('icon_pixel','icon_vectors'):
        if Path(tag+'_stats.json').exists():
            d=obj(tag+'_stats.json')
            causal[tag]=dict(before=d['base'],after=d['alt'],changes=len(d['changes']))
    if Path('diagnose10.json').exists():
        d=obj('diagnose10.json')
        causal['postevent']={k:dict(erasure=[{f:r[f]for f in ('changed','on','off','drop','other_negative')}for r in v['erasure']],context=v['context'])for k,v in d.items()}
    if Path('ghost10.json').exists():
        d=obj('ghost10.json')
        causal['previous_only']={k:v['previous']for k,v in d.items()}
    if Path('confirmed_scores209.json').exists():causal['confirmed_scores209']=obj('confirmed_scores209.json')
    if Path('confirmed14.json').exists():causal['confirmed14']=obj('confirmed14.json')
    if causal:safe_numbers(causal);emit('results/temporal_scores.json',causal)
    if Path('patch_local_result.json').exists():
        d=obj('patch_local_result.json');n=obj('patch_neighbours.json');t=obj('patch_time.json')
        e={k:d[k]for k in ('patch','original','metrics','cell','changed','temporal')}
        e['baseline_changes']=len(d['baseline_replay_differences'])
        e['control']={k:v for k,v in d['control'].items()if k!='changed'}
        e['neighbours']={k:n[k]for k in ('controls','novel_pixels','changed','scores')}
        e['neighbours']['predictions']={k:{x:r[x]for x in ('base','copy','changed')}for k,r in n['records'].items()}
        e['time']={k:{z:v[z]for z in ('tp','fp','fn')}for k,v in t['comparison'].items()}
        e['time']['transfer']=t['transfer']
        e['time']['with_confirmation']=t['static_with_icon_and_skew_confirmation']
        e['neighbours']['review']=obj('patch_review.json')
        safe_numbers(e);emit('results/patch_scores.json',e)
    files=sorted(q for q in root.rglob('*')if q.is_file())
    put('PUBLIC.sha256',''.join(hashlib.sha256(q.read_bytes()).hexdigest()+'  '+q.relative_to(root).as_posix()+'\n' for q in files))
    print('public files',len(files)+1,'code',len(PY),'bytes',sum(q.stat().st_size for q in files))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2]if len(sys.argv)>2 else 'README-public.md')
