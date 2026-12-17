"""Compare the live one-pass optional 10+20 control against separately re-read fields.
Model inference uses current and past BGR images only; no truth records are imported."""
from support4 import *
def norm(p):return [(c,b)for c,s,b in p]
def run():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path)
    a=p.parse_args()
    detector=Supported((10,20),True,cache=a.cache,expected=Path('fingerprint20.json'))
    raw=read('q4_fields.json');after=read('q4_support.json')
    keys=['4697_4910_1165','4697_4910_111','7121_7419_125','7121_7419_2693']
    out={}
    for key in keys:
        now=cv.imread('frames/'+key+'.png');old=cv.imread('history/'+key+'_-30.png')
        result=detector.run(now,old)
        for j in (10,20):
            for k in ('raw','icon','confirmed'):
                require(norm(result[j][k])==norm(raw[key][str(j)][k]),'baseline drift')
        require(norm(result[20]['supported'])==norm(after[key]['pred']),'support mismatch')
        require(result[20]['supporting_cells']==after[key]['supporting_cells'],'cell count mismatch')
        out[key]=result[20]['supporting_cells']
        print(key,out[key])
    Path('q4_live_check.json').write_text(json.dumps(out))
if __name__=='__main__':run()
