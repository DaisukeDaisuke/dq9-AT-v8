"""Input equivalence across the two pinned Transformers versions: private per-field SHA list, public counts only."""
import os,json,hashlib,argparse
from pathlib import Path
def run(side):
    from PIL import Image
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
    from match4 import read,cv,torch,plan
    import transformers
    torch.set_num_threads(1)
    meta=Path('metadata') if side=='4' else Path(os.environ.get('Q38STORE','fp8'))
    expected='5.27.1' if side=='4' else '5.8.0'
    assert transformers.__version__==expected
    proc=Qwen2VLImageProcessorPil.from_pretrained(str(meta),local_files_only=True)
    data={}
    for folder,names in [('refs',list(read('ref.json'))),('frames',plan())]:
        for key in names:
            im=cv.imread(folder+'/'+key+'.png')
            rgb=Image.fromarray(im[:,:,::-1]).resize((512,384),Image.Resampling.BICUBIC)
            inputs=proc(images=[rgb],return_tensors='pt')
            pix=inputs.pixel_values
            assert list(pix.shape)==[768,1536] and inputs.image_grid_thw.tolist()==[[1,24,32]]
            data[folder+'/'+key]=hashlib.sha256(pix.numpy().tobytes()).hexdigest()
    Path('private_preproc'+side+'.json').write_text(json.dumps(data))
    print(side,len(data))
def compare():
    old,new=[json.loads(Path('private_preproc'+side+'.json').read_bytes())for side in ('38','4')]
    assert len(old)==417 and set(old)==set(new)
    stats={folder:dict(all=sum(k.startswith(folder+'/')for k in old),
            different=sum(old[k]!=new[k]for k in old if k.startswith(folder+'/')))for folder in ('refs','frames')}
    Path('pixel_check.json').write_text(json.dumps(stats))
    print(stats)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('side',choices=['38','4','check'])
    s=p.parse_args().side
    if s=='check':compare()
    else:run(s)
