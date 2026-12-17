#!/usr/bin/env python3
"""Private DQ9 video probe using native NVIDIA TensorRT for RTX (not TensorRT).
Only official 1214 vision through block 15; no weights/engine/media distributed.
Token-to-class matching is the previous image atlas, on CPU in this probe.
"""
import argparse,hashlib,importlib,importlib.util,json,os,shutil,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import cv2 as cv
import torch
from ds_vision import Native,module,read,sha,KNOWN,check
from infer_1214 import Atlas,imread,dump
from fetch_1214_vision import REV

DEPTH=15
MODE='official'
IN_SHAPE=(1530,3,14,14)
OUT_SHAPE=(34,45,1024)

def sidecar(f):
    f=Path(f);return f.with_name(f.name+'.json')

def fingerprint(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as a:
        for b in iter(lambda:a.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def import_rtx():
    name='tensorrt_rtx' if importlib.util.find_spec('tensorrt_rtx') is not None else 'tensorrt_rtx_bindings'
    return importlib.import_module(name)  # both are NVIDIA TensorRT for RTX

def require_rtx():
    try:trt=import_rtx()
    except (ImportError,OSError) as e:raise SystemExit(f'TensorRT for RTX Python is unavailable: {e}')
    return trt

def env_probe():
    try:
        trt=import_rtx()
        ver=trt.__version__;err=None
    except (ImportError,OSError)as e:ver=None;err=str(e)
    return dict(cuda_torch=torch.version.cuda,cuda_available=bool(torch.cuda.is_available()),
                cuda_devices=torch.cuda.device_count(),rtx_version=ver,rtx_import_error=err,
                nvidia_smi=bool(shutil.which('nvidia-smi')),
                nvidia_device_nodes=sorted(x.name for x in Path('/dev').glob('nvidia*')) if os.name=='posix' else None)

def require_cuda():
    if not torch.cuda.is_available():
        raise SystemExit('RTX inference not run: no CUDA device available to this Python; '+json.dumps(env_probe()))
    return require_rtx()

class Prefix(torch.nn.Module):
    def __init__(self,native):
        super().__init__()
        self.nn=native.nn
        g=native.geoms[MODE]
        c,s=native.V.get_vision_cos_sin(g.rows,g.cols,self.nn.rope_dim,self.nn.rope_theta)
        self.register_buffer('c',c);self.register_buffer('s',s)
    def forward(self,patches):
        x=self.nn.patch_embed(patches)
        for b in self.nn.blocks:x=b(x,self.c,self.s)
        return x.reshape(OUT_SHAPE).float()

@torch.no_grad()
def onnx_export(a):
    import onnx
    prec={'fp32':torch.float32,'fp16':torch.float16}[a.precision]
    native=Native(a.weights,a.official,DEPTH,prec)
    p=Prefix(native).eval()
    weight_digest=native.digest()
    if a.verify_frame:
        im=imread(a.verify_frame)
        x,g=native.prep(im,MODE,verify=True)
        assert tuple(x.shape)==IN_SHAPE
        q=native.run(im,MODE,[DEPTH])[DEPTH]
        assert torch.isfinite(q).all() and torch.equal(p(x),q)
    data=torch.zeros(IN_SHAPE,dtype=prec)    # synthetic graph input only
    check(not a.onnx.exists(),'refusing to overwrite an existing ONNX')
    a.onnx.parent.mkdir(exist_ok=True,parents=True,mode=0o700)
    torch.onnx.export(p,(data,),str(a.onnx),input_names=['patches'],
        output_names=['features'],dynamo=False,export_params=True,opset_version=17)
    onnx.checker.check_model(str(a.onnx))
    del data,p
    assert native.digest()==weight_digest
    dump(sidecar(a.onnx),dict(layers=DEPTH,precision=a.precision,official_revision=REV,
        source_checkpoint_sha256=native.fp,prefix_params_sha256=weight_digest,native_geometry=native.geoms[MODE].info(),
        input_shape=list(IN_SHAPE),output_shape=list(OUT_SHAPE),onnx_sha256=fingerprint(a.onnx),
        pytorch_prefix_check_on_frame=bool(a.verify_frame),onnx_graph_checker=True))
    print('ONNX',a.onnx.stat().st_size,flush=True)

def engine_build(a):
    trt=require_cuda()if a.current_gpu else require_rtx()
    logger=trt.Logger(trt.Logger.WARNING)
    b=trt.Builder(logger);check(b is not None,'create TensorRT for RTX builder')
    net=b.create_network(0)
    parser=trt.OnnxParser(net,logger)
    src=read(sidecar(a.onnx))
    check(src['layers']==DEPTH and src['official_revision']==REV and src['onnx_sha256']==fingerprint(a.onnx),
          'ONNX provenance mismatch')
    if not parser.parse_from_file(str(a.onnx.resolve())):
        raise RuntimeError('TensorRT for RTX ONNX parser: '+'; '.join(str(parser.get_error(i))for i in range(parser.num_errors)))
    c=b.create_builder_config()
    c.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,a.workspace_mib<<20)
    if a.current_gpu:
        c.set_compute_capability([trt.ComputeCapability.CURRENT])
    check(not a.engine.exists(),'refusing to overwrite existing engine')
    obj=b.build_serialized_network(net,c)
    check(obj is not None,'TensorRT for RTX builder returned no engine')
    a.engine.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    with a.engine.open('xb')as f:f.write(obj)
    dump(sidecar(a.engine),dict(layers=DEPTH,official_revision=REV,input_shape=list(IN_SHAPE),
        output_shape=list(OUT_SHAPE),engine_fp=fingerprint(a.engine),onnx=src,rtx_version=trt.__version__,
        build_target='current_gpu' if a.current_gpu else 'CPU-only AOT/default target',
        workspace_mib=a.workspace_mib))
    print('ENGINE',a.engine.stat().st_size,flush=True)

class Preprocess:
    # Delegate the actual pixel treatment to the same verified CPU preprocessor
    # as the scoring run; no original model is instantiated for RTX inference.
    prep=Native.prep
    def __init__(self,source,dtype):
        self.P=module(source,'inference/image_processor.py')
        f=source/'config.json'
        check(sha(f.read_bytes())==KNOWN['config.json'],'wrong official model config')
        c=read(f)['vision_config']
        self.args=SimpleNamespace(vision_patch_size=c['patch_size'],vision_downsample_ratio=c['downsample_ratio'],
            vision_max_n_token=c['max_image_tokens'],vision_min_pixels=c['min_pixels'],vision_max_wh_ratio=c['max_wh_ratio'])
        self.dtype=dtype

class RTXVisual:
    def __init__(self,engine,official,device):
        trt=require_cuda()
        torch.cuda.set_device(device)
        self.device=device
        self.logger=trt.Logger(trt.Logger.WARNING)
        src=read(sidecar(engine))
        self.fp=fingerprint(engine)
        check(src['engine_fp']==self.fp and src['layers']==DEPTH and src['official_revision']==REV,'engine signature mismatch')
        self.runtime=trt.Runtime(self.logger)
        self.plan=self.runtime.deserialize_cuda_engine(engine.read_bytes())
        check(self.plan is not None,'cannot deserialize RTX engine for this GPU / runtime')
        shapes={x:tuple(self.plan.get_tensor_shape(x))for x in ('patches','features')}
        check(shapes==dict(patches=IN_SHAPE,features=OUT_SHAPE),'unexpected engine signatures')
        expect={'FLOAT':torch.float32,'HALF':torch.float16,'BF16':torch.bfloat16}
        dt=lambda name:expect[self.plan.get_tensor_dtype(name).name]
        self.dtype=dt('patches')
        self.context=self.plan.create_execution_context()
        check(self.context is not None,'RTX context setup')
        self.stream=torch.cuda.Stream(device=device)
        self.output=torch.empty(OUT_SHAPE,dtype=dt('features'),device=device)
        self.pack=Preprocess(official,self.dtype)
        _,g=self.pack.prep(np.zeros((192,256,3),np.uint8),MODE,verify=True)
        self.geoms={MODE:g}
        self.last_gpu_ms=None
    @torch.inference_mode()
    def run(self,im,mode,points):
        check(mode==MODE and list(points)==[DEPTH],'this RTX graph runs only official layer 15')
        x,g=self.pack.prep(im,MODE)
        check(self.geoms[MODE]==g,'unexpected input image grid')
        a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.stream):
            y=x.contiguous().to(self.device)
            check(self.context.set_tensor_address('patches',y.data_ptr()),'patch pointer')
            check(self.context.set_tensor_address('features',self.output.data_ptr()),'feature pointer')
            a.record(self.stream)
            check(self.context.execute_async_v3(self.stream.cuda_stream),'TensorRT for RTX enqueue failed')
            b.record(self.stream)
        self.stream.synchronize();self.last_gpu_ms=float(a.elapsed_time(b))
        return {DEPTH:self.output.float().cpu()}

def dq9_ticks(path,ticks):
    """Fixed parser for the project's recorded layout only, not the model."""
    v=cv.VideoCapture(str(path))
    check(v.isOpened(),'recording unavailable')
    try:
        for tick in ticks:
            check(v.set(cv.CAP_PROP_POS_MSEC,max(0,tick-6)*1000/15),'failed PTS seek')
            while v.grab():
                t=v.get(cv.CAP_PROP_POS_MSEC)/1000
                if t+0.00075<tick/15:continue
                check(abs(t-tick/15)<.00075,'unexpected source tick')
                ok,im=v.retrieve()
                check(ok and im.shape==(1080,1920,3),'not the tested DQ9 capture layout')
                yield tick,cv.resize(im[:720],(512,192),interpolation=cv.INTER_AREA)[:,256:].copy()
                break
            else:raise EOFError(tick)
    finally:v.release()

def infer(a):
    require_cuda()  # explicitly stop rather than silently use any CPU model
    dev=torch.device(a.cuda)
    check(dev.type=='cuda','request an RTX CUDA device')
    net=RTXVisual(a.engine,a.official,dev)
    gallery=Atlas(a.refs,net,MODE,[DEPTH],True,a.cache)
    check(a.ticks and len(set(a.ticks))==len(a.ticks) and all(x>=0 for x in a.ticks),'invalid tick list')
    ret=[];it=iter(dq9_ticks(a.mkv,a.ticks))
    for i in range(len(a.ticks)):
        start=time.perf_counter();t,im=next(it);middle=time.perf_counter()
        y=net.run(im,MODE,[DEPTH])[DEPTH];end=time.perf_counter()
        if i==0:check(torch.isfinite(y).all().item(),'non-finite RTX activation')
        results=gallery.decode(DEPTH,y)
        ret.append(dict(tick=t,pts_s=t/15,single=results['raw'],with_icon=results['icon'],
            first_query=not i,decode_ms=1000*(middle-start),backbone_cuda_ms=net.last_gpu_ms,
            preprocess_upload_run_download_ms=1000*(end-middle),
            cpu_gallery_ms=1000*(time.perf_counter()-end),total_ms=1000*(time.perf_counter()-start)))
    timed=ret[1:]
    dump(a.out,dict(device=torch.cuda.get_device_name(dev),layers=DEPTH,geometry=net.geoms[MODE].info(),
        vision_backend='NVIDIA TensorRT for RTX',gallery_backend='PyTorch CPU',engine_fp=net.fp,
        excluding_first_query={'samples':len(timed),
            'median_total_ms':float(np.median([r['total_ms']for r in timed]))if timed else None,
            'median_backbone_cuda_ms':float(np.median([r['backbone_cuda_ms']for r in timed]))if timed else None},
        note='Reference atlas construction can warm the engine before the first query; times are different scopes.',
        frames=ret))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    q=p.add_subparsers(dest='cmd',required=True)
    q.add_parser('probe')
    e=q.add_parser('export');e.add_argument('--weights',type=Path,required=True)
    e.add_argument('--onnx',type=Path,required=True);e.add_argument('--official',type=Path,default=Path('official'))
    e.add_argument('--precision',choices=('fp32','fp16'),default='fp32')
    e.add_argument('--verify-frame',type=Path)
    b=q.add_parser('build');b.add_argument('--onnx',type=Path,required=True);b.add_argument('--engine',type=Path,required=True)
    b.add_argument('--workspace-mib',type=int,default=1024);b.add_argument('--current-gpu',action='store_true')
    i=q.add_parser('infer');i.add_argument('--engine',type=Path,required=True);i.add_argument('--refs',type=Path,required=True)
    i.add_argument('--mkv',type=Path,required=True);i.add_argument('--ticks',type=int,nargs='+',required=True)
    i.add_argument('--out',type=Path,required=True);i.add_argument('--official',type=Path,default=Path('official'))
    i.add_argument('--cache',type=Path,required=True);i.add_argument('--cuda',default='cuda:0')
    a=p.parse_args()
    if a.cmd=='probe':print(json.dumps(env_probe(),indent=1));return
    {'export':onnx_export,'build':engine_build,'infer':infer}[a.cmd](a)
if __name__=='__main__':main()

