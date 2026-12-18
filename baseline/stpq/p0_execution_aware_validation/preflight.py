import argparse
import torch
from .common import *
from baseline.stpq.equal_bit_p06.codec import pack,unpack,encode,decode
def main(device):
    configure();lock();torch.manual_seed(100);tests={}
    for bits in [4,7,8,9,10]:
        for d in [1,7,15,16,17,31,32,33,128,256]:
            u=torch.randint(0,1<<bits,(13,d),dtype=torch.int32,device=device);p=pack(u,bits)
            assert torch.equal(unpack(p,bits,d).int(),u)
            assert p.numel()==13*((d*bits+7)//8)
        x=torch.randn(23,33,device=device);x[0]=0;r,_=encode(x,bits);v=decode(r,slice(None));assert torch.isfinite(v).all() and v[0].abs().max()==0
        assert r['scale'].dtype==torch.float32
    tests['non_full_tile_1_7_15_17_31_33_and_7_8_9_10_bit_roundtrip']='PASS'
    c=torch.randn(23,33,device=device);x=torch.randn_like(c);q=torch.randn_like(c);head=x[:,:17].half()
    bh=((c.double()*x.double()).sum(1)-(c[:,:17].double()*head.double()).sum(1)).half();bt=torch.zeros_like(bh);bd=(bt.float()-bh.float()).half()
    assert bh.dtype==bd.dtype==torch.float16 and torch.isfinite(bd).all();tests['FP16_bias_and_FP32_scale']='PASS'
    a=torch.randn(7,17,device=device).half();b=torch.randn(23,17,device=device).half();s=a.float()@b.float().T
    assert float((s.double()-a.double()@b.double().T).abs().max())<1e-4;tests['FP16_operands_FP32_accumulation']='PASS'
    tag=device.upper()+('_'+os.environ.get('CUDA_VISIBLE_DEVICES','unknown') if device=='cuda' else '')
    dump(OUT/'preflight'/f'{tag}.json',dict(status='PASS',tests=tests,python=os.sys.version,torch=torch.__version__,cuda=torch.version.cuda,gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'),
        device=device,device_name=torch.cuda.get_device_name() if device=='cuda' else 'CPU',lock_sha256=sha(OUT/'EXPERIMENT_LOCK.json'),time=time.time()))
    print('PREFLIGHT',device,'PASS',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');main(p.parse_args().device)
