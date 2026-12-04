import unittest
import numpy as np
import torch
from decoupled_v2 import quantize,covariance,storage
from decoupled_feasibility import group_quantize,local_scan,merge,rerank

class V2Tests(unittest.TestCase):
    def test_quantization_scalar_and_v1(self):
        for d in (1,31,32,39,64,200):
            torch.manual_seed(100);x=torch.randn(13,d);x[0]=0
            for a,b in zip(quantize(x,4),group_quantize(x)):self.assertTrue(torch.equal(a,b))
            for bits in (4,8):
                out,code,scale=quantize(x,bits);lim=2**(bits-1)-1
                self.assertTrue(torch.isfinite(out).all());self.assertLessEqual(int(code.abs().max()),lim)
                for i in range(len(x)):
                    for g in range((d+31)//32):
                        z=x[i,g*32:(g+1)*32].numpy();s=np.float16(abs(z).max()/lim)
                        ref=(np.clip(np.rint(z/(float(s) if s else 1)),-lim,lim)*float(s)).astype('float16')
                        np.testing.assert_array_equal(out[i,g*32:(g+1)*32].numpy(),ref)
    def test_covariance_and_storage(self):
        torch.manual_seed(101);x=torch.randn(41,7)
        np.testing.assert_allclose(covariance(x).numpy(),np.cov(x.numpy(),rowvar=False,bias=True),rtol=1e-10,atol=1e-10)
        self.assertGreater(storage(1,200,64,8,2000)['index_bytes'],storage(1,200,64,4,2000)['index_bytes'])
        p=torch.linalg.eigh(covariance(x))[1]
        torch.testing.assert_close(p.T@p,torch.eye(7,dtype=torch.float64))
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_gpu_cpu_shortlist_and_group8_rerank(self):
        torch.manual_seed(9);x=torch.randn(71,39);q=torch.randn(5,39);lab=np.arange(71)%3
        ranks=np.full((3,5),3,np.int16);ranks[:]=np.arange(3)[:,None];ranks[2,-1]=3 # sentinel for an unselected cluster
        order=np.argsort(lab,kind='stable');offset=np.r_[0,np.bincount(lab).cumsum()]
        decoded=quantize(x[:,16:],8)[0];rep=x.half();rep[:,16:]=decoded
        outputs=[]
        for dev in ['cpu','cuda']:
            s,i=local_scan(x[:,:16].half().to(dev),q[:,:16].half().to(dev),order,offset,ranks,20)
            ids=merge(s,i,3,20,20,dev)
            outputs.append((ids,rerank(ids,q.half().to(dev),rep.to(dev))))
        for a,b in zip(*outputs):np.testing.assert_array_equal(a,b)

if __name__=='__main__':unittest.main()
