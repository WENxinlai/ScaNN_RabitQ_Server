import unittest
import numpy as np
import torch
from decoupled_feasibility import select, group_quantize, local_scan, merge, rerank, payload_storage

class DecoupledTests(unittest.TestCase):
    def test_ties_padding(self):
        s,i=select(torch.tensor([[2.,2.,1.]]),torch.tensor([[7,3,1]]),5)
        self.assertEqual(i.tolist(),[[3,7,1,-1,-1]])
        self.assertTrue(torch.isneginf(s[0,3:]).all())
    def test_quant_scalar(self):
        torch.manual_seed(2);x=torch.randn(3,39);x[0]=0
        decoded,code,scale=group_quantize(x)
        ref=np.zeros((3,64),np.float16)
        for row in range(3):
            for j in range(2):
                v=np.pad(x[row].numpy(),(0,25))[32*j:32*(j+1)]
                s=np.float16(np.max(np.abs(v))/7)
                c=np.clip(np.rint(v/(float(s) if s else 1)),-7,7).astype(np.int8)
                ref[row,32*j:32*(j+1)]=(c.astype(np.float32)*float(s)).astype(np.float16)
                np.testing.assert_array_equal(c,code[row,j].numpy())
        np.testing.assert_array_equal(decoded.numpy(),ref[:,:39])
        self.assertEqual(payload_storage(1,200,64)['payload_bytes'],128+5*18)
    def test_local_truncation_is_lossy(self):
        s=np.array([[[10.,9.,8.,7.],[6.,5.,4.,3.]]],np.float32)
        ids=np.arange(8,dtype=np.int32).reshape(1,2,4)
        np.testing.assert_array_equal(merge(s,ids,2,4,4,'cpu'),[[0,1,2,3]])
        np.testing.assert_array_equal(merge(s,ids,2,2,4,'cpu'),[[0,1,4,5]])
    def test_end_to_end_scalar(self):
        torch.manual_seed(100)
        x=torch.randn(67,40);q=torch.randn(7,40);labels=np.arange(67)%4
        c=torch.randn(4,40);p=torch.linalg.qr(torch.randn(40,40)).Q
        cl=np.array([[0,1,2],[1,2,3],[0,2,3],[0,1,3],[2,1,0],[3,2,1],[1,0,3]])
        ranks=np.full((4,7),64,np.int16)
        for i in range(7):ranks[cl[i],i]=np.arange(3)
        order=np.argsort(labels,kind='stable');offset=np.r_[0,np.bincount(labels).cumsum()]
        for residual in [False,True]:
            rot=(x-c[labels] if residual else x)@p;qr=(q@p).half();cs=q@c.T if residual else None
            h=rot.half();h[:,16:]=group_quantize(rot[:,16:])[0]
            ls,li=local_scan(rot[:,:16].half(),qr[:,:16],order,offset,ranks,12,cs)
            for lk in [12,4,8]:
                ids=merge(ls,li,3,lk,12,'cpu');actual=rerank(ids,qr,h,torch.tensor(labels),cs)
                for qi in range(7):
                    kept=[]
                    for cid in cl[qi]:
                        candidates=np.flatnonzero(labels==cid)
                        scores=qr[qi,:16].float().numpy()@rot[candidates,:16].half().float().numpy().T
                        if residual:scores=scores+float(cs[qi,cid])
                        z=np.lexsort((candidates,-scores))[:lk];kept.extend(zip(scores[z],candidates[z]))
                    chosen=sorted(kept,key=lambda z:(-z[0],z[1]))[:12]
                    np.testing.assert_array_equal(ids[qi],[v[1] for v in chosen])
                    full=[]
                    for _,idx in chosen:
                        s=float(np.dot(qr[qi].float().numpy(),h[idx].float().numpy()))
                        if residual:s+=float(cs[qi,labels[idx]])
                        full.append((s,idx))
                    np.testing.assert_array_equal(actual[qi],[v[1] for v in sorted(full,key=lambda z:(-z[0],z[1]))[:10]])

if __name__=='__main__':unittest.main()
