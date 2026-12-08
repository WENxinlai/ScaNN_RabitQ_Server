"""Fresh standard residual PQ and read-only full-precision RaBitQ estimator."""
import time
import ctypes as ct
from .common import FIXED_CACHE
import numpy as np
import torch
from baseline.stpq.fixed_cuvs_partition import ours
from baseline.stpq.fixed_cuvs_partition.native import Native


def sync_time():
    torch.cuda.synchronize();return time.perf_counter()


def assign(z,books):
    # (subspaces, rows, 4) x (subspaces, 256, 4), FP32; TF32 disabled.
    dist=z.square().sum(2,keepdim=True)+books.square().sum(2)[:,None,:]-2*torch.bmm(z,books.transpose(1,2))
    return dist.argmin(2)


@torch.no_grad()
def pq(x,c,labels,rounds=20,train_size=100000):
    n,d=x.shape;m=d//4;t=sync_time()
    sample=np.random.default_rng(100).choice(n,min(train_size,n),replace=False)
    z=(x[sample]-c[labels[sample]]).reshape(-1,m,4).transpose(0,1).contiguous()
    init=np.random.default_rng(100).choice(z.shape[1],256,replace=False)
    books=z[:,init].clone()
    for start in range(0,m,8):
        b=books[start:start+8];zz=z[start:start+8];s=len(b)
        for _ in range(rounds):
            sums=torch.zeros_like(b);counts=torch.zeros((s,256),device=x.device)
            for row in range(0,zz.shape[1],4096):
                zzr=zz[:,row:row+4096];ix=assign(zzr,b)
                sums.scatter_add_(1,ix[:,:,None].expand(-1,-1,4),zzr)
                counts.scatter_add_(1,ix,torch.ones_like(ix,dtype=torch.float32))
            b.copy_(torch.where(counts[:,:,None]>0,sums/counts.clamp_min(1)[:,:,None],b))
    train=sync_time()-t;del z
    t=sync_time();codes=torch.empty((n,m),device=x.device,dtype=torch.uint8)
    for row in range(0,n,4096):
        residual=(x[row:row+4096]-c[labels[row:row+4096]]).reshape(-1,m,4).transpose(0,1).contiguous()
        for start in range(0,m,8):
            codes[row:row+4096,start:start+8]=assign(residual[start:start+8],books[start:start+8]).T.to(torch.uint8)
    encode=sync_time()-t;t=sync_time()
    index=metadata(c,labels);order=index['originals'].long()
    index.update(codes=codes[order].contiguous(),books=books)
    return index,dict(train_s=train,encode_s=encode,layout_s=sync_time()-t)


def metadata(c,l):
    counts=torch.bincount(l,minlength=len(c))
    return dict(centers=c,center_norms=c.square().sum(1),originals=torch.argsort(l,stable=True).int(),
                offsets=torch.cat([torch.zeros(1,device=l.device,dtype=torch.long),counts.cumsum(0)]).int())


@torch.no_grad()
def build(x,c,l,method,dh):
    t=sync_time()
    mapping=torch.where(x.square().sum(1)>0)[0];zeros=torch.where(x.square().sum(1)==0)[0]
    xx=x if len(mapping)==len(x) else x[mapping]
    ll=l if len(mapping)==len(x) else l[mapping]
    prep=sync_time()-t
    if method.startswith('rabitq'):
        idx=Native(xx,len(c),method.endswith('fast'),c,ll.to(torch.uint32))
        times=dict(encode_s=idx.encode_seconds)
    elif method=='ours':idx,times=ours.build(xx,c,ll,dh)
    elif method=='pq':idx,times=pq(xx,c,ll)
    else:
        idx=metadata(c,ll);s=sync_time();v=xx.half();encode=sync_time()-s;s=sync_time()
        idx['vectors']=v[idx['originals'].long()].contiguous()
        times=dict(encode_s=encode,layout_s=sync_time()-s)
    times.update(total_s=sync_time()-t,zero_mapping_s=prep)
    return idx,mapping,zeros,times


def copy_pointer(row,dtype,shape):
    """Copy through existing read-only inventory; no native source/accessor edits."""
    t=torch.empty(shape,device='cuda',dtype=dtype)
    assert t.numel()*t.element_size()==row['bytes'],(row,t.shape)
    rt=ct.CDLL(str(FIXED_CACHE/'libfixed.so'))
    rt.cudaMemcpy.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_int]
    result=rt.cudaMemcpy(t.data_ptr(),row['pointer'],row['bytes'],3)
    assert result==0,result
    return t


class Estimator:
    def __init__(self,idx,mapping,zeros,c,labels,n,d,method):
        self.idx=idx;self.method=method;self.c=c;self.labels=labels;self.d=d
        self.physical=torch.full((n,),-1,device='cuda',dtype=torch.long)
        self.physical[mapping]=torch.arange(len(mapping),device='cuda')
        if isinstance(idx,Native):
            inv={r['name']:r for r in idx.inventory()};nn=len(mapping)
            def cp(k,dt,shape):return copy_pointer(inv[k],dt,shape)
            self.short=cp('short_codes',torch.int32,(nn*d//32,)).long() & 0xffffffff
            self.long=cp('long_codes',torch.uint8,(nn,d*7//8))
            self.factors=cp('extra_factors',torch.float32,(nn,2))
            ids=cp('ids',torch.int32,(nn,)).long()
            self.meta=cp('cluster_metadata',torch.int64,(len(c),4))
            self.rotation=cp('rotation',torch.float32,(d,d))
            self.rc=cp('rotated_centers',torch.float32,(len(c),d))
            a=(c@self.rotation-self.rc).abs().max().item()
            b=(c@self.rotation.T-self.rc).abs().max().item()
            if b<a:self.rotation=self.rotation.T.contiguous()
            assert min(a,b)<3e-5,(a,b)
            self.rotation_error=min(a,b)
            self.order=torch.empty(nn,device='cuda',dtype=torch.long);self.order[ids]=torch.arange(nn,device='cuda')
        else:
            self.order=torch.empty(len(mapping),device='cuda',dtype=torch.long)
            self.order[idx['originals'].long()]=torch.arange(len(mapping),device='cuda')

    def decode_native(self,row,cl):
        j=torch.arange(self.d,device='cuda');start=self.meta[cl,3];count=self.meta[cl,0]
        local=row-start
        bits=(self.short[start[:,None]*(self.d//32)+(j//32)[None]*count[:,None]+local[:,None]]>>(31-j%32)[None])&1
        byte=(j*7)//8;off=(j*7)%8
        hi=self.long[row[:,None],byte[None]].long()<<8
        lo=self.long[row[:,None],(byte+1).clamp_max(self.long.shape[1]-1)[None]].long()
        val=((hi|torch.where((off+7>8)[None],lo,0))>>(16-off-7)[None])&127
        return (val+bits*128).float()-127.5

    @torch.no_grad()
    def score(self,q,db):
        phy=self.physical[db];valid=phy>=0;row=self.order[phy.clamp_min(0)];cl=self.labels[db]
        if isinstance(self.idx,Native):
            qr=q@self.rotation;xu=self.decode_native(row,cl);f=self.factors[row]
            # Full native squared-L2 affine estimator, converted to unit-base IP.
            # qnorm cancels analytically; no true db norm or original residual used.
            out=(1-self.rc[cl].square().sum(1)+2*(qr*self.rc[cl]).sum(1)-f[:,0]-f[:,1]*(qr*xu).sum(1))/2
            coarse=None
        elif self.method=='fp16':out=(q*self.idx['vectors'][row].float()).sum(1);coarse=None
        elif self.method=='pq':
            codes=self.idx['codes'][row].long();m=codes.shape[1]
            decoded=self.idx['books'][torch.arange(m,device='cuda')[None],codes].reshape(len(q),-1)
            out=(q*(self.c[cl]+decoded)).sum(1);coarse=None
        else:
            i=self.idx;qr=q@i['p'];dh=i['dh']
            coarse=(q*self.c[cl]).sum(1)+(qr[:,:dh]*i['head'][row].float()).sum(1)
            # Actual stored 8-bit tail / FP16 scales, with production FP16 dequantization.
            tail=(i['tail'][row].float()*i['scales'][row].float().repeat_interleave(32,dim=1)).half().float()
            out=coarse+(qr[:,dh:]*tail).sum(1)
        out=torch.where(valid,out,0)
        return out,None if coarse is None else torch.where(valid,coarse,0)
