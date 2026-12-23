"""Export compact synthetic test vectors from the frozen CUDA binary, no timing."""
from .backend import *

def repeat_check(x,bits,key,cp,labels,short):
    # Hold the 11 rows and centers fixed. Only change the row count seen by ATen.
    n,d=x.shape
    def compute(length):
        ids=torch.arange(length,device='cuda')%n
        u,s,w,*_=quant.choose(x[ids],bits,key,1)
        centered=u.float()-((1<<bits)-1)/2
        cross=(cp[labels[ids]]*centered).sum(1)*s
        return [quant.pack(u[:n],bits),s[:n],w[:n].byte(),cross[:n]]
    regular=compute(8192)
    changes=[]
    for count in (11,32,64,128,256,512,576,1024,4096,8192):
        ref=compute(count)
        diffs={}
        for name,t,p in zip(['packed','scale','winner','term'],ref,regular):
            if not torch.equal(t,p):
                mask=t!=p
                diffs[name]=dict(n=int(mask.sum()),max_abs=float((t.float()-p.float()).abs().max()),first=int(mask.flatten().long().argmax()))
        changes.append(dict(n=count,diffs=diffs))
    assert all(torch.equal(a,b) for a,b in zip(compute(n),short))
    print(changes,flush=True)
    dump(OUT/'ROW_COUNT_DIAGNOSTIC.json',changes)
    return regular

def main(ds):
    tuning()
    flag=torch.zeros(1,device='cuda',dtype=torch.int32)
    n=11
    order=torch.tensor([2,1,0,5,6,4,3,8,9,10,7],device='cuda')
    inv=order.argsort()
    labels=torch.tensor([0,0,0,2,2,2,2,4,4,4,4],device='cuda')
    out=dict(synthetic=True,order=order.tolist(),labels=labels.tolist(),segments=[])
    cr=torch.linspace(-.15,.15,n,device='cuda')
    out['cr']=cr.tolist()
    terms=[]
    for bits,d,policy,key in [(16,64,0,'head'),(8,32,0,'M1'),(4,32,0,'CF'),(4,768,0,'CF'),(4,32,2,'R3set'),(4,32,3,'R2.6')]:
        x=torch.randn((n,d),device='cuda')*.04
        x[0]=0
        x[1]=.125
        x[2]=x[1]
        x[3]=((torch.arange(d,device='cuda')%16)-8)/8
        x[4]=torch.nextafter(x[3],torch.zeros_like(x[3]))
        x[5]=1e-18
        x[6,0]=1e4
        cp=torch.randn(5,d,device='cuda')*.001
        if bits==16:
            code=x.half()
            scale=winner=None
            ref=(cp[labels]*code.float()).sum(1)
        else:
            u,scale,winner,*_=quant.choose(x,bits,key,1)
            code=quant.pack(u,bits)
            winner=winner.byte()
            ref=(cp[labels]*(u.float()-((1<<bits)-1)/2)).sum(1)*scale
            if d==768:
                code,scale,winner,ref=repeat_check(x,bits,key,cp,labels,[code,scale,winner,ref])
        data=dict(bits=bits,key=key,d=d,input=x.tolist(),center=cp.tolist(),expected=code.tolist(),terms=ref.tolist())
        if bits!=16:
            data.update(winner=winner.tolist(),scale=scale.tolist())
        out['segments'].append(data)
        for mode in [0,1,2]:
            ix=order if mode else torch.arange(n,device='cuda')
            values=[None if v is None else torch.empty_like(v) for v in [code,scale,winner,ref]]
            dst,s,w,t=values
            cuda.run(x,bits,dst,s,flag,cp=cp,labels=labels,order=order,inv=inv,layout=mode,policy=policy,term=t,win=w)
            for tag,got,exp in zip(['packed','scale','winner','term'],values,[code,scale,winner,ref]):
                if got is not None:
                    assert torch.equal(got.view(torch.uint8),exp[ix].view(torch.uint8)),(bits,d,key,mode,tag,got.shape, (got!=exp[ix]).sum().item())
        terms.append(t)
    bias=[torch.empty_like(cr,dtype=torch.half) for _ in range(3)]
    cuda.finish(order,cr,terms[:3],bias,flag)
    reference=quant.bias(cr[order]-terms[0],terms[1],terms[2])
    assert flag.item()==0
    for k,got in zip(('bh','bt','bd'),bias):
        assert torch.equal(got.view(torch.uint8),reference[k].view(torch.uint8))
        out[k+'_dst']=got.tolist()
    dump(OUT/'REGRESSION_VECTORS.json',out)
if __name__=='__main__':execute('fixtures',main)
