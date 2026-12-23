from .cuda import *
from baseline.stpq.p6_3a_precision.quant import choose,pack,unpack
from baseline.stpq.p6_build_profile.data import Context
def main(ds):
    locked()
    n=16385
    # Repeated rows, quantization boundaries, zero, tails and one empty cluster.
    a=torch.tensor([[0.],[.5],[.1],[.5]],device='cuda')
    t=Context(a,torch.zeros((4,1),device='cuda'),torch.tensor([0,2,0,2],device='cuda'))
    assert t.mapping.tolist()==[1,2,3] and t.order.tolist()==[1,0,2] and t.offsets.tolist()==[0,1,1,3,3]
    flag=torch.zeros(1,device='cuda',dtype=torch.int32)
    trials=[]
    for d,b in sorted({(w,b) for dims in DIMS.values() for w,b in zip(dims,[16,8,4])}|{(32,4)}):
        res=resource(d,b,1)
        if b==16:
            trials.append(dict(width=d,bits=b,warps=1,**res))
            continue
        x=torch.randn((n,d),device='cuda')
        x[0]=0;x[1]=.125;x[2]=x[1];x[3,0]=1e8;x[4]=torch.arange(d,device='cuda')%8-4
        x[5]=torch.nextafter(x[4],torch.zeros_like(x[4]))
        x[6]=1e-18
        x[7]=.2;x[7,0]=2
        scale=torch.empty(n,device='cuda');code=torch.empty((n,d*b//8),device='cuda',dtype=torch.uint8)
        win=torch.empty(n,device='cuda',dtype=torch.uint8)
        for pol,key in ([(0,'M1'),(1,'G41')] if b==8 else [(0,'CF'),(1,'G41'),(2,'R3set'),(3,'R2.6')]):
            u,s,j,*_=choose(x,b,key,1)
            ref=pack(u,b)
            for w in ([1,2] if d>=320 else [1]):
                def call():run(x,b,code,scale,flag,policy=pol,win=win,w=w)
                call()
                assert torch.equal(unpack(code,b,d),unpack(pack(unpack(code,b,d),b),b,d))
                diffs=[int((a!=v).sum()) for a,v in [(win,j),(code,ref),(scale,s)]]
                if w==1:orig=[v.clone() for v in [win,code,scale]]
                same=all(torch.equal(a,v) for a,v in zip(orig,[win,code,scale]))
                measures=[]
                if pol==0:
                    for it in range(6):
                        st=torch.cuda.Event(enable_timing=True);en=torch.cuda.Event(enable_timing=True)
                        st.record()
                        for _ in range(10):call()
                        en.record();en.synchronize()
                        if it:measures.append(st.elapsed_time(en)/10)
                ex=torch.where((win!=j)|(code!=ref).any(1)|(scale!=s))[0]
                first=int(ex[0]) if len(ex) else None
                row=dict(width=d,bits=b,key=key,warps=w,diffs=diffs,same_single=same,ms=measures,first=first,zero=int(win[0]),lo=int(win.min()),hi=int(win.max()),**resource(d,b,w))
                if first is not None:row.update(example=[int(win[first]),int(j[first]),float(scale[first]),float(s[first])])
                trials.append(row);print(d,b,key,w,diffs,same,first,flush=True)
    assert not flag.item()
    dump(OUT/'PILOT.json',trials)
if __name__=='__main__':execute('pilot',main)
