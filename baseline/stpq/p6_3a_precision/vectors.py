"""Small synthetic fixtures, independent of source vectors. Recompute on CPU."""
from .quant import *

def main():
    torch.set_num_threads(1)
    out={}
    for bits,keys in [(8,M),(4,F)]:
        x=torch.stack([torch.zeros(32),torch.ones(32)*-.0625,
                       (torch.arange(32)%7-3).float()/64,torch.arange(-16,16).float()/256])
        x[3,0]=-.75
        for fp,key in itertools.product((0,1),keys):
            u,a,j,t,c,df,mx,s=choose(x,bits,key,fp)
            packed=pack(u,bits)
            assert torch.equal(unpack(packed,bits,32),u)
            assert torch.equal(packed,u.byte() if bits==8 else (u[:,::2]+16*u[:,1::2]).byte())
            assert a[0]==0 and (u[0]==2**(bits-1)).all() and j[0]==(40 if key=='M1' else 0)
            if key=='G41' and not fp:
                orig=clip_block(x,bits)
                assert all(torch.equal(l,r) for l,r in zip((u,a,j),orig))
            if key=='CF':
                assert (c<=13).all() and (c>=11).all()
            if key in RMS:
                assert u[1,0]>0  # RMS may exceed AbsMax on constant input.
            out[f'{bits}_{key}_{fp}']=dict(input=x.tolist(),packed=packed.tolist(),scale=a.tolist(),winner=j.tolist(),evaluated=c.tolist())
    examples={}
    for fp,dt in enumerate((torch.float64,torch.float32)):
        args=[torch.tensor(v,dtype=dt) for v in ([.000047,0,.031253],[-.000012,0,.01234],[.00009,0,.000123])]
        examples[str(fp)]=dict(inputs=[x.tolist() for x in args],**{k:v.tolist() for k,v in bias(*args).items()})
    dump(OUT/'REGRESSION_VECTORS.json',dict(reference='CPU PyTorch, 32D synthetic segments, suffix 0 original / 1 FP32. Bias inputs are cr minus head, mid cross, far cross.',code=out,beta=examples))
if __name__=='__main__':main()
