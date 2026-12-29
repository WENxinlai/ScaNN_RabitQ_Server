"""Base-only evidence. Controls use the same residuals and compare common IDs."""
from .reuse import *
def compare(x,y):
    def dif(a,b):
        return int((a.contiguous().view(torch.uint8).reshape(a.numel(),-1)!=b.contiguous().view(torch.uint8).reshape(a.numel(),-1)).any(1).sum())
    return dict(elements=x.numel(),fp32=dif(x,y),fp16=dif(x.half(),y.half()),linf=float((x-y).abs().max()))

def controls(c,s):
    h=s[0]
    p=c.p[:,:h]
    q=a.old.samples(c,128,100)
    cl=(2*(c.x[q]@c.c.T)-c.c.square().sum(1)).topk(256,1).indices
    active=torch.zeros(len(c.c),device='cuda',dtype=torch.bool);active[cl.flatten()]=True
    pos=torch.where(active[c.labels[c.originals]])[0]
    ids=c.originals[pos]
    z=c.x[ids[:32768]]-c.c[c.labels[ids[:32768]]]
    many=sorted({h,64,96,128,160,192,224,256}&set(x[0] for x in smq.legal(c.d)))
    rows=[]
    def one(test,x,y,**kw):
        rows.append(dict(test=test,**kw,**compare(x,y)))
    for width in many:
        col=c.p[:,:width];raw=z@col
        one('contiguous',raw,z@col.contiguous(),h=width)
        one('row_batch',raw,torch.cat([chunk@col for chunk in z.split(16384)]),h=width)
        one('permutation',raw,(z.flip(0)@col).flip(0),h=width)
        one('max_width',raw,(z@c.p[:,:max(many)])[:,:width],h=width)
        one('column_blocks',raw,torch.cat([z@u for u in col.split(32,dim=1)],1),h=width)
    # Actual two orders, including tails. Isolate changes on common IDs.
    def mat(order,col,chunk):
        x=torch.empty(len(order),col.shape[1],device='cuda')
        for j in range(0,len(order),chunk):
            ind=order[j:j+chunk]
            x[j:j+len(ind)]=(c.x[ind]-c.c[c.labels[ind]])@col
        return x
    _,cols=context(c,s)
    x=mat(c.mapping,cols[0],16384)
    hd=x[c.inverse[ids]]
    del x
    for label,col,chunk in [('order_and_subset',cols[0],16384),('row_batch_and_order',cols[0],32768),
                             ('order_batch_stride',p,32768),('direct_calibration',c.p[:,:max(s[0],ref_width(c))],32768)]:
        y=mat(ids,col,chunk)[:,:h]
        counts=[compare(xx,yy) for xx,yy in zip(hd.split(8192),y.split(8192))]
        rows.append(dict(test=label,h=h,**{k:sum(x[k] for x in counts) for k in ('fp32','fp16','elements')},
                         linf=max(x['linf'] for x in counts),full_tiles_half=sum(x['fp16'] for x in counts[:-4])))
        del y
    return dict(rows=rows,strided=list(p.stride()),cloned=list(cols[0].stride()),covered=len(ids))
def ref_width(c):
    return c.probe_width
