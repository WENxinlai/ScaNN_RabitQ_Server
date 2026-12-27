"""Separate base-only shadow. No changes to decisions or to frozen selector code."""
from .engine import *
from baseline.stpq.p7_6_budget.selector import Request
from baseline.stpq.p7_auto_split import model
from baseline.stpq.p7_6_budget.development import limits

class Independent(Request):
    def init(self):
        c=self.c
        t=sync_time()
        self.ids=c.mapping[np.random.default_rng(100).choice(len(c.mapping),512,replace=False)[128:256]]
        self.q=c.x[self.ids]
        assert not torch.isin(self.ids,a.old.samples(c,128,100)).any()
        vals,gt=model.dense(c,self.q,self.ids)
        self.gt=gt[:,:10]
        self.gaps=(vals[:,9]-vals[:,10]).cpu().tolist()
        self.times={'exact_with_sampling':sync_time()-t,'ids':selector.digest(self.ids)}

def inspect(d):
    cfg,hw=prepare(d);i=cfg['input']
    x,_=base(d,i,False)
    lo,hi=limits(i)
    audit={}
    if d=='LAION_S102':
        old=previous.lock75(d+'/BUILD_3')
        orig=next(r for r in old['paths'] if r['way']=='auto')
        src=previous.CACHE/d/'state_3.npz';assert sha(src)==orig['state_hash']
        with np.load(src) as z:
            c=a.init(a.Context(x,a.gpu(z['centers']),a.gpu(z['labels']).long(),a.gpu(z['p'])),i)
            c.ev=z['ev']
        sel=selector.select(c,hw,cfg['fold'],lo,hi,2,True)
        audit['historical']=dict(reproduced=sel['decision']==orig['selection']['decision'],decision=sel['decision'],
            trace=sel['tiers'],ids=sel['times']['ids'],gt=sel['times']['gt'],state=sha(src))
        del c,sel
    for j in range(1,6):
        r=next(r for r in locked(d+f'/BUILD_{j}')['rows'] if r['path']=='F')
        if not r['shadow']:continue
        src=CACHE/d/r['state'];assert sha(src)==r['state_hash']
        with np.load(src) as z:
            c=a.init(a.Context(x,a.gpu(z['centers']),a.gpu(z['labels']).long(),a.gpu(z['p'])),i)
            c.ev=z['ev']
        start=sync_time();extra=Independent(c,hw,cfg['fold'],2,False)
        first=extra.tier(lo);second=extra.tier(hi) if not first['decision']['s'] else None
        audit.update(trial=j,validation_s=sync_time()-start,first=first,second=second,ids=extra.times['ids'])
        # The incremental work of a forced expansion is only a diagnostic.
        req=Request(c,hw,cfg['fold'],2,False)
        ref=req.tier(lo);assert list(ref['decision']['s'])==r['s']
        audit['forced_second']=req.tier(hi)
        break
    seal(d+'/SHADOW',audit)

if __name__=='__main__':inspect(sys.argv[1])
