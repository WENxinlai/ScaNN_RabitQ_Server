"""Request-scoped caches. No process-global decision or formal-data input."""
from .gpu import *
from baseline.stpq.p7_5_auto_split import select75 as prior
from baseline.stpq.p7_5_auto_split.rules import space,pool,score,choose,estimates

def digest(x):
    return ah(x.detach().cpu().numpy())

def replay(c,q,gt,data,rows,selected,optimized,proof,cache):
    result=[];new=hits=0
    for s in selected:
        choices=[x for x in rows if x['s']==s]
        cs=sorted({x['C'] for x in choices})
        # Identity comparison is safe here because tensor objects are retained.
        key=(s,tuple(data[s[0],tc] for tc in cs))
        if key in cache:
            saved=cache[key];hits+=1
            result.extend(saved);continue
        flat=[data[s[0],tc][0] for tc in cs]
        union=torch.cat(flat,1).flatten().unique()
        union=union[union>=0]
        if not len(union):continue
        new+=len(union)
        idx=encode(c,s,union)
        qr=q@idx['p']
        if optimized:
            inv=torch.empty(c.n,device='cuda',dtype=torch.int32)
            inv[union]=torch.arange(len(union),device='cuda',dtype=torch.int32)
            lookup={tc:inv[x.clamp_min(0)].masked_fill_(x<0,-1) for tc,x in zip(cs,flat)}
        if proof is not None:
            info=dict(s=s,fields={k:digest(v) for k,v in idx.items() if torch.is_tensor(v)},points=[])
            proof.append(info)
        sums=[]
        for x in choices:
            r=x['R'];ci,sv=data[s[0],x['C']]
            sub=ci[:,:r].contiguous()
            pos=lookup[x['C']][:,:r].contiguous() if optimized else torch.searchsorted(union,sub).int().masked_fill_(sub<0,-1)
            out=api.extension('fp16').fused(sv[:,:r].contiguous(),pos,idx['mid'],idx['far'],idx['scale_mid'],idx['scale_far'],qr,idx['head'],idx['beta_head'],idx['beta_aux'],idx['originals'],c.inp['L'],r,c.inp['mode'],False)
            if proof is not None:
                info['points'].append([x['C'],r,digest(pos),digest(sub),digest(sv[:,:r]),digest(out[0])])
            cnt=(out[0][:,:,None]==gt[:,None,:]).any(1).sum()
            sums.append(cnt if optimized else int(cnt))
        if optimized:sums=torch.stack(sums).tolist()
        saved=[dict(**x,F=n/gt.numel(),n_encoded=len(union)) for x,n in zip(choices,sums)]
        assert all(x['F']<=x['S'] for x in saved)
        cache[key]=saved;result.extend(saved)
    return result,new,hits

class Request:
    def __init__(self,c,hw,p,stage,detail):
        self.c=c;self.hw=hw;self.p=p;self.stage=stage;self.detail=detail
        self.visits={};self.cache={};self.proof=[] if detail else None
        self.ids=None
    def init(self):
        c=self.c
        t=sync_time();self.ids=old.samples(c,128,100);self.q=c.x[self.ids]
        a=sync_time();vals,g=old7.dense(c,self.q,self.ids);self.gt=g[:,:10]
        self.gaps=(vals[:,9]-vals[:,10]).cpu().tolist()
        self.times=dict(sample=a-t,exact=sync_time()-a)
        if self.detail:self.times.update(ids=digest(self.ids),gt=digest(self.gt))
    def scan(self,h,limit):
        if self.stage>=2:
            from .prefix import incremental
            return incremental(self,h,limit)
        key=h,limit
        if key not in self.visits:
            layers,data,tm=old7.prefix(self.c,self.ids,self.q,self.gt,limit,h)
            self.visits[key]=(layers,data)
            return layers,data,dict(**tm,cached=False)
        layers,data=self.visits[key]
        return layers,data,dict(route=0.,project_scan=0.,merge=0.,pairs=0,projected_rows=0,cached=True)
    def tier(self,cap):
        start=sync_time();c=self.c;i=c.inp;hw=self.hw;params=self.p
        grid=space(c.ev,dict(i,meta=dict(i['meta'],cap_bytes=cap)),100,hw)
        visits=[];selected=[];history=[];prev=set();d=dict(s=None,reason='no_legal_shape')
        if grid and self.ids is None:self.init()
        for k,limit in [(3,256),(5,256)]+[(8,j) for j in [256,512,1024,2000]]:
            a=sync_time();keep=pool(grid,params['eta'],params['limit'],k,'B')
            if not keep or (tuple(keep),limit) in prev:continue
            prev.add((tuple(keep),limit))
            h=max(x[0] for x in keep)
            self.widths=sorted({s[0] for s in keep})
            layers,data,tm=self.scan(h,limit)
            t=sync_time()
            tr=dict(gaps=self.gaps,layers=[dict(h=j,C=C,R=R,**v) for (j,C,R),v in layers.items()])
            pred=estimates(grid,keep,tr,i,hw)
            sc=score(i,hw,pred)
            d=choose(grid,i,sc,params['epsilon'])
            tentative=d
            close=False
            if d['s']:
                pts={(x['C'],x['R']):x for x in pred if x['s']==d['s']}
                close=min(pts[C,R]['pred']-g for g,(_,C,R) in zip(i['targets'],d['proxy']))<=.005
            tm['model']=sync_time()-t;t=sync_time()
            if not selected and (close or not sc) and any(all(any(x['s']==s and x['S']>=g for x in pred) for g in i['targets']) for s in keep):
                selected,reasons=old7.rank(c,pred,i['targets'])
                assert len(selected)<=3*len(i['targets'])
            rep=[];new=hits=0
            if selected and self.stage!=-1:
                rep,new,hits=replay(c,self.q,self.gt,data,pred,selected,self.stage>=1,self.proof,self.cache)
                d=choose(grid,i,score(i,hw,rep,'F'),params['epsilon'])
            tm.update(replay=sync_time()-t,window=k,maxC=limit,h=h,n_shapes=len(keep),n_replayed=len(selected),encoded=new,reused=hits,duration=sync_time()-a)
            if self.detail:history.append(dict(keep=keep,selection=selected,decision=d,replay=rep,no_replay=tentative,
                coverage=[max(x['S'] for x in pred if x['s']==s) for s in keep],pred_hash=hashlib.sha256(repr(pred).encode()).hexdigest()))
            visits.append(tm)
            if d['s']:break
        return dict(cap=cap,decision=d,visits=visits,history=history,seconds=sync_time()-start,
                    peak_bytes=torch.cuda.max_memory_allocated())

def select(c,hw,p,lo,hi,stage=0,detail=False,method='V2',carry=None):
    assert 0<lo<=hi
    start=sync_time()
    if method in ('V0','V1','serial'):
        assert lo==c.meta['cap_bytes'] and hi==lo*6//5
        tiers=[]
        for pct in {'V0':[120],'V1':[100],'serial':[100,120]}[method]:
            z=prior.run(c,pct,hw,p,'B',detail)
            tiers.append(dict(**z,cap=lo*pct//100))
            if z['decision']['s']:break
        times={}
        proof=None
    else:
        assert method=='V2'
        context=Request(c,hw,p,stage,detail);tiers=[]
        for cap in dict.fromkeys((lo,hi)):
            z=context.tier(cap);tiers.append(z)
            if z['decision']['s']:break
        times=getattr(context,'times',{})
        proof=context.proof
        if carry is not None and z['decision']['s'] and hasattr(context,'head'):
            carry.update(head=context.head,valid=context.valid)
        del context
    d=tiers[-1]['decision']
    if d['s']:assert d['bytes']<=tiers[-1]['cap']
    return dict(seconds=sync_time()-start,tier=len(tiers) if d['s'] else 0,decision=d,tiers=tiers,times=times,proof=proof)
