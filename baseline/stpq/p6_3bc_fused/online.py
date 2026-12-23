from .bench import *
@torch.no_grad()
def main(ds):
    winner=locked('WINNER')['winner']
    inp=inputs(ds)
    indexes={}
    for v in ['V0','V1',winner]:
        indexes[v]=build_fixed(inp,v)[-1];release()
    dest=OUT/ds/'ONLINE.json'
    raw=read(dest) if dest.exists() else []
    verified=rows(dest.parent/'QUALITY.csv')
    for pt in inp.meta['points']:
        if not pt['target']:continue
        tc,r,k=pt['tc'],pt['r'],pt['lk']
        def one(v):
            return search(indexes[v],inp.full,tc,r,k,inp.meta['mode'])[0]
        for rnd in range(5):
            for direction in [1,-1]:
                for v in list(indexes)[::direction]:
                    if any(x['top_c']==tc and x['version']==v and x['round']==rnd and x['direction']==direction for x in raw):continue
                    exclusive()
                    for _ in range(2):ids=one(v)
                    sec=[]
                    for _ in range(3):
                        t=sync();ids=one(v);sec.append(sync()-t)
                    exclusive()
                    expected=next(x for x in verified if x['version']==v and int(x['top_c'])==tc)
                    assert ah(ids.cpu().numpy())==expected['id_sha']
                    raw.append(dict(dataset=ds,version=v,round=rnd,direction=direction,uuid=exclusive(),top_c=tc,R=r,local_k=k,
                                    n=len(inp.full),mean=np.mean(sec),t0=sec[0],t1=sec[1],t2=sec[2],hits=int(expected['hits'])))
                    dump(dest,raw)
        print(ds,tc,len(raw))
    assert len(raw)==30*(len(POINTS[ds])-1)
if __name__=='__main__':execute('online',main)
