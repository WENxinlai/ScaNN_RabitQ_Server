from .development import *
def advance(stage):
    a=verdict(stage)
    more=max(a.values())>1.10
    if stage==1:
        hot=[]
        for d in DATASETS:
            z=read(OUT/d/'CAL_1.json')
            f=[sum(w['project_scan'] for t in x['tiers'] for w in t['visits'])/x['seconds'] for x in z if x['method']=='V2' and x['trial']]
            if np.median(f)>.20:hot.append(d)
        print('prefix above 20%',hot)
        more=more and bool(hot)
    if stage==2:more=False
    dest='GATE_'+str(stage)
    if not (OUT/(dest+'.json')).exists():
        seal(dest,dict(time=time.time(),ratios=a,advance=more,gm=math.exp(np.mean(np.log(list(a.values()))))))
    assert lock75(dest)['advance']==more
    if more:print('continue',stage+1)
if __name__=='__main__':advance(int(sys.argv[1]))
