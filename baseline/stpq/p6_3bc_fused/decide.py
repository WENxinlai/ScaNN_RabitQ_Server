from .bench import *
def main():
    assert all((OUT/d/'selection.done').exists() for d in DATASETS)
    a={d:read(OUT/d/'SELECTION.json') for d in DATASETS}
    def med(d,v):
        z=[r['seconds'] for r in a[d] if r['version']==v and r['trial']>=0]
        assert len(z)==5
        return np.median(z)
    ratios={v:[med(d,v)/med(d,'V0') for d in DATASETS] for v in passed()}
    gm={v:float(np.exp(np.mean(np.log(z)))) for v,z in ratios.items()}
    win=min(gm,key=lambda k:(gm[k],not k.startswith('V5'),k!='V5S'))
    print(gm,win,flush=True)
    seal('WINNER',dict(winner=win,ratios=ratios,geomeans=gm,selection={d:sha(OUT/d/'SELECTION.json') for d in DATASETS},
         time=time.time(),sources={p.name:sha(p) for p in CODE.iterdir() if p.is_file()}))
if __name__=='__main__':main()
