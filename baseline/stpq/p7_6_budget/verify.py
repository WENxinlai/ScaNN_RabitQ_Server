"""Base-only replay after the extension-shape correction, excluded from timings."""
from .development import *
def verify(d):
    prepare();hw=lock75('PARAMETERS');p=lock75(d+'/PARAMS')
    c=load(d)
    a=select(c,hw,p,*limits(c.inp),0,True)
    b=select(c,hw,p,*limits(c.inp),2,True)
    compare(a,b)
    assert a['proof']==b['proof']
    def preds(o):
        return [v['pred_hash'] for t in o['tiers'] for v in t['history']]
    assert preds(a)==preds(b)
    assert a['times']['gt']==b['times']['gt'] and a['times']['ids']==b['times']['ids']
    dump(OUT/d/'VERIFIED.json',dict(uuid=check(),time=time.time(),s=b['decision']['s'],tier=b['tier'],
        pred=preds(b),all_replay_equal=True,gt=b['times']['gt'],ids=b['times']['ids'],code=sha(CODE/'prefix.py')))
if __name__=='__main__':verify(sys.argv[1])
