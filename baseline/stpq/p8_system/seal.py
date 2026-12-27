from .common import *
def main():
    if (OUT/'SELECTOR_LOCK.json').exists():
        locked('SELECTOR_LOCK')
        return
    a=locked('EXPERIMENT_LOCK')
    expected=previous.lock75('SELECTOR_LOCK')['decisions']
    decisions={}
    for d in DATASETS:
        replay=locked(d+'/REPRODUCTION')
        assert replay['s']==expected[d]['V2']['s']
        assert replay['selection']['tier']==expected[d]['tier']
        assert replay['bytes']==expected[d]['V2']['bytes']
        states=[]
        for j in range(1,6):
            row=locked(d+f'/BUILD_{j}')
            r={x['path']:x for x in row['rows']}
            assert set(r)==set('NQF')
            for k in 'QF':
                assert sha(CACHE/d/r[k]['state'])==r[k]['state_hash']
            states.append(dict(trial=j,hash=sha(OUT/d/f'BUILD_{j}.json'),F=r['F']['s'],Q=r['Q']['s'],
                          B=r['F']['single']['s'],reference=locked('CONTROLS')[d]))
        decisions[d]=dict(Q=replay['s'],S=replay['s'],F=states[0]['F'],N=locked(d+'/NATIVE')['sha'],
                          tier=locked(d+'/BUILD_1')['rows'][next(j for j,x in enumerate(locked(d+'/BUILD_1')['rows']) if x['path']=='F')]['selection']['tier'],states=states)
    seal('SELECTOR_LOCK',dict(time=time.time(),algorithm='P76 V2 stage 2 plus b3 full',decisions=decisions,
                             sources={f.name:sha(f) for f in CODE.glob('*.py')},protocol=a['protocol']))
if __name__=='__main__':main()
