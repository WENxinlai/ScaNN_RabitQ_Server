from .common import *
from statistics import median
def main():
    t={d:locked(d+'/DEV') for d in DSETS[:2]}
    rows=[]
    for d,v in t.items():
        vals=[locked(d+f'/pilot_{j}_hybrid') for j in range(1,7)]
        v['hybrid']=dict(valid=locked(d+'/dev_hybrid')['valid'],seconds=median(k['seconds'] for k in vals),
                         peak=max(k['peak']['nvml_peak_mib'] for k in vals))
        for m,data in v.items():
            logs=[locked(d+f'/pilot_{j}_'+m) for j in range(1,7)]
            ctrl='encode0' if m in ('A2','encode0') else 'A0'
            row=dict(dataset=d,variant=m,control=ctrl,**data,delta_ms=(v[ctrl]['seconds']-data['seconds'])*1000,
              project_ms=median(k.get('project',0) for k in logs)*1000 if ctrl=='A0' else None,
              timing='separate block' if m=='hybrid' else 'alternating',
              q25=np.percentile([k['seconds'] for k in logs],25),q75=np.percentile([k['seconds'] for k in logs],75))
            if m not in ('A0','A2','encode0'):
                checks=locked(d+'/dev_'+m)
                row.update(**{k+'_same':v for k,v in checks['checks'].items()})
                row.update(**{k:sum(x[k] for x in checks['work']) for k in ['fp32_diff','fp16_diff','calls','row_cols','hit']})
            rows.append(row)
    write('DEVELOPMENT',rows)
    u,v=t.values()
    good=lambda m:all(x[m]['valid'] for x in (u,v)) and u[m]['seconds']<u['A0']['seconds'] and v[m]['seconds']<=v['A0']['seconds']*1.05
    def best(opts):
        return min((m for m in opts if good(m)),key=lambda m:u[m]['seconds'],default=None)
    a1=best(['cross','bounded','full'])
    ab=best(['maximum','increment','adaptive','hybrid'])
    m=best([k for k in (a1,ab) if k]) or 'A0'
    opt=all(x['A2']['valid'] and x['A2']['seconds']<x['encode0']['seconds'] for x in (u,v))
    plan=dict(method=m,encoder=opt,A1=a1,A1B=ab,development=sha(OUT/'DEVELOPMENT.csv'),
              combo=sha(path('COMBO_LOCK')),lock=sha(path('LOCK')))
    if not done('PLAN'):seal('PLAN',plan)
    else:assert locked('PLAN')==plan
    print(plan)
if __name__=='__main__':main()
