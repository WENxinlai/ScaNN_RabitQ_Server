"""Post-hoc timing, attribution and scenario checks without new GPU work."""
from .common import *
from .results import readfresh,best
def main():
    rows=[];stages=[];memory=[];data=table(OUT/'FRESH_TARGETS.csv')
    for d in DATASETS:
        sol=lock75('SELECTOR_LOCK')['decisions'][d]
        for j in range(1,6):
            z=lock75(d+f'/BUILD_{j}');a=next(x for x in z['paths'] if x['way']=='auto')
            q=readfresh(d,j)
            actual=tuple(a['s']) if a['s'] else None
            for tier,step in enumerate(a['selection']['tiers'],1):
                v=step['visits']
                stages.append(dict(dataset=d,trial=j,tier=tier,cap=step['cap'],s=step['decision']['s'],time_s=step['seconds'],
                    projection_s=sum(x['project'] for x in v),scan_s=sum(x['scan'] for x in v),merge_s=sum(x['merge'] for x in v),
                    replay_s=sum(x['replay'] for x in v),encoded=sum(x['encoded'] for x in v),
                    gt=a['selection']['times']['exact'] if tier==1 else 0,visits=len(v),
                    max_h=max(x['h'] for x in v),max_C=max(x['maxC'] for x in v),torch_cumulative_peak=step['peak_bytes']))
            for v in data:
                if v['dataset']!=d or int(v['trial'])!=j or v['method']!='V2':continue
                goal=float(v['target'])
                ref=ast.literal_eval(v['ref']) if v['ref'] else None
                rk=best(q,ref,goal);r=q.get(rk,{})
                y=q.get(best(q,actual,goal),{})
                highest=max((x for k,x in q.items() if k[0]==actual),key=lambda x:x['recall'],default={})
                rr={k:highest.get(k) for k in ['C','R','U','A','S','recall','scans','local_loss','merge_loss','route_loss','rerank_loss']}
                row=dict(**v,ref_C=r.get('C'),ref_R=r.get('R'),ref_QPS=r.get('qps'),ref_recall=r.get('recall'),
                         chosen_scans=y.get('scans'),ref_scans=r.get('scans'),**{'max_'+k:v for k,v in rr.items() if k!='recall'})
                row['combined_status']='RECALL_FAIL' if not y else 'NO_REFERENCE' if not r else 'PASS' if float(v['retention'])>=.9 else 'QPS_FAIL'
                rows.append(row)
        ret=read(OUT/d/'PAIRED.json')
        for key,m in ret['inventory'].items():
            memory.extend(dict(dataset=d,index=key,component=k,bytes=v) for k,v in m.items())
    csv_write(OUT/'REBUILD_75.csv',rows)
    csv_write(OUT/'BUILD_TIERS.csv',stages)
    csv_write(OUT/'RESIDENT_DETAIL.csv',memory)
    assert len(rows)==75
if __name__=='__main__':main()
