from .common import *

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 assert not (OUT/'EXPERIMENT_LOCK.json').exists(),'Never overwrite a lock'
 p1=ROOT/'V100/stpq/p1_method_validation'
 obj=dict(start_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),locked_at=time.time(),approval='PENDING',
 inputs={ds:read(p1/'inputs'/ds/'TEST_INPUTS.json') for ds in DATASETS},
 input_policy='Recorded P1 audit hashes only; test array reads only in independent formal workers after selection locks',
 timing=dict(rounds=5,directions=2,warmup=2,calls=3,bootstrap=2000,boundary='GPU FP32 query to GPU original Top10 IDs',exclusive=True),
 budgets=BUDGET,absolute_targets={k:v-.002 for k,v in FP16.items()},
 grids=dict(GIST=dict(configs=['A1','A2'],tc=[64,96,128,256],R=[32,64],local_k=16),COHERE=dict(configs=['A1','A2','B1'],tc=[64,96,128],R=[32,64,128],local_k=32),LAION=dict(dims=[[128,128,256],[64,160,288],[96,128,288],[96,160,256]],tc=[24,32,48],R=[128,256],local_k=32),OPENAI=dict(tc=TCS,R=[32,64,128]),DEEP=dict(configs=[[[8,8],[32,64]],[[8,8],[64,32]],[[9,7],[32,64]]],tc=[32,64,96,128],R=[64,128],local_k=128)),
 allocator=dict(templates=[[16,8,4],[10,8,7]],seeds=[100,42,2026],screen_queries=256,screen_base=100000,validation_sizes=[512,2048],max_full_builds=3,shortlist='Top1 per template/width; up to4 uniformly spaced width ranks per template; deterministic ties',screen_ranking='coverage descending, corrected neighbor RMSE ascending, NMSE ascending, shape ID',alpha=.05,correction='Bonferroni 3 candidates x 2 looks; one-sided paired percentile bootstrap 50000 seed100',reject='No candidate passes corrected upper bound .002 + coverage + native RMSE + storage',timing_batch='P1 deployment batch, repeated disjoint base-validation queries for timing only; no-self exclusion quality separately',lodo='Choose start size512 or2048 using other datasets base calibration only; minimize later-validation false release then total measured cost; no formal quality reads'),
 spherical=dict(variant='b3_dual_stream_overlap',K=2000,iterations=20,seed=100,frac=1.,batch=8192,pca_sample=100000),
 protection='Only two new directories; no production/history/paper writes',figures=['PNG','PDF'])
 dump(OUT/'PROTOCOL_DRAFT.json',obj)
 dump(OUT/'PROTECTED_BEFORE.json',protected())
 dump(OUT/'START_STATE.json',dict(commit=obj['start_commit'],status=subprocess.check_output(['git','status','--short'],text=True,cwd=ROOT)))
 (OUT/'PROTOCOL.md').write_text('# P2 protocol — pending explicit timing approval\n\n'+json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
