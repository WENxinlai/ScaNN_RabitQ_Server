from .common import *
def main():
 assert subprocess.check_output(['git','branch','--show-current'],text=True,cwd=ROOT).strip()=='main'
 assert not (OUT/'EXPERIMENT_LOCK.json').exists(),'Never replace a locked run'
 OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
 dump(OUT/'RECOVERY_LOG.json',[])
 spec=dict(locked_epoch=time.time(),start_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip(),
  confirmed='User explicitly approved four protocol questions, with Top3, seeds and oracle additions',
  formal_configs=FORMAL,budgets=BUDGET,full_fp16_reference=FP16,top_c=TCS,R_grid=RGRID,
  timing=dict(boundary='GPU FP32 query to GPU original Top10 IDs; excludes build/JIT/transfers',rounds=5,directions=2,warmup_per_slot=2,calls_per_slot=3,
   aggregate='median/IQR of 10 group means',speed_CI='paired bootstrap 2000 resamples of paired round-direction groups; seed100',
   phase='separate CUDA-event calls, 10 samples; no event instrumentation in formal wallclock',exclusive=True),
  allocator=dict(templates=[[16,8,4],[10,8,7],[9,7]],alignment=32,max_stage1=256,max_payload_bits=8,
   spectral_thresholds=[.65,.70,.76,.77,.80],neighbor_widths=[-32,0,32],top_splits_per_width=[1,3],
   pseudo_sizes=[128,512,2048],main_seed=100,stability_seeds=[42,100,2026],stability_size=512,
   pseudo_rule='Nonzero base rows, fixed RNG; exact Top100 excludes self before ranking; no query/GT reads during selection',
   quality='FP16 recall loss <=.002; coverage >= FP16 recall-.002 necessary; neighbor IP RMSE <= native individual on identical pseudo pairs; memory/payload caps',
   choice='Minimum independently measured pseudo-query GPU latency among calibration-passing candidates; no fallback presented as pass',
   LODO='Use only base-calibration data from other datasets to choose size: maximize viable selections then minimize disagreements with their 2048-sample decision then minimize size. Heldout own base calibration is allowed; no formal test quality used.',
   A0='Minimum theoretical distortion subject to memory/payload/kernel shape, no energy floor',A1='A0 + E1>=.70',A2=['A0 + E1>=.76','A0 + E1>=.77'],
   oracle='After selection lock: union of generated top3 candidates, spectral allocator selections, explicit historical/S4/S5 configs for primary datasets; no test-informed new candidates'),
  attribution=dict(dataset='LAION',dims=[128,128,256],bits=[[8,8,8],[10,8,7]],rotation=[False,True],beta_head=[False,True],beta_delta=[False,True],
   final_formula='Full frozen offline representation IP + enabled beta_head + enabled beta_delta. delta=FP16(beta_total-beta_head), unchanged by toggle; main query candidate IDs plus fixed C3 candidate replay.',
   fixed_candidates='C3=[10,8,7], rotation on, both biases on',pairs='same frozen 100K random and all GT Top100 pairs',bootstrap=2000),
  input_policy='Primary datasets frozen native cuVS K2000, PCA and pairs; OPENAI/DEEP reuse historical partitions, supplement missing PCA/reference only in new cache. LAION_TEXT spectra only.',
  extra_budgets_note='OPENAI historical tc64/R64/lk32; DEEP historical tc64/R128/lk128, both10K. Partition types explicitly distinct; new L2-routed FP16 references measured after lock.',
  correction='Evaluate mode0 delta and mode2 direct-total plus FP32 head correction for numerical audit; select mode2 only if mode0 differs from offline reference >.02pp, without changing budgets. Frozen A1/B3 retain archived production mode.',
  unpack_cost='Standalone decode kernel and same-routing predecoded-head Stage1 counterfactual, explicitly not an additive pure decode time or an official index storage result',
  test_query_selection=False,figures=['PNG','PDF'])
 dump(OUT/'PROTECTED_BEFORE.json',protected());dump(OUT/'EXPERIMENT_LOCK.json',spec)
 (OUT/'EXPERIMENT_LOCK.sha256').write_text(sha(OUT/'EXPERIMENT_LOCK.json')+'\n')
 (OUT/'PROTOCOL.md').write_text('# P1 locked protocol\n\nApproved workload, grid and selection rules; no post-test retuning.\n\n```json\n'+json.dumps(spec,indent=2)+'\n```\n')
 dump(OUT/'START_STATE.json',dict(commit=spec['start_commit'],status=subprocess.check_output(['git','status','--short'],text=True,cwd=ROOT)))
 print('LOCK',sha(OUT/'EXPERIMENT_LOCK.json'))
if __name__=='__main__':main()
