from .common import *
def main():
    assert subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()=='main'
    assert not (OUT/'EXPERIMENT_LOCK.json').exists(),'Existing lock: do not overwrite'
    refs={ds:read(PRIOR/'offline'/ds/'FP16_REFERENCE.json') for ds in DS}
    hashes={ds:read(PRIOR/'offline'/ds/'INPUTS.json') for ds in DS}
    p0=[config([256,256],[8,8],1,'B0'),config([128,128,256],[8,8,8],2,'B1'),config([256,256],[9,7],1,'B2'),config([128,128,256],[10,8,7],2,'B3')]
    j=dict(created_epoch=time.time(),start_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        uniform=p0,widths=WIDTHS,frozen=FROZEN,budgets=BUDGET,full_fp16={ds:refs[ds]['final_recall10'] for ds in DS},
        energy_thresholds=E1_GRID,squared_thresholds=E2_GRID,quality_loss_pp=.20,bootstrap=dict(n=2000,seed=100,unit='query',CI=.95),
        threshold_diagnostic=dict(tau=.90,near_width=.01,decision='max approximate score among returned Top10; no exact witness repair'),
        reference_hashes=hashes,prior_reference_sources={ds:dict(path=str(PRIOR/'offline'/ds/'FP16_REFERENCE.json'),sha256=sha(PRIOR/'offline'/ds/'FP16_REFERENCE.json')) for ds in DS},
        P03A='Unrotated PCA prefix FP16; full original-coordinate FP16 base/query rerank, diagnostic without storage cap.',
        P03B='Fixed complete stored representation; prefix of actual rotated columns; recompute FP16 beta_head and delta; keep beta_total.',
        zero_rule='Mandatory zero-vector candidates merged at score 0 before global Top-R; route coverage includes mandatory zero set; report raw cluster-only coverage too.',
        score_proxy='tr((W.T diag(lambda) W)^2) / sum(lambda^2); W=P.T @ actual_columns, base-only uncentered moment.',
        LODO='Minimize training false feasible count, then false infeasible count, then mean excess selected width, then lower threshold; heldout labels never used in threshold selection.',
        null_predictions='If no width meets threshold: INFEASIBLE, preserve row.',raw_query_or_gt_read_before_lock=False,
        templates=[[16,8,4],[10,8,7],[9,8,7],[10,8,6],[12,8,6],[12,8,4],[16,8,6],[9,7],[8,4],[8,8],[8,8,8]],
        mapping='FP16-first and two-tier: first segment; other three-tier: first two segments',
        integer_lower_bound='All decreasing integer 16>=b1>b2>b3>=2, mappings h and hm; same S4 constraints; all candidates retained compressed.',
        performance_timing=False,figures=['PDF','PNG'],confirmed_by='Explicit user execution request 2026-12-18')
    dump(OUT/'PROTECTED_BEFORE.json',protected());dump(OUT/'EXPERIMENT_LOCK.json',j)
    (OUT/'EXPERIMENT_LOCK.sha256').write_text(sha(OUT/'EXPERIMENT_LOCK.json')+'\n')
    (OUT/'PROTOCOL.md').write_text('# Locked P0 protocol\n\n'+json.dumps(j,indent=2)+'\n')
    dump(OUT/'START_STATE.json',dict(commit=j['start_commit'],git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),environment='TCR Python; no production kernels changed'))
    print('LOCKED',sha(OUT/'EXPERIMENT_LOCK.json'))
if __name__=='__main__':main()
