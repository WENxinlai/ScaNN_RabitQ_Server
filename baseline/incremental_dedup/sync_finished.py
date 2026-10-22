"""After successful audits, commit only this run and append its project memory.

Refuse concurrent staged changes, a dirty memory file, a different branch/remote,
or unexpected artifacts. Never reset, force-push, or stage other source work.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time
import traceback
from baseline.incremental_dedup.common import ROOT, write_json


def git(*args, check=True):
    return subprocess.run(['git',*args],cwd=ROOT,text=True,capture_output=True,check=check)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run',type=Path,required=True)
    a=p.parse_args(); run=a.run.resolve()
    assert run.parent==ROOT/'V100/semantic_dedup_incremental'
    state=ROOT/'.cache/semantic_dedup_incremental'/run.name/'GIT_SYNC.json'
    if state.exists(): raise FileExistsError(state)
    write_json(state,dict(status='waiting_for_final_audit'))
    commit=None
    try:
        while True:
            record=json.loads((run/'FINALIZATION.json').read_text())
            if record['status']=='failed': raise RuntimeError('Finalization failed; nothing committed')
            if record['status']=='complete': break
            time.sleep(30)
        audit=json.loads((run/'FINAL_AUDIT.json').read_text()); assert audit['status']=='passed'
        assert git('branch','--show-current').stdout.strip()=='main', 'Branch changed; manual review needed'
        assert git('remote','get-url','--push','origin').stdout.strip() in {
            'git@github.com:WENxinlai/ScaNN_RabitQ_Server.git',
            'https://github.com/WENxinlai/ScaNN_RabitQ_Server.git'}, 'Remote changed'
        assert not git('diff','--cached','--name-only').stdout.strip(), 'Concurrent staged work preserved'
        assert not git('diff','--name-only','--','PROJECT_MEMORY.md').stdout.strip(), 'Concurrent memory edits preserved'
        root_names={'LOCK.json','QUEUE_prepare.json','QUEUE_measure.json','PROVENANCE.json','FINALIZATION.json',
            'PROGRESS.json','PROGRESS.md','CONFIGURATIONS.csv','CUMULATIVE_COST.csv','FLAGS_AUDIT.csv',
            'INITIAL_COST.json','INITIAL_COST.csv','STAGE_DIAGNOSTICS.csv','TARGETS.csv','TIME_RECALL.png',
            'QPS_RECALL.png','REPORT.md','FINAL_AUDIT.json'}
        allowed=[]
        for path in run.rglob('*'):
            if not path.is_file(): continue
            assert not path.is_symlink()
            rel=path.relative_to(run); parts=rel.parts
            ok=(len(parts)==1 and (parts[0] in root_names or re.fullmatch(r'(LAION|T2I|SIFT)_(prepare|ours|nemo)\.log',parts[0])))
            if len(parts)==3 and parts[0] in ['LAION','T2I','SIFT']:
                if parts[1]=='data': ok=parts[2] in ['BATCH_REMOVED.csv','DATA.json','GPU.jsonl','REFERENCE.csv']
                if parts[1] in ['ours','nemo']:
                    ok=parts[2] in ['RESULTS.json','GPU.jsonl','DELIVERED_FLAGS_AUDIT.json'] or bool(
                        re.fullmatch(r'b\d+_k\d+_r-?\d+(_scores)?\.csv',parts[2]))
            assert ok, f'Unexpected file, not staged: {rel}'
            assert path.stat().st_size < 50_000_000, f'Unexpected large artifact: {rel}'
            allowed.append(str(path.relative_to(ROOT)))
        memory=ROOT/'PROJECT_MEMORY.md'
        entry=(f'\n\n### 17.6 正式增量去重网格完成（{run.name}）\n\n'
               f'- 同一GPU0串行完成{audit["configurations"]}个配置、{audit["trials"]}次含预热运行；'
               '全部落盘Q删除标记已独立重算TP/FP/FN/TN，官方Q覆盖及得分审计、Ours reference一致性检查通过。\n'
               f'- 完整报告、两张PNG、配置/IQR/目标质量表、初始及累计成本在`{run.relative_to(ROOT)}/`。'
               '阈值与参数均按LOCK冻结，90/95/99%只从满足精确率门槛的实测配置选择，未达到则注明，不外推。\n'
               '- LAION10000样本不足；LAION/T2I仍为用户确认的跨模态向量阈值匹配。'
               '累计成本是初始准备加1至5次固定Q重算，不声称测过不同到达批次。'
               '具体质量/速度以REPORT和TARGETS为准，不能把不等质量点直接称为加速比。\n')
        memory.write_text(memory.read_text()+entry)
        git('add','--','PROJECT_MEMORY.md',*allowed)
        staged=git('diff','--cached','--name-only').stdout.splitlines()
        assert all(x=='PROJECT_MEMORY.md' or x in allowed for x in staged)
        git('-c','core.whitespace=cr-at-eol','diff','--cached','--check','--','PROJECT_MEMORY.md',
            str(run.relative_to(ROOT))+'/*.json',str(run.relative_to(ROOT))+'/*.csv',str(run.relative_to(ROOT))+'/*.md')
        git('commit','-m','Complete fixed-history incremental dedup evaluation',
            '-m',f'Compare host-Q-to-host-flags latency and duplicate-decision recall for Ours and official NeMo. '
                 f'Validation: all {audit["configurations"]} configurations and {audit["trials"]} trials audited; '
                 'shared full-S exact labels, native Q coverage/witness checks, and Ours reference comparisons passed. '
                 'Preserve unmet targets and unavailable LAION 10K; export PNG curves and observed cumulative costs.')
        commit=git('rev-parse','HEAD').stdout.strip()
        pushed=git('push','origin','main',check=False)
        write_json(state,dict(status='pushed' if pushed.returncode==0 else 'local_commit_unsynchronized',
                              commit=commit,push_stdout=pushed.stdout,push_stderr=pushed.stderr))
        print(json.dumps(json.loads(state.read_text()),ensure_ascii=False),flush=True)
    except BaseException:
        write_json(state,dict(status='needs_review',commit=commit,traceback=traceback.format_exc()))
        raise


if __name__=='__main__':
    main()
