# LAION 图片→图片双阈值评测

状态：failed；当前任务：None。

完成配置：0/216；显存跳过：0；含预热调用：0。

S=900K，Q=100/1000/10000，tau=0.85/0.90；2预热+5正式；各方法串行。
两阈值共用历史索引，分别独立查询计时；构建单列。结果分别作图。

错误：Traceback (most recent call last):
  File "/home/lwx/baseline/dedup_extensions/laion_image_run.py", line 341, in queue
    execute(f'validate_{method}', method, ['--action', 'validate', '--method', method])
  File "/home/lwx/baseline/dedup_extensions/laion_image_run.py", line 335, in execute
    if p.returncode: raise RuntimeError(f'{name} failed: {logfile}')
RuntimeError: validate_semhash failed: /home/lwx/.cache/semantic_dedup_incremental/20261112_laion_image_dual_tau_v1/validate_semhash.log
