"""Approved center-update diagnosis. Formal times always use uninstrumented fit."""
import argparse
import gc
import json
from pathlib import Path
import time
import numpy as np
import torch
from baseline.partition_ablation.common import load_data, dump, sha
from baseline.partition_ablation.controlled import fit
from baseline.center_update_profile.instrument import ProfileBuilder
from baseline.index_build_kernels.cached import CachedBuilder
from baseline.index_build_kernels.optimized import load_extension
from scann_indexing import compute_eta

ROOT = Path('/home/lwx')
RUN = ROOT/'V100/index_build_optimization/20261201_center_update_profile'
TRACE = ROOT/'.cache/center_update_profile/20261201'


def new_builder(x, cls):
    return cls(x, compute_eta(x, .1), batch_size=4096, cluster_tile=2000,
               update_mode='cached', solve_batch=64, refresh_interval=20)


def setup():
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    load_extension()


def smoke():
    setup()
    rows = []
    for d in (128, 200, 512):
        torch.manual_seed(100)
        x = torch.nn.functional.normalize(torch.randn(257, d, device='cuda'), dim=1)
        a, b = new_builder(x, CachedBuilder), new_builder(x, ProfileBuilder)
        ca = x[:8].clone(); cb = ca.clone()
        labels = torch.arange(len(x), device='cuda') % 7
        for step in range(23):
            if step in (1, 4, 21):
                labels = labels.clone(); labels[:3] = (labels[:3] + 1) % 8
            if step == 3:
                labels = torch.arange(len(x), device='cuda') % 7
            a.update(labels, ca); b.update(labels, cb)
            torch.cuda.synchronize(); b.recorder.collect()
            for name in ('gram', 'vector', 'weight', 'previous_labels'):
                assert torch.equal(getattr(a, name), getattr(b, name)), (d, step, name)
            assert torch.equal(ca, cb), (d, step, 'centers')
            assert a.last_update == b.last_update
        # End-to-end assignment/update trajectory with fresh caches.
        a, b = new_builder(x, CachedBuilder), new_builder(x, ProfileBuilder)
        ca = x[:8].clone(); cb = ca.clone()
        for step in range(4):
            la, va = a.assign(ca); lb, vb = b.assign(cb)
            assert torch.equal(la, lb) and torch.equal(va, vb)
            a.update(la, ca); b.update(lb, cb)
            torch.cuda.synchronize(); b.recorder.collect()
            assert torch.equal(ca, cb)
        rows.append(dict(d=d, fixed_label_steps=23, trajectory_steps=4, exact=True))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as prof:
        b.update(lb, cb)
        torch.cuda.synchronize()
    b.recorder.collect()
    profile_summary(prof, 0)
    dump(RUN/'SMOKE.json', dict(status='complete', checks=rows))


def summary():
    formal = [json.loads(p.read_text()) for p in sorted(RUN.glob('formal_*.json'))]
    diagnostic_path = RUN/'diagnostic.json'
    diag = json.loads(diagnostic_path.read_text()) if diagnostic_path.exists() else None
    lines = ['# T2I 中心更新 profiling', '', '正式计时与插桩诊断分开；不含量化、查询。', '',
             '|重复|分区秒|迭代数|活跃峰值 GiB|', '|---|---:|---:|---:|']
    for row in formal:
        lines.append(f"|{row['repeat']}|{row['partition_s']:.6f}|{row['iterations']}|{row['active_peak']/2**30:.3f}|")
    if formal:
        times = [r['partition_s'] for r in formal]
        lines += ['', f'均值 {np.mean(times):.6f} 秒；中位数 {np.median(times):.6f} 秒。']
    if diag:
        lines += ['', '## 逐轮更新诊断', '',
                  'CUDA event 跨度包含可能的主机提交空隙；host_ms包含scope提交及同步等待。两者不能相加。',
                  '每轮未归因差额包含迁移判断、缓存维护、插桩与同步等；正式性能只用上表。', '',
                  '|轮类型|轮数|更新wall总秒|分配wall总秒|', '|---|---:|---:|---:|']
        for kind in (True, False):
            selected = [r for r in diag['iterations'] if r['refresh'] == kind]
            lines.append(f"|{'完整刷新' if kind else '增量/不变'}|{len(selected)}|{sum(r['update_s'] for r in selected):.4f}|{sum(r['assignment_s'] for r in selected):.4f}|")
        lines += ['', '|阶段|CUDA event累计ms|主机scope累计ms|调用数|', '|---|---:|---:|---:|']
        totals = {}
        for row in diag['iterations']:
            for name, values in row['stages'].items():
                acc = totals.setdefault(name, dict(event_ms=0., host_ms=0., calls=0))
                for key in acc: acc[key] += values[key]
        for name, val in sorted(totals.items(), key=lambda kv:-kv[1]['event_ms']):
            lines.append(f"|{name}|{val['event_ms']:.3f}|{val['host_ms']:.3f}|{val['calls']}|")
        lines += ['', f"诊断状态：{diag['status']}；完整输出与正式运行匹配：{diag.get('matches_formal', '待核对')}。",
                  'CUPTI逐轮原始作用域及CUDA活动摘要见 profiler_iter_*.json；trace路径写在摘要中。']
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')


def profile_summary(prof, iteration):
    TRACE.mkdir(parents=True, exist_ok=True)
    trace = TRACE/f'iter_{iteration}.json'
    prof.export_chrome_trace(str(trace))
    raw = json.loads(trace.read_text())['traceEvents']
    kernels_raw = [e for e in raw if e.get('cat') == 'kernel']
    assert kernels_raw, 'No actual CUDA kernels in CUPTI trace'
    events = prof.events()
    gpu = [e for e in events if e.device_type == torch.autograd.DeviceType.CUDA]
    assert gpu, 'No CUDA activities captured; CUPTI diagnosis unavailable'
    rows = []
    for e in prof.key_averages():
        if e.key.startswith('center/') and e.device_type == torch.autograd.DeviceType.CPU:
            rows.append(dict(name=e.key, count=e.count, cpu_total_us=e.cpu_time_total,
                             device_total_us=e.device_time_total))
    kernels = {}
    for e in kernels_raw:
        entry = kernels.setdefault(e['name'], dict(count=0, device_us=0.))
        entry['count'] += 1; entry['device_us'] += e['dur']
    dump(RUN/f'profiler_iter_{iteration}.json', dict(iteration=iteration, trace=str(trace),
         cuda_kernel_count=len(kernels_raw), scopes=rows, cuda_kernels=kernels,
         cuda_kernel_ms=sum(e['dur'] for e in kernels_raw)/1000,
         note='Only Chrome trace cat=kernel counts as kernels; GPU user annotations excluded. CPU scope device totals may include transfers; nested operator times must not be summed.'))


def worker(action, repeat):
    setup()
    x, q, gt, ids, metadata = load_data(); del q, gt
    gx = torch.from_numpy(x).cuda(); initial = gx[torch.from_numpy(ids).cuda()]
    del x
    fit(gx[:521], gx[:8], 'anisotropic', max_iters=2)
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    if action == 'formal':
        out = RUN/f'formal_{repeat}.json'; assert not out.exists(), out
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        centers, labels, order, counts, info = fit(gx, initial, 'anisotropic')
        torch.cuda.synchronize(); elapsed = time.perf_counter()-begin
        active, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        assert len(labels) == 1000000 and int(counts.sum()) == len(labels)
        assert bool(torch.isfinite(centers).all()) and int(labels.min()) >= 0
        dump(out, dict(status='complete', repeat=repeat, partition_s=elapsed,
             iterations=info['iterations'], implementation=info, input=metadata,
             active_peak=active, reserved_peak=reserved, torch=torch.__version__,
             centers_sha256=sha(centers.cpu().numpy()), labels_sha256=sha(labels.cpu().numpy())))
    else:
        builder = new_builder(gx, ProfileBuilder); centers = initial.clone()
        result = dict(status='running', input=metadata, iterations=[])
        for iteration in range(100):
            torch.cuda.synchronize(); begin = time.perf_counter()
            labels, _ = builder.assign(centers)
            torch.cuda.synchronize(); assignment_s = time.perf_counter()-begin
            old = centers.clone()
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            selected = iteration in (0, 1, 19, 20, 49, 99)
            profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA]) if selected else None
            if profiler: profiler.__enter__()
            begin = time.perf_counter()
            builder.update(labels, centers)
            torch.cuda.synchronize(); update_s = time.perf_counter()-begin
            if profiler: profiler.__exit__(None, None, None)
            peak = torch.cuda.max_memory_allocated()
            stages = builder.recorder.collect()
            shift = float((centers-old).norm())
            row = dict(iteration=iteration+1, assignment_s=assignment_s, update_s=update_s,
                 shift=shift, stages=stages, active_peak=peak,
                 recomputed_centers=builder.recomputed_centers, **builder.last_update)
            result['iterations'].append(row)
            dump(RUN/'diagnostic.json', result)
            if profiler: profile_summary(profiler, iteration+1)
            print(iteration+1, builder.last_update, assignment_s, update_s, flush=True)
            if shift < 1e-5: break
        labels, _ = builder.assign(centers)
        order = torch.argsort(labels); counts = torch.bincount(labels, minlength=2000)
        torch.cuda.synchronize()
        result.update(status='complete', centers_sha256=sha(centers.cpu().numpy()),
                      labels_sha256=sha(labels.cpu().numpy()), fallbacks=builder.fallbacks)
        formals = [json.loads(p.read_text()) for p in RUN.glob('formal_*.json')]
        result['matches_formal'] = all(result['centers_sha256']==r['centers_sha256'] and
                    result['labels_sha256']==r['labels_sha256'] for r in formals) and len(formals)==3
        dump(RUN/'diagnostic.json', result)
        assert result['matches_formal'], 'Diagnostic trajectory differs; do not attribute as same trajectory'
    summary()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['smoke','formal','diagnostic','summary'])
    parser.add_argument('--repeat', type=int, default=0)
    args = parser.parse_args(); RUN.mkdir(parents=True, exist_ok=True)
    if args.action == 'smoke': smoke()
    elif args.action == 'summary': summary()
    else: worker(args.action, args.repeat)
