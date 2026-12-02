"""Conditional full-partition gate after all four fixed-input snapshots agree."""
import argparse, json, os, subprocess, time
from pathlib import Path
from .run import ROOT, RUN, CACHE, MODES, sources, setup
from baseline.partition_profile.run import dump


def worker(mode, repeat, kind):
    from baseline.assignment_layout_v2 import run as runner
    from baseline.center_update_profile.run import new_builder
    from .adapter import GemmBuilder
    original_factory = runner.factory

    def factory(x, method, k, threshold=.1, variant='current'):
        if variant in ('current', 'cublas'):
            return original_factory(x, method, k, threshold, variant='store2d')
        b = new_builder(x, GemmBuilder)
        b.linear_batch = 256
        b.reuse_workspace = False
        b.gemm_variant = variant
        return b

    setup()
    runner.factory = factory
    runner.RUN = RUN / 'full_partition'
    runner.CACHE = CACHE / 'full_partition'
    runner.RUN.mkdir(exist_ok=True)
    runner.CACHE.mkdir(exist_ok=True)
    runner.worker(mode, repeat, kind)


def queue(gpu):
    import fcntl
    from baseline.rabitq_comparison.gpu import NVML
    out = RUN / 'full_partition'
    out.mkdir(exist_ok=True)
    lock = (out / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert json.loads((RUN / 'QUEUE_AUDIT.json').read_text())['status'] == 'passed'
    failures = []
    for i in (1, 21, 50, 100):
        r = json.loads((RUN / f'iteration_{i}.json').read_text())
        for m in MODES:
            q = r['quality'][m]
            if not (q['bitwise_different_elements'] == q['different_labels'] == q['loss_vector']['bitwise_different_elements'] == 0):
                failures.append(dict(iteration=i, mode=m, quality=q))
    if failures:
        dump(out / 'PROGRESS.json', dict(status='numerical_gate_not_met', full_partition_trials=0, failures=failures))
        return
    frozen = sources()
    dump(out / 'SOURCE_LOCK.json', frozen)
    for p in frozen:
        dest = CACHE / 'full_partition' / 'source' / p
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / p).read_bytes())
    nv = NVML()
    prefix = ROOT / '.conda/envs/TCR'
    jobs = [(m, 0, 'audit') for m in MODES[1:]]
    jobs += [(m, r, 'formal') for r in range(3) for m in (MODES if r != 1 else MODES[::-1])]
    done = []
    for mode, repeat, kind in jobs:
        name = f'{mode}_{repeat}' if kind == 'formal' else f'{mode}_audit'
        assert not (out / f'{name}.json').exists()
        while not nv.idle(gpu):
            dump(out / 'PROGRESS.json', dict(status='waiting_for_gpu', job=name, completed=done))
            time.sleep(10)
        state = nv.state(gpu)
        assert sources() == frozen
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=state['uuid'], CUDA_HOME=str(prefix), TORCH_CUDA_ARCH_LIST='7.0', MAX_JOBS='2', OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8', PYTHONUNBUFFERED='1')
        env['PATH'] = str(prefix / 'bin') + ':' + env.get('PATH', '')
        with (out / f'{name}.log').open('x') as log, (out / f'{name}.gpu.jsonl').open('x') as mon:
            child = subprocess.Popen([str(prefix / 'bin/python'), '-m', 'baseline.assignment_gemm_fusion.formal', 'worker', '--mode', mode, '--repeat', str(repeat), '--kind', kind], cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            dump(out / 'PROGRESS.json', dict(status='running', job=name, pid=child.pid, completed=done, gpu=gpu))
            while child.poll() is None:
                state = nv.state(gpu)
                state['epoch'] = time.time()
                mon.write(json.dumps(state) + '\n')
                mon.flush()
                if any(p['pid'] != child.pid for p in state['processes']):
                    child.terminate()
                    child.wait()
                    raise RuntimeError('foreign GPU process')
                time.sleep(.5)
        if child.returncode:
            dump(out / 'PROGRESS.json', dict(status='failed', job=name, completed=done, returncode=child.returncode))
            raise RuntimeError(name)
        assert sources() == frozen
        done.append(name)
    dump(out / 'PROGRESS.json', dict(status='complete', completed=done, gpu=gpu))
    dump(out / 'QUEUE_AUDIT.json', dict(status='passed', source_hashes=True, single_gpu=True, completed=done))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['worker', 'queue'])
    p.add_argument('--mode', choices=MODES, default='fused')
    p.add_argument('--kind', choices=['audit', 'formal'], default='formal')
    p.add_argument('--repeat', type=int, default=0)
    p.add_argument('--gpu', type=int, default=5)
    a = p.parse_args()
    if a.action == 'queue':
        queue(a.gpu)
    else:
        worker(a.mode, a.repeat, a.kind)
