"""Instrument existing update statements without changing their expressions."""
import ast
import inspect
import textwrap
import time
from contextlib import contextmanager
import torch
from baseline.index_build_kernels.cached import CachedBuilder
from baseline.index_build_kernels.incremental import IncrementalBuilder


class Recorder:
    def __init__(self):
        self.pending = []

    @contextmanager
    def stage(self, name):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin = time.perf_counter()
        with torch.profiler.record_function('center/' + name):
            start.record()
            yield
            end.record()
        self.pending.append((name, start, end, time.perf_counter() - begin))

    def collect(self):
        # Caller synchronizes once, after the entire update, not each stage.
        result = {}
        for name, start, end, host in self.pending:
            row = result.setdefault(name, dict(calls=0, event_ms=0., host_ms=0.))
            row['calls'] += 1
            row['event_ms'] += start.elapsed_time(end)
            row['host_ms'] += host * 1000
        self.pending.clear()
        return result


def annotated(fn, phases):
    """Wrap top-level consecutive simple statements; preserve loops and branches."""
    source = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(source)
    def classify(stmt):
        line = ast.unparse(stmt).splitlines()[0]
        for prefix, phase in phases:
            if line.startswith(prefix):
                return phase
        return None
    def visit_body(body):
        output = []
        for stmt in body:
            phase = classify(stmt)
            if phase:
                scope = ast.parse(f"with self.recorder.stage({phase!r}):\n    pass").body[0]
                scope.body = [stmt]
                output.append(scope)
            else:
                for field in ('body', 'orelse', 'finalbody'):
                    if hasattr(stmt, field):
                        setattr(stmt, field, visit_body(getattr(stmt, field)))
                output.append(stmt)
        return output
    tree.body[0].body = visit_body(tree.body[0].body)
    ast.fix_missing_locations(tree)
    namespace = dict(fn.__globals__)
    exec(compile(tree, '<center_update_instrumentation>', 'exec'), namespace)
    return namespace[fn.__name__]


class ProfileBuilder(CachedBuilder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.recorder = Recorder()


ProfileBuilder._statistics = annotated(IncrementalBuilder._statistics, [
    ('order =', 'grouping'), ('rows =', 'grouping'), ('signs =', 'grouping'),
    ('counts =', 'grouping'), ('offsets =', 'grouping'),
    ('sizes =', 'grouping_host'), ('buckets =', 'grouping_host'),
    ('for key, size in', 'grouping_host'), ('for (key, size) in', 'grouping_host'),
    ('width =', 'batch_metadata'),
    ('ks =', 'batch_metadata'), ('col =', 'batch_metadata'),
    ('valid =', 'batch_metadata'), ('pos =', 'batch_metadata'), ('ids =', 'batch_metadata'),
    ('x =', 'gather_weights'), ('a =', 'gather_weights'), ('b =', 'gather_weights'),
    ('sign =', 'gather_weights'), ('y =', 'weighting'), ('right =', 'weighting'),
    ('gram =', 'gram_bmm'), ('weighted =', 'first_order'),
    ('vector =', 'first_order'), ('weight =', 'first_order'),
    ('if replace:', 'stat_writeback'),
])
ProfileBuilder._solve = annotated(IncrementalBuilder._solve, [
    ('ks =', 'solve_metadata'), ('matrix =', 'system_matrix'), ('matrix +=', 'system_matrix'),
    ('(factor, info) =', 'cholesky'), ('factor, info =', 'cholesky'), ('centers[ks] =', 'solve'),
    ('if infos:', 'solve_status_fallback'),
])
