"""Read-only instrumentation of the accepted partition implementation."""
import time
from contextlib import contextmanager
import torch
from baseline.center_update_profile.instrument import annotated
from baseline.center_update_profile.solve_workspace import SolveWorkspaceBuilder
from baseline.center_update_profile.fused import FusedCenterBuilder
from baseline.index_build_kernels.cached import CachedBuilder


class Recorder:
    def __init__(self, events=True):
        self.events=events;self.pending=[]

    @contextmanager
    def stage(self,name):
        a=b=None
        if self.events:
            a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record()
        start=time.perf_counter()
        with torch.profiler.record_function('center/'+name):yield
        host=(time.perf_counter()-start)*1000
        if b is not None:b.record()
        self.pending.append((name,a,b,host))

    def collect(self):
        out={}
        for name,a,b,host in self.pending:
            row=out.setdefault(name,dict(calls=0,event_ms=0.,host_ms=0.))
            row['calls']+=1;row['host_ms']+=host
            if a is not None:row['event_ms']+=a.elapsed_time(b)
        self.pending.clear();return out


class DetailedBuilder(SolveWorkspaceBuilder):
    pass

DetailedBuilder.assign=annotated(CachedBuilder.assign,[
    ('changed =','assignment_metadata'),('self.loss_cache =','assignment_metadata'),
    ('selected =','assignment_metadata'),('cn =','assignment_metadata'),
    ('dots =','assignment_mm'),('self.ops.cache_losses','assignment_losses'),
    ('self.cached_centers =','assignment_metadata'),('(losses, labels) =','assignment_argmin'),
    ('invalid =','assignment_argmin'),('labels.masked_fill_','assignment_argmin'),
    ('losses.masked_fill_','assignment_argmin'),
])
DetailedBuilder._statistics=annotated(FusedCenterBuilder._statistics,[
    ('order =','grouping'),('rows =','grouping'),('signs =','grouping'),
    ('counts =','grouping'),('offsets =','grouping'),('sizes =','grouping_host'),
    ('buckets =','grouping_host'),('for (key, size) in','grouping_host'),
    ('width =','batch_metadata'),('ks =','batch_metadata'),('col =','batch_metadata'),
    ('valid =','batch_metadata'),('pos =','batch_metadata'),('ids =','gather_weight'),
    ('x =','gather_weight'),('a =','gather_weight'),('b =','gather_weight'),
    ('sign =','gather_weight'),('y =','gather_weight'),('right =','gather_weight'),
    ('gram =','gram_bmm'),('weighted =','first_order'),('vector =','first_order'),
    ('weight =','first_order'),('self.center_ops.write_stats','stat_writeback'),
])
DetailedBuilder._solve=annotated(SolveWorkspaceBuilder._solve,[
    ('ks =','solve_metadata'),('(matrix, rhs) =','system_prepare'),
    ('(factor, info) =','cholesky'),('answer =','triangular_solve'),
    ('self.center_ops.scatter','center_scatter'),('statuses =','status_transfer'),
    ('self._fallback','fallback'),
])
