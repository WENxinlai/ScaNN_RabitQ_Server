"""Allocation accounting. Allocator peaks are not total device/process peaks."""
import gc


def torch_inventory(named):
    """Count each underlying storage once, including padding and shared views."""
    seen = set()
    rows = []
    for name, value in named.items():
        storage = value.untyped_storage()
        key = (str(value.device), storage.data_ptr(), storage.nbytes())
        rows.append(dict(name=name, shape=list(value.shape), dtype=str(value.dtype),
                         logical_bytes=value.numel()*value.element_size(),
                         storage_bytes=storage.nbytes(), unique=key not in seen))
        seen.add(key)
    return dict(tensors=rows, unique_storage_bytes=sum(r['storage_bytes'] for r in rows if r['unique']))


class TorchAccounting:
    def __init__(self, torch):
        self.t = torch

    def snapshot(self):
        self.t.cuda.synchronize()
        return dict(active_bytes=self.t.cuda.memory_allocated(),
                    reserved_bytes=self.t.cuda.memory_reserved(),
                    scope='PyTorch caching allocator; excludes CUDA context/library allocations')

    def begin(self):
        gc.collect()
        self.t.cuda.synchronize()
        self.before = self.snapshot()
        self.t.cuda.reset_peak_memory_stats()

    def end(self):
        after = self.snapshot()
        peak = self.t.cuda.max_memory_allocated()
        return dict(before=self.before, after=after, peak_active_bytes=peak,
                    extra_peak_active_bytes=peak-self.before['active_bytes'],
                    peak_reserved_bytes=self.t.cuda.max_memory_reserved())


class RmmAccounting:
    """Install before Resources/CuPy tensors; track above and below RMM pool."""
    def __init__(self, cp, rmm, instrument=True):
        self.cp, self.rmm, self.instrument = cp, rmm, instrument
        from rmm.allocators.cupy import rmm_cupy_allocator
        self.raw = rmm.mr.CudaMemoryResource()
        self.upstream = rmm.mr.StatisticsResourceAdaptor(self.raw) if instrument else self.raw
        self.pool = rmm.mr.PoolMemoryResource(self.upstream, initial_pool_size=256*1024**2)
        self.active = rmm.mr.StatisticsResourceAdaptor(self.pool) if instrument else self.pool
        rmm.mr.set_current_device_resource(self.active)
        cp.cuda.set_allocator(rmm_cupy_allocator)

    def snapshot(self):
        self.cp.cuda.runtime.deviceSynchronize()
        return dict(active_bytes=int(self.active.allocation_counts.current_bytes) if self.instrument else None,
                    reserved_bytes=int(self.pool.pool_size()),
                    scope='Allocations passing through installed RMM resource; excludes CUDA context and bypass allocations')

    def begin(self):
        assert self.instrument
        gc.collect()
        self.before = self.snapshot()
        self.active.push_counters()
        self.upstream.push_counters()

    def end(self):
        self.cp.cuda.runtime.deviceSynchronize()
        active = self.active.pop_counters()
        reserved = self.upstream.pop_counters()
        # Nested counters start at zero: add bytes live at the interval boundary.
        return dict(before=self.before, after=self.snapshot(),
                    peak_active_bytes=self.before['active_bytes']+int(active.peak_bytes),
                    extra_peak_active_bytes=int(active.peak_bytes),
                    peak_reserved_bytes=self.before['reserved_bytes']+int(reserved.peak_bytes))
