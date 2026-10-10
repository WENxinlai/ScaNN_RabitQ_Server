"""Explicit fixed-index metadata, never query answers or routing results.

Create after index build/load and recreate on replacement or mutation. In-place
PyTorch changes are detected; external CUDA writes require explicit invalidation.
"""
import torch


class QueryIndexContext:
    def __init__(self, assignments, original_ids, num_clusters):
        if assignments.device != original_ids.device or not assignments.is_cuda:
            raise ValueError('Index metadata must be on the same CUDA device')
        self.assignments, self.original_ids = assignments, original_ids
        self.num_clusters = num_clusters
        self.versions = (assignments._version, original_ids._version)
        self.counts = torch.bincount(assignments, minlength=num_clusters)
        self.offsets = torch.cat([torch.zeros(1, device=assignments.device, dtype=torch.long),
                                  self.counts.cumsum(0)]).int()
        self.ids_i32 = original_ids.int()
        self.ready = torch.cuda.Event()
        self.stream = torch.cuda.current_stream(assignments.device).cuda_stream
        self.ready.record(torch.cuda.current_stream(assignments.device))

    def validate(self, assignments, original_ids, num_clusters):
        if (assignments is not self.assignments or original_ids is not self.original_ids
                or num_clusters != self.num_clusters
                or self.versions != (assignments._version, original_ids._version)):
            raise ValueError('Stale query context: rebuild after index mutation or replacement')
        stream = torch.cuda.current_stream(assignments.device)
        if stream.cuda_stream != self.stream:
            stream.wait_event(self.ready)

    @property
    def allocated_bytes(self):
        arrays = [self.counts, self.offsets]
        if self.ids_i32 is not self.original_ids:
            arrays.append(self.ids_i32)
        return sum(x.numel()*x.element_size() for x in arrays)
