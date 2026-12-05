"""Native E-means partition, same timing boundary as controlled trainers."""
import time
import torch
from baseline.emeans_avq.partition import load_emeans, DEFAULT_SOURCE


@torch.no_grad()
def fit_emeans(x,k=2000,seed=100,epochs=5):
    cls=load_emeans()
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    resident=torch.cuda.memory_allocated();start=time.perf_counter()
    model=cls(x.shape[1],k,nepochs=epochs,seed=seed,quantizer=None,assignment_backend='native')
    centers,_=model.train(x)
    torch.cuda.synchronize();train=time.perf_counter()-start;st=time.perf_counter()
    _,labels=model.assign(x);labels=labels.long();centers=centers.float().contiguous()
    torch.cuda.synchronize();final=time.perf_counter()-st;st=time.perf_counter()
    order=torch.argsort(labels);counts=torch.bincount(labels,minlength=k)
    offsets=torch.cat((counts.new_zeros(1),counts.cumsum(0)))
    torch.cuda.synchronize();organize=time.perf_counter()-st;total=time.perf_counter()-start
    return dict(centers=centers,labels=labels,order=order,offsets=offsets,metadata=dict(
        config=dict(method='emeans',k=k,seed=seed,epochs=epochs),history=[],
        source=str(DEFAULT_SOURCE),recipe=model.recipe,assignment_recipe=model.assignment_recipe,
        times=dict(train_time=train,final_assign_time=final,organize_time=organize,total_partition_time=total),
        peak_active_bytes=torch.cuda.max_memory_allocated(),input_resident_bytes=resident,
        incremental_peak_bytes=torch.cuda.max_memory_allocated()-resident,
        reserved_peak_bytes=torch.cuda.max_memory_reserved(),final_reassignment=True,
        note='Native initialization and schedule; no common initial centers.'))
