"""LAION protocol confirmed on 2026-09-14; pure budget and blocked GT helpers."""
import numpy as np
from benchmark_anns_confirmed import initial_grid, refine_grid

TARGETS = [.85, .90, .95, .97, .99]
OURS_INITIAL = [8,12,16,20,24,28,32,40,48,56,64,80,96,112,128,160,192,224,256,320,384,448,512,768,1024]


def missing_targets(rows):
    return [t for t in TARGETS if not any(p['valid'] and t <= p['recall_at_10'] <= t+.002 for p in rows)]


def search_budgets(method, rows):
    """Caller appends measurements to rows before requesting the next budget.

    Search choices use only this index's points. Each setting is measured once.
    """
    seen = set()
    def fresh(points, stage):
        for p in points:
            key = tuple(sorted(p.items()))
            if key not in seen:
                seen.add(key)
                yield p, stage
    if method == 'ours':
        yield from fresh([dict(top_c=c) for c in OURS_INITIAL], 'initial')
        if max(r['recall_at_10'] for r in rows if r['valid']) < .99:
            yield from fresh([dict(top_c=c) for c in [1280,1536,1792,2000]], 'extended_high')
        if min(r['recall_at_10'] for r in rows if r['valid']) > .85:
            yield from fresh([dict(top_c=c) for c in [1,2,4,6]], 'extended_low')
        for level in range(4):
            pts = sorted((r for r in rows if r['valid']), key=lambda r:r['params']['top_c'])
            candidates=[]
            for left,right in zip(pts,pts[1:]):
                lo,hi=left['params']['top_c'],right['params']['top_c']
                if hi-lo>1 and any(min(left['recall_at_10'],right['recall_at_10'])<t<max(left['recall_at_10'],right['recall_at_10']) for t in TARGETS):
                    candidates.append(dict(top_c=(lo+hi)//2))
            yield from fresh(candidates, f'refine{level+1}')
    else:
        yield from fresh(initial_grid(method), 'initial')
        if method == 'cagra' and missing_targets(rows):
            # Include small explicit limits even for large candidate pools.
            for size in [512,1024]:
                yield from fresh([dict(itopk_size=size,max_iterations=i,search_width=1)
                                  for i in [1,2,4,8,16,32,64,128,256,512,1024,0]], 'extended_high')
        elif method == 'ggnn':
            if max(r['recall_at_10'] for r in rows if r['valid']) < .99:
                yield from fresh([dict(tau_query=t,max_iterations=i) for t in [.6,1.,1.5,2.]
                                  for i in [1000,2000,4000,8000]], 'extended_high')
            if min(r['recall_at_10'] for r in rows if r['valid']) > .85:
                yield from fresh([dict(tau_query=t,max_iterations=i) for t in [0.,.6]
                                  for i in [1,2,4]], 'extended_low')
        for level in range(4):
            yield from fresh(refine_grid(method, rows.copy()), f'refine{level+1}')


def exact_topk(x, q, k=10, query_tile=128, base_tile=65536):
    """Exhaustive top-k with bounded query/base tiles; accepts CPU or CUDA torch tensors."""
    import torch
    if len(x)<k or x.ndim!=2 or q.ndim!=2 or x.shape[1]!=q.shape[1]:
        raise ValueError('Invalid exact-search shape')
    all_ids,all_scores=[],[]
    for begin in range(0,len(q),query_tile):
        query=q[begin:begin+query_tile]
        best_v=best_i=None
        for offset in range(0,len(x),base_tile):
            score=query @ x[offset:offset+base_tile].T
            v,i=score.topk(min(k,score.shape[1]),dim=1)
            i=i+offset
            if best_v is not None:
                v=torch.cat((best_v,v),dim=1); i=torch.cat((best_i,i),dim=1)
                best_v,order=v.topk(min(k,v.shape[1]),dim=1)
                best_i=i.gather(1,order)
            else:
                best_v,best_i=v,i
        all_ids.append(best_i.cpu().numpy()); all_scores.append(best_v.cpu().numpy())
    return np.concatenate(all_ids),np.concatenate(all_scores)
