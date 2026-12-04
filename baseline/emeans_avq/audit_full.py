"""Untimed independent dense scoring check on the saved million-vector index."""
import json
import torch
from baseline.rabitq_comparison.common import dump
from .worker import setup,data,CACHE,RUN
from .query import prepare_index,search


def main():
    setup();x,q,gt,_=data();part=torch.load(CACHE/'build_0/partition.pt',weights_only=True,map_location='cuda')
    c,l=part['centers'],part['labels'];books=torch.load(CACHE/'build_0/codebooks.pt',weights_only=True,map_location='cuda')
    records=[]
    for name in ('fp16','pq','avq'):
        codes=None if name=='fp16' else torch.load(CACHE/f'build_0/{name}.pt',weights_only=True,map_location='cuda')
        idx=prepare_index(x,c,l,codes=codes,books=books)
        if name=='fp16': dense=idx
        else:dense=prepare_index(x,c,l,codes=codes,books=books,predecode=True)
        # Same candidate set, independently assembled, then FP32 dense dot on
        # FP16-rounded operands. All candidate rows included; no codebook LUT.
        qsmall=q[:3];ci=(qsmall@c.T).topk(40,dim=1).indices
        actual_ids,actual_scores=search(idx,qsmall,40)
        for row in range(3):
            mask=(l[:,None]==ci[row][None,:]).any(1)
            chosen=mask[dense.ids.long()]
            values=dense.raw[chosen].float()@qsmall[row].half().float()
            scores,positions=values.topk(10)
            expected_ids=dense.ids[chosen][positions]
            overlap=float((expected_ids[:,None]==actual_ids[row][None,:]).any(1).float().mean())
            # Actual full-index samples should not be numerically ambiguous.
            assert overlap==1, (name,row,overlap)
            error=float((scores-actual_scores[row]).abs().max())
            assert error<2e-6,(name,row,error)
            records.append(dict(method=name,query_id=row,top_c=40,candidates=int(chosen.sum()),
                                top10_set_overlap=overlap,max_score_error=error))
        del idx,dense,codes
    dump(RUN/'FULL_INDEX_ORACLE.json',dict(status='passed',timed=False,checks=records))
    print(json.dumps(records,indent=2))


if __name__=='__main__':main()
