"""Small correctness checks only; timings are not recorded as benchmark results."""
import argparse
import os
from pathlib import Path
import numpy as np
from baseline.dedup_extensions.semhash_skip_exact import SkipExactSemHashRunner, validate_equivalence
from baseline.dedup_extensions.validate import fixture
from baseline.incremental_dedup.common import write_json, sha_array


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    os.sched_setaffinity(0,set(range(8)))
    base,q,truth=fixture()
    # Retain duplicate vectors in S with different record IDs.
    base=np.concatenate([base,base[:1]])
    checks=[]
    for degree in [4,8,16]:
        runner=SkipExactSemHashRunner(base,degree)
        fingerprint=sha_array(runner.instance.index.vectors)
        for budget in [64,128,256,512,1024]:
            for qq,tt in [(q,truth),(q[::-1].copy(),truth[::-1]),(q[16:],truth[16:])]:
                original,_,od=runner.query_original(qq,budget,.95)
                flags,_,diag=runner.query(qq,budget,.95)
                check=validate_equivalence(flags,diag,original,od)
                assert np.array_equal(flags,tt)
                assert len(runner.instance.index.items)==len(base)
                assert sha_array(runner.instance.index.vectors)==fingerprint
                runner.assert_original_unchanged()
                checks.append(dict(connectivity=degree,expansion_search=budget,queries=len(qq),**check))
        try:runner.query(q[:0],64,.95)
        except ValueError:pass
        else:raise AssertionError('Empty input validation was removed')
    write_json(a.output,dict(status='passed',checks=checks,original_package_unchanged=True,
        duplicate_vectors_in_S_retained=True,Q_Q_only_duplicates_kept=True,
        empty_input_validation_preserved=True,performance_measurements=False))


if __name__=='__main__':main()
