"""Create disclosed patches in ignored caches; never edit installed packages."""
import difflib
import json
from pathlib import Path
import shutil
import subprocess

from baseline.incremental_dedup.common import ROOT, sha_file, write_json

CACHE = ROOT/'.cache/semantic_dedup_incremental/20261111_baseline_integration'
OUT = ROOT/'V100/semantic_dedup_incremental/20261111_sift_integration_v1'
COMMITS = {'semhash':'19f9c590913eac243cba2ab2c9a89e45082a16df',
           'SemDeDup':'6b4194511202c29b0e1ac8c730996777449ea2a4'}


def change(text, old, new):
    assert text.count(old)==1, old
    return text.replace(old,new)


def patch(original, target, name, replacements):
    text = original.read_text(); revised = text
    for old,new in replacements:
        revised = change(revised,old,new)
    target.write_text(revised)
    diff = ''.join(difflib.unified_diff(text.splitlines(True),revised.splitlines(True),
                                      fromfile=name,tofile=name,n=0))
    path = ROOT/'baseline/dedup_extensions'/f'{name.replace("/","_")}.patch'
    path.write_text(diff)
    return dict(original=str(original),original_sha256=sha_file(original),
                patched=str(target),patched_sha256=sha_file(target),patch=str(path),patch_sha256=sha_file(path))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for name,commit in COMMITS.items():
        got = subprocess.check_output(['git','-C',str(CACHE/'sources'/name),'rev-parse','HEAD'],text=True).strip()
        assert got==commit
    src = CACHE/'sources/SemDeDup'
    dst = CACHE/'semdedup_patched'
    shutil.copytree(src,dst,dirs_exist_ok=True,ignore=shutil.ignore_patterns('.git','__pycache__'))
    patches = [patch(src/'semdedup.py',dst/'semdedup.py','semdedup.py',[
        ('        cluster_reps.to(device)','        cluster_reps = cluster_reps.to(device)'),
        ('        ## -- if the max sim between one example',
         '        # Cross-set adaptation: Q rows cannot supply a deletion witness.\n'
         '        history_count = getattr(self.args, "history_count", None)\n'
         '        if history_count is not None:\n'
         '            triu_sim_mat[history_count:, :] = -torch.inf\n\n'
         '        ## -- if the max sim between one example')])]
    nemo = ROOT/'.venvs/nemo_curator/lib/python3.11/site-packages/nemo_curator'
    overlay = CACHE/'nemo_overlay/nemo_curator'
    shutil.copytree(nemo,overlay,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    rel='stages/deduplication/semantic/pairwise.py'
    patches.append(patch(nemo/rel,overlay/rel,'nemo_pairwise.py',[
        ('    batch_size: int = 1024,\n','    batch_size: int = 1024,\n    history_count: int | None = None,\n'),
        ('        del batch, pairwise_sim_matrix',
         '        if history_count is not None:\n'
         '            triu_sim_matrix[history_count:, :] = -torch.inf\n'
         '        del batch, pairwise_sim_matrix'),
        ('max_similarity, max_indices = pairwise_cosine_similarity_batched(cluster_embeddings, self.pairwise_batch_size)',
         'history_count = int((ranked_metadata_df["source"] == 0).sum())\n'
         '        assert bool((ranked_metadata_df["source"].iloc[:history_count] == 0).all())\n'
         '        assert bool((ranked_metadata_df["source"].iloc[history_count:] == 1).all())\n'
         '        max_similarity, max_indices = pairwise_cosine_similarity_batched(\n'
         '            cluster_embeddings, self.pairwise_batch_size, history_count=history_count)')]))
    write_json(OUT/'SOURCES.json',dict(commits=COMMITS,patches=patches,
        note='Only patches/adapters are tracked; full official sources stay in ignored cache.'))
    print('Prepared',OUT/'SOURCES.json')


if __name__=='__main__':
    main()
