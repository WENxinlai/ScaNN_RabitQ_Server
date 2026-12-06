"""Resumable public fbin prefix download and disjoint, base-only ID splits."""
import argparse
import fcntl
import hashlib
import json
import os
import struct
import time
import urllib.request
import urllib.error
import http.client
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / '.cache/e2e_final/stage1'
OUT = ROOT / 'V100/e2e_final/stage1_new_datasets'
SOURCES = {
    'COHERE': ('https://comp21storage.z5.web.core.windows.net/wiki-cohere-35M/wikipedia_base.bin', 35000000, 768),
    'OPENAI': ('https://comp21storage.z5.web.core.windows.net/arxiv-openaiv2-2M/openai_base.bin', 2321096, 1536),
}


def fetch_range(url, begin, stop, total, etag, opener):
    req = urllib.request.Request(url, headers={'Range': f'bytes={begin}-{stop-1}'})
    with opener.open(req, timeout=90) as response:
        expected = f'bytes {begin}-{stop-1}/{total}'
        if response.status != 206 or response.headers.get('Content-Range') != expected:
            raise RuntimeError(f'Range mismatch: {dict(response.headers)}')
        current_etag = response.headers.get('ETag')
        if etag and etag != current_etag:
            raise RuntimeError('Source ETag changed; refuse mixing revisions')
        data = response.read()
    if len(data) != stop-begin:
        raise http.client.IncompleteRead(data, stop-begin-len(data))
    return data, current_etag


def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n'); tmp.replace(path)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()


def download(ds, rows=1030000):
    url, n, d = SOURCES[ds]
    folder = CACHE / ds; folder.mkdir(parents=True, exist_ok=True)
    out = OUT / ds; out.mkdir(parents=True, exist_ok=True)
    path = folder / 'source_prefix.fbin'
    end = 8 + rows * d * 4
    manifest = folder / 'DOWNLOAD.json'
    state = json.loads(manifest.read_text()) if manifest.exists() else {}
    if state and (state['url'] != url or state['rows'] != rows):
        raise ValueError('Existing download uses different source or prefix size')
    committed = state.get('committed_bytes', 0)
    if path.exists():
        if path.stat().st_size < committed: raise RuntimeError('Committed download truncated')
        with path.open('r+b') as f: f.truncate(committed)
    elif committed: raise RuntimeError('Missing committed download')
    state.update(url=url, source_shape=[n, d], rows=rows, target_bytes=end)
    # A forwarded proxy can disappear when its owning session closes. Keep
    # both routes available; transient network failures must not kill the queue.
    transports = [('environment_proxy', urllib.request.build_opener()),
                  ('direct', urllib.request.build_opener(urllib.request.ProxyHandler({})))]
    active = 0
    while committed < end:
        stop = min(end, committed + (16 << 20))
        attempt = 0
        while True:
            route, opener = transports[active]
            try:
                data, etag = fetch_range(url, committed, stop, 8+n*d*4, state.get('etag'), opener)
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as exc:
                if isinstance(exc, urllib.error.HTTPError) and 400<=exc.code<500 and exc.code not in (408,429):
                    raise
                attempt += 1
                state.update(status='retry_wait', retry_attempt=attempt, route=route,
                             last_error=repr(exc), updated=time.time())
                write_json(out / 'DOWNLOAD_PROGRESS.json', state)
                print(ds, 'download retry', attempt, route, repr(exc), flush=True)
                active = 1-active
                time.sleep(min(60, 2 ** min(attempt,6)))
        # File-system and integrity errors are fatal; never retry an incomplete
        # local write by appending a second copy of the same network range.
        with path.open('r+b' if path.exists() else 'wb') as f:
            f.seek(committed); f.truncate(); f.write(data); f.flush(); os.fsync(f.fileno())
        committed = stop
        state.update(committed_bytes=committed, etag=etag, updated=time.time(),
                     status='downloading', route=route, retry_attempt=0, last_error=None)
        write_json(manifest, state)
        write_json(out / 'DOWNLOAD_PROGRESS.json', state)
        print(ds, 'download', committed, '/', end, route, flush=True)
    with path.open('rb') as f: header = struct.unpack('<II', f.read(8))
    if header != (n, d): raise RuntimeError(f'Unexpected header {header}')
    return path, rows, d


def normalize(block):
    block = np.array(block, dtype=np.float32, copy=True)
    if not np.isfinite(block).all(): raise ValueError('Non-finite source embedding')
    norms = np.linalg.norm(block, axis=1, keepdims=True)
    if (norms == 0).any(): raise ValueError('Zero source embedding; require explicit handling')
    block /= norms
    block[block == 0] = 0  # canonicalize signed zero for exact duplicate checks
    return block


def prepare(ds, nbase=1000000, nq=10000, rows=1030000):
    folder, out = CACHE / ds, OUT / ds
    done = folder / 'SPLIT.json'
    if done.exists():
        info = json.loads(done.read_text())
        for name, expected in info['file_sha256'].items():
            if file_hash(folder / name) != expected: raise RuntimeError(f'Changed split: {name}')
        print(ds, 'verified existing split', flush=True); return
    path, rows, d = download(ds, rows)
    raw = np.memmap(path, '<f4', mode='r', offset=8, shape=(rows, d))
    permutation = np.random.default_rng(100).permutation(rows)
    base_ids = permutation[:nbase]
    base = np.lib.format.open_memmap(folder / 'base.npy', mode='w+', dtype='float32', shape=(nbase, d))
    seen = set()
    for st in range(0, nbase, 8192):
        block = normalize(raw[base_ids[st:st+8192]])
        base[st:st+len(block)] = block
        seen.update(hashlib.sha256(row.tobytes()).digest() for row in block)
    base.flush(); del base
    duplicate_base_rows = nbase - len(seen)
    query, query_ids, excluded = [], [], 0
    for source_id in permutation[nbase:]:
        row = normalize(raw[source_id:source_id+1])[0]
        key = hashlib.sha256(row.tobytes()).digest()
        if key in seen: excluded += 1; continue
        seen.add(key); query.append(row); query_ids.append(int(source_id))
        if len(query) == 2*nq: break
    if len(query) != 2*nq: raise RuntimeError('Insufficient disjoint queries; extend prefix explicitly')
    q = np.stack(query); qi = np.array(query_ids, np.int64)
    np.save(folder / 'validation.npy', q[:nq]); np.save(folder / 'test.npy', q[nq:])
    np.savez(folder / 'source_ids.npz', base=base_ids, validation=qi[:nq], test=qi[nq:])
    assert len(np.unique(np.r_[base_ids, qi])) == nbase + 2*nq
    info = dict(dataset=ds, source_url=SOURCES[ds][0], source_shape=list(SOURCES[ds][1:]),
                source_prefix_rows=rows, source_sha256=file_hash(path), base_rows=nbase,
                validation_rows=nq, test_rows=nq, dimension=d, split_seed=100,
                sampling='random split within downloaded source prefix, not entire source corpus',
                normalization='FP32 L2; exact normalized-byte SHA256 across-split duplicate exclusion',
                excluded_query_duplicates=excluded, duplicate_rows_within_base_preserved=duplicate_base_rows,
                source_ids_disjoint=True, exact_normalized_vectors_disjoint=True,
                file_sha256={name:file_hash(folder/name) for name in
                    ['base.npy','validation.npy','test.npy','source_ids.npz']})
    write_json(done, info); write_json(out / 'DATA_MANIFEST.json', info)
    print(ds, 'data prepared', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--dataset', choices=list(SOURCES)+['all'], default='all')
    a = p.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    guard = (CACHE / 'download.lock').open('a')
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for ds in SOURCES if a.dataset == 'all' else [a.dataset]: prepare(ds)
