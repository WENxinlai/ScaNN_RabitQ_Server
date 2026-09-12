"""Small GPU checks for the cuVS output adapter, independent of ANN accuracy."""
from argparse import Namespace
import numpy as np
from benchmark_similarity_join import CuvsBackend


def main():
    backend = CuvsBackend(np.eye(5, dtype=np.float32), Namespace())
    cp = backend.cp
    # Self is not always the first candidate. Preserve distinct IDs, reject
    # out-of-range/sentinel IDs, deduplicate, and break distance ties by ID.
    ids = cp.asarray([[1, 0, 1, 2, -1], [2, 0, 3, 4, 1], [2, 5, -1, 4, 4]], dtype=cp.int64)
    distances = cp.asarray([[.1, 0, .11, .2, .001], [.1, .1, .3, .4, 0],
                            [0, -.1, -.2, .4, .3]], dtype=cp.float32)
    output = cp.empty((3, 2), dtype=cp.int32)
    backend.finalize((1,), (128,), (ids, distances, output, np.int32(3), np.int32(5),
                                  np.int32(0), np.int32(5), np.int32(2)))
    np.testing.assert_array_equal(cp.asnumpy(output), [[1, 2], [0, 2], [4, -1]])
    print('GPU self-removal, duplicate removal, invalid IDs, ties and insufficient-candidate checks passed.')


if __name__ == '__main__':
    main()
