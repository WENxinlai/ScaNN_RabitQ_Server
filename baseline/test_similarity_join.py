"""CPU checks for experiment semantics; GPU correctness is tested by smoke runs."""
import unittest
import numpy as np
from benchmark_similarity_join import normalize, validate_graph, evaluate, fingerprint


class SelfJoinChecks(unittest.TestCase):
    def test_valid_directed_graph_and_invalid_edges(self):
        valid = np.array([[1, 2], [2, 0], [0, 1]], dtype=np.int32)
        self.assertEqual(validate_graph(valid, 3, 2)['edges'], 6)
        for replacement in [0, 2, -1, 3]:
            broken = valid.copy()
            broken[0, 0] = replacement  # self, duplicate, negative, out of range
            with self.assertRaises(ValueError):
                validate_graph(broken, 3, 2)

    def test_query_ids_are_used_instead_of_sample_row_positions(self):
        data = normalize(np.array([[1., 0], [1, .1], [0, 1], [.1, 1]], dtype=np.float32))
        graph = np.array([[1], [0], [3], [2]], dtype=np.int32)
        gt = dict(query_ids=np.array([1, 3]), neighbors=np.array([[0], [2]]),
                  scores=np.array([[np.dot(data[1], data[0])], [np.dot(data[3], data[2])]]))
        self.assertEqual(evaluate(graph, data, gt, 1)['recall_at_k'], 1.0)
        graph[3, 0] = 0
        self.assertEqual(evaluate(graph, data, gt, 1)['recall_at_k'], .5)

    def test_distinct_ids_with_equal_vectors_are_not_self_edges(self):
        x = np.array([[1., 0], [1., 0], [1., 0]], dtype=np.float32)
        graph = np.array([[2], [0], [1]])
        validate_graph(graph, 3, 1)
        gt = dict(query_ids=np.array([0]), neighbors=np.array([[1]]), scores=np.array([[1.]]))
        result = evaluate(graph, x, gt, 1)
        self.assertEqual(result['recall_at_k'], 0.)
        self.assertEqual(result['distance_recall_at_k'], 1.)

    def test_zero_vectors_rejected_and_normalization_reproducible(self):
        with self.assertRaises(ValueError):
            normalize(np.array([[0., 0]], dtype=np.float32))
        x = np.array([[3., 4.], [0., 5.]], dtype=np.float32)
        y = normalize(x)
        np.testing.assert_allclose(np.linalg.norm(y, axis=1), 1.)
        self.assertEqual(fingerprint(y), fingerprint(normalize(x.copy())))


if __name__ == '__main__':
    unittest.main()
