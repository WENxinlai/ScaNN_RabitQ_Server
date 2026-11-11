"""Instance-local SemHash ablation: skip record exact matching, nothing else.

The installed SemHash method bytecode is reused with a private globals mapping.
Only remove_exact_duplicates is substituted; package files and globals remain
unchanged. Applicable here because S:i and Q:i records are disjoint by design.
"""
import inspect
import types
import time

from baseline.dedup_extensions.retest_adapters import DegreeSemHashRunner
from baseline.incremental_dedup.common import sha_file


def passthrough_records(records, columns, reference_records=None):
    return records, []


class SkipExactSemHashRunner(DegreeSemHashRunner):
    def __init__(self, base, connectivity):
        super().__init__(base, connectivity)
        start = time.perf_counter()
        self.original_method = self.instance.deduplicate
        original = self.original_method.__func__
        assert 'remove_exact_duplicates' in original.__code__.co_names
        self.original_exact_function = original.__globals__['remove_exact_duplicates']
        private_globals = dict(original.__globals__)
        private_globals['remove_exact_duplicates'] = passthrough_records
        modified = types.FunctionType(original.__code__, private_globals,
                                      original.__name__, original.__defaults__, original.__closure__)
        modified.__kwdefaults__ = original.__kwdefaults__
        self.skip_method = types.MethodType(modified, self.instance)
        self.instance.deduplicate = self.skip_method
        self.preparation['variant'] = 'SemHash (skip record exact matching)'
        self.preparation['method_source_path'] = inspect.getsourcefile(original)
        self.preparation['method_source_sha256'] = sha_file(inspect.getsourcefile(original))
        self.preparation['same_native_method_bytecode'] = modified.__code__ is original.__code__
        self.assert_original_unchanged()
        self.preparation['adapter_static_s'] = time.perf_counter() - start
        self.preparation['build_s'] += self.preparation['adapter_static_s']

    def assert_original_unchanged(self):
        assert self.original_method.__func__.__globals__['remove_exact_duplicates'] is self.original_exact_function
        assert sha_file(self.preparation['method_source_path']) == self.preparation['method_source_sha256']

    def query_original(self, query, expansion_search, tau):
        self.instance.deduplicate = self.original_method
        try:
            return super().query(query, expansion_search, tau)
        finally:
            self.instance.deduplicate = self.skip_method


def validate_equivalence(flags, diag, original_flags, original_diag):
    import numpy as np
    assert np.array_equal(flags, original_flags), 'Deletion flags differ from original on same graph'
    assert np.array_equal(diag['witness'], original_diag['witness']), 'Witness IDs differ'
    assert np.array_equal(diag['scores'], original_diag['scores']), 'Exact rescores differ'
    return dict(same_graph_original_flags_equal=True, witness_ids_equal=True, exact_scores_equal=True)
