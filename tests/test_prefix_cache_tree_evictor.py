import contextlib
import io
import json
import os
import tempfile
import unittest
from prefix_cache_tree_evictor import (
    PrefixCacheError,
    PrefixCacheTree,
    TenantPolicy,
)
from prefix_cache_tree_evictor.cli import main


class TestPrefixCacheTreeEvictor(unittest.TestCase):
    def test_edge_splitting_and_longest_prefix_match(self):
        tree = PrefixCacheTree(capacity_blocks=64, block_size=4)
        tree.insert([10, 20, 30, 40, 50, 60], tenant_id="t1", timestamp=1.0)
        tree.insert([10, 20, 30, 99, 88], tenant_id="t2", timestamp=2.0)

        res = tree.match_prefix([10, 20, 30, 40, 50, 77])
        self.assertEqual(res.matched_tokens, 5)
        self.assertGreater(res.hit_ratio, 0.8)
        self.assertEqual(len(res.node_path), 3)  # root -> [10,20,30] -> [40,50,60]

    def test_cost_and_tenant_pin_prioritizes_cheap_unpinned_leaf(self):
        tree = PrefixCacheTree(capacity_blocks=64, block_size=8)
        tree.set_tenant_policy(TenantPolicy("vip", pin_weight=10.0))
        tree.insert(list(range(1, 33)), tenant_id="vip", timestamp=5.0)
        cheap_leaf = tree.insert([900, 901, 902, 903], tenant_id="free", timestamp=1.0)

        plan = tree.plan_eviction(required_blocks=1, now=10.0)
        self.assertTrue(plan.satisfied)
        self.assertEqual(plan.evicted_node_ids, (cheap_leaf.node_id,))

    def test_pinned_and_active_ref_nodes_are_not_evicted(self):
        tree = PrefixCacheTree(capacity_blocks=16, block_size=8)
        pinned = tree.insert(list(range(1, 17)), tenant_id="sys", timestamp=1.0, pin=True)
        active = tree.insert(list(range(100, 116)), tenant_id="user", timestamp=1.0)
        tree.acquire_prefix(active.node_id)

        plan = tree.plan_eviction(required_blocks=2, now=100.0)
        self.assertFalse(plan.satisfied)
        self.assertEqual(plan.evicted_node_ids, ())
        self.assertEqual(pinned.pinned, True)

        tree.release_prefix(active.node_id)
        plan2 = tree.plan_eviction(required_blocks=2, now=100.0)
        self.assertTrue(plan2.satisfied)
        self.assertEqual(plan2.evicted_node_ids, (active.node_id,))

    def test_eviction_compacts_single_child_edges(self):
        tree = PrefixCacheTree(capacity_blocks=32, block_size=4)
        tree.insert([1, 2, 3, 4, 5, 6], tenant_id="a", timestamp=1.0)
        tree.insert([1, 2, 3, 9, 10], tenant_id="b", timestamp=2.0)
        nodes_before = tree.node_count
        plan = tree.evict(target_blocks=1, now=5.0, commit=True)
        self.assertTrue(plan.satisfied)
        self.assertLess(tree.node_count, nodes_before)
        self.assertEqual(tree.match_prefix([1, 2, 3, 4, 5, 6]).matched_tokens, 6)

    def test_simulate_trace_and_validation_errors(self):
        with self.assertRaises(PrefixCacheError):
            PrefixCacheTree(capacity_blocks=0)
        with self.assertRaises(PrefixCacheError):
            TenantPolicy("", pin_weight=1.0)

        tree = PrefixCacheTree(capacity_blocks=8, block_size=8)
        stats = tree.simulate_trace([
            (list(range(1, 17)), "sys", 1.0),
            (list(range(1, 20)), "sys", 2.0),
            (list(range(1, 22)), "sys", 3.0),
        ])
        self.assertEqual(stats.total_requests, 3)
        self.assertGreater(stats.token_hit_rate, 0.5)

    def test_cli_demo_and_file_mode(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main([])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertIn("evictionPlan", data)

        payload = {
            "capacity_blocks": 10,
            "block_size": 8,
            "policies": [{"tenant_id": "core", "pin_weight": 3.0}],
            "requests": [
                {"tokens": [1, 2, 3, 4, 5, 6, 7, 8], "tenant_id": "core", "timestamp": 1},
                {"tokens": [1, 2, 3, 4, 9, 10], "tenant_id": "guest", "timestamp": 2},
            ],
            "target_free_blocks": 1,
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
            json.dump(payload, fh)
            path = fh.name
        try:
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = main(["--input", path])
            self.assertEqual(rc2, 0)
            out2 = json.loads(buf2.getvalue())
            self.assertEqual(out2["simulation"]["totalRequests"], 2)
        finally:
            os.remove(path)
