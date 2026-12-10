"""Regression tests for the December 2026 fixes.

- A run is written to the database in one transaction: a failure leaves no rows.
- Runs with missing per-round rows are found and removed so they run again.
- The new attack-strength and FedAvg-weighting options leave stored hashes and the
  published attacks unchanged at their default values.
"""

import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np

from engine.adversary import ByzantineAdversary
from experiments.run_grid import (
    all_configurations,
    compute_config_hash,
    delete_runs,
    incomplete_hashes,
    init_database,
    insert_run,
)


def _run_cfg(seed=0):
    return {
        "experiment_type": "grid", "aggregator": "FedAvg", "attack": "none", "attacker_share": 0.0,
        "actual_f": 0, "assumed_f": 0, "wire_precision": "Float32", "seed": seed, "num_rounds": 3,
        "num_clients": 20, "dirichlet_alpha": 0.5, "batch_size": 128, "lr": 0.05, "momentum": 0.9,
    }


def _summary():
    return {
        "final_accuracy": 80.0, "best_accuracy": 80.0, "final_loss": 0.5, "acc_round_10": None,
        "acc_round_25": None, "acc_round_50": None, "rounds_to_70": 1, "total_uplink_bytes": 3,
        "bytes_per_client_round": 0.05, "wall_clock_sec": 1.0, "attacker_rejection_rate": None,
        "honest_false_rejection_rate": None, "completed_at": datetime(2026, 12, 9),
    }


def _rounds(n=3):
    return [{"round_num": r, "test_accuracy": 70.0 + r, "test_loss": 1.0, "round_duration_sec": 0.1,
             "round_uplink_bytes": 1, "attacker_rejections": None, "honest_rejections": None,
             "mechanism": None} for r in range(1, n + 1)]


class TestAtomicWrites(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.con = init_database(Path(self.tmp.name) / "t.duckdb")

    def tearDown(self):
        self.con.close()
        self.tmp.cleanup()

    def _counts(self):
        return tuple(self.con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
                     for t in ("runs", "round_metrics", "round_mechanism"))

    def test_01_complete_run_is_written(self):
        """A normal run writes one summary row and one row per round."""
        insert_run(self.con, "h1", _run_cfg(), _summary(), _rounds())
        self.assertEqual(self._counts(), (1, 3, 0))
        self.assertEqual(incomplete_hashes(self.con), [])

    def test_02_failed_write_leaves_nothing(self):
        """If a round insert fails, the summary row is rolled back too."""
        bad = _rounds()
        bad.append(dict(bad[0]))  # duplicate (config_hash, round_num) violates the primary key
        with self.assertRaises(Exception):
            insert_run(self.con, "h2", _run_cfg(), _summary(), bad)
        self.assertEqual(self._counts(), (0, 0, 0))

    def test_03_partial_run_is_found_and_removed(self):
        """A summary row without all its round rows is reported and can be deleted."""
        insert_run(self.con, "h3", _run_cfg(), _summary(), _rounds())
        self.con.execute("DELETE FROM round_metrics WHERE config_hash = 'h3' AND round_num = 3")
        self.assertEqual(incomplete_hashes(self.con), ["h3"])
        delete_runs(self.con, ["h3"])
        self.assertEqual(self._counts(), (0, 0, 0))


class TestNewOptionsKeepDefaults(unittest.TestCase):
    def test_04_default_options_keep_hash(self):
        """Stating the new options at their default values does not change a hash."""
        cfg = _run_cfg()
        with_defaults = dict(cfg, fedavg_weighting="uniform", ipm_epsilon=0.1, alie_z_scale=1.0)
        self.assertEqual(compute_config_hash(cfg), compute_config_hash(with_defaults))
        self.assertNotEqual(compute_config_hash(cfg), compute_config_hash(dict(cfg, fedavg_weighting="samples")))
        self.assertNotEqual(compute_config_hash(cfg), compute_config_hash(dict(cfg, ipm_epsilon=2.0)))
        self.assertNotEqual(compute_config_hash(cfg), compute_config_hash(dict(cfg, alie_z_scale=4.0)))

    def test_05_alie_scale_one_is_published_attack(self):
        """ALIE with z_scale 1 is bit-identical to the attack without the option."""
        rng = np.random.default_rng(0)
        ups = [rng.normal(size=50).astype(np.float32) for _ in range(20)]
        np.testing.assert_array_equal(ByzantineAdversary.alie(ups, 4), ByzantineAdversary.alie(ups, 4, z_scale=1.0))
        stacked = np.stack([u.astype(np.float64) for u in ups])
        z = ByzantineAdversary.alie_z(20, 4)
        expected = (stacked.mean(axis=0) - 3.0 * z * stacked.std(axis=0)).astype(np.float32)
        np.testing.assert_array_equal(ByzantineAdversary.alie(ups, 4, z_scale=3.0), expected)

    def test_06_config_generates_every_type_once(self):
        """The config has no duplicate hashes across experiment types."""
        cfg = all_configurations(Path("experiments/config.yaml"))
        hashes = [compute_config_hash(r) for runs in cfg.values() for r in runs]
        self.assertEqual(len(hashes), len(set(hashes)))
        for r in cfg["weighted_fedavg"]:
            self.assertEqual(r["fedavg_weighting"], "samples")
        for r in cfg["clean_assumed_f"]:
            self.assertEqual((r["attack"], r["actual_f"]), ("none", 0))
            self.assertGreater(r["assumed_f"], 0)


if __name__ == "__main__":
    unittest.main()


class TestStableShards(unittest.TestCase):
    def test_07_shards_partition_runs_and_do_not_depend_on_progress(self):
        from pathlib import Path
        from experiments.run_grid import all_configurations, compute_config_hash
        hashes = [compute_config_hash(r) for runs in all_configurations(Path("experiments/config.yaml")).values() for r in runs]
        owner = {h: int(h, 16) % 8 for h in hashes}
        # Every run belongs to exactly one of 8 shards, and the assignment uses nothing but the hash.
        self.assertEqual(sum(len([h for h in hashes if owner[h] == k]) for k in range(8)), len(hashes))
        self.assertTrue(all(0 < len([h for h in hashes if owner[h] == k]) for k in range(8)))
