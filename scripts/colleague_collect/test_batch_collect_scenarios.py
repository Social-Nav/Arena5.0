"""Regression checks for route-aware collection; run in the Arena environment."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from batch_collect_scenarios import BatchCollector, EpisodeResult, GoalStatus


class CollectionTests(unittest.TestCase):
    def collector(self):
        c = BatchCollector.__new__(BatchCollector)
        c.args = SimpleNamespace(reset_service_timeout=1, reset_timeout=1,
                                 nav_timeout=1, save_timeout=1,
                                 episode_base=0, episode_data_dir=None)
        c.goal_epoch = Mock()
        c.task_reset_count = 0
        c.episode_saved_count = 0
        c.episode_saved_at = None
        c.last_route_status = None
        c.last_nav_status = None
        c.nav_started_at = None
        c.nav_terminal_at = None
        c.seen_running_after_reset = False
        c._waiting_for_reset = False
        c._route_epoch_active = False
        c.set_scenario = Mock()
        c.reset_task = lambda: c._on_task_reset(SimpleNamespace(data=1))
        return c

    def test_old_route_ignored_until_new_reset(self):
        c = self.collector()
        c._waiting_for_reset = True
        c._on_route_status(SimpleNamespace(data=GoalStatus.STATUS_CANCELED))
        self.assertIsNone(c.last_route_status)
        c._on_task_reset(SimpleNamespace(data=0))
        self.assertFalse(c._route_epoch_active)
        c._on_task_reset(SimpleNamespace(data=1))
        c._on_route_status(SimpleNamespace(data=GoalStatus.STATUS_ABORTED))
        self.assertEqual(c.last_route_status, GoalStatus.STATUS_ABORTED)

    def test_yielding_action_terminal_is_not_route_terminal(self):
        c = self.collector()
        c._route_epoch_active = True
        c.seen_running_after_reset = True
        for status in (GoalStatus.STATUS_CANCELED, GoalStatus.STATUS_SUCCEEDED):
            c.goal_epoch.observe.return_value = SimpleNamespace(status=status)
            c._on_nav_status(SimpleNamespace(status_list=[]))
            self.assertIsNone(c.last_route_status)
            self.assertIsNone(c.nav_terminal_at)

    def simulate(self, route_status, saved=True):
        c = self.collector()
        labels = []

        def spin(predicate, timeout_s, label):
            labels.append(label)
            if label.startswith("waiting for route"):
                c._on_route_status(SimpleNamespace(data=route_status))
            elif label.startswith("waiting for /data_logger") and saved:
                c._on_episode_saved(None)
            return predicate()

        c.spin_until = spin
        return c.collect_one("entering_room_001", 1), labels

    def test_success_waits_for_durable_save(self):
        result, labels = self.simulate(GoalStatus.STATUS_SUCCEEDED)
        self.assertTrue(result.ok)
        self.assertTrue(any("episode_saved" in label for label in labels))

    def test_success_without_save_is_not_complete(self):
        result, _ = self.simulate(GoalStatus.STATUS_SUCCEEDED, saved=False)
        self.assertFalse(result.ok)

    def test_route_failure_does_not_wait_for_save(self):
        for status in (GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_CANCELED):
            result, labels = self.simulate(status)
            self.assertFalse(result.ok)
            self.assertFalse(any("episode_saved" in label for label in labels))

    def test_episode_map_uses_actual_disk_index(self):
        c = self.collector()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "episode_000008.json").write_text("{}")
            (root / "episode_000000.json").write_text("{}")
            c.args.episode_data_dir = directory
            c._episode_indices_before = {0}
            c.episode_map_file = root / "map.tsv"
            c._record_episode_map("entering_room_001", EpisodeResult(4, True))
            self.assertEqual(c.episode_map_file.read_text(), "entering_room_001\t8\n")

    def test_episode_map_rejects_stale_or_ambiguous_files(self):
        c = self.collector()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            c.args.episode_data_dir = directory
            c.episode_map_file = root / "map.tsv"
            (root / "episode_000008.json").write_text("{}")
            c._episode_indices_before = {8}
            with self.assertRaises(RuntimeError):
                c._record_episode_map("default", EpisodeResult(4, True))
            (root / "episode_000009.json").write_text("{}")
            (root / "episode_000010.json").write_text("{}")
            with self.assertRaises(RuntimeError):
                c._record_episode_map("default", EpisodeResult(4, True))
            self.assertFalse(c.episode_map_file.exists())


if __name__ == "__main__":
    unittest.main()
