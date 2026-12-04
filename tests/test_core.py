"""Small synthetic checks that do not need sensor recordings."""

import importlib.util
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "sync_camera_radar_lidar_2hz.py"
SPEC = importlib.util.spec_from_file_location("sensor_sync", SCRIPT)
assert SPEC and SPEC.loader
sync = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sync)


class TimestampAndGridTests(unittest.TestCase):
    def test_epoch_units(self):
        self.assertEqual(sync.infer_epoch_unit_and_to_ns(1_756_720_145_466_000_000), ("ns", 1_756_720_145_466_000_000))
        self.assertEqual(sync.infer_epoch_unit_and_to_ns(1_756_720_145_466), ("ms", 1_756_720_145_466_000_000))
        self.assertEqual(sync.parse_decimal_epoch_to_ns("1756720145.466"), 1_756_720_145_466_000_000)

    def test_camera_mapping_skips_frames_without_sei(self):
        frames = [
            {"ordinal": i, "pts_ms": i * 40.0, "has_user_data_sei": i not in {3, 8}}
            for i in range(12)
        ]
        expected = [i for i in range(12) if i not in {3, 8}]
        timestamps = [1_756_720_145_000_000_000 + i * 40_000_000 for i in expected]
        mapped, audit = sync.align_camera_timestamps_to_video(timestamps, frames)
        self.assertEqual(mapped, expected)
        self.assertEqual(audit["method"], "ffprobe_side_data_exact")

    def test_deterministic_500_ms_grid(self):
        start = 1_756_720_145_123_000_000
        end = start + 1_300_000_000
        audit = {"old_manifest": {"valid": False, "reason": "test"}}
        model = {"overlap": {"start_timestamp_ns": start, "end_timestamp_ns": end}}
        targets, grid, _ = sync.build_targets(audit, model, 500_000_000, None)
        self.assertEqual([x["target_index"] for x in targets], list(range(len(targets))))
        self.assertTrue(all(x["target_ns"] == grid["t0_ns"] + x["target_index"] * 500_000_000 for x in targets))
        self.assertEqual(grid["t0_ns"] % 500_000_000, 0)

    def test_radar_centered_clock_fit(self):
        origin = 1_756_720_145_000_000_000
        lidar = [origin + i * 100_000_000 for i in range(300)]
        radar = [origin + round((value - origin - 7_000_000) / 1.000012) for value in lidar]
        model = sync.robust_fit_radar_model(radar, lidar, 7_000_000, 100_000_000, 100_000_000)
        self.assertAlmostEqual(model["drift_ppm"], 12.0, places=3)
        self.assertGreater(model["final_mutual_pair_count"], 250)


if __name__ == "__main__":
    unittest.main()

