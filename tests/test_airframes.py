import random
import unittest
from pathlib import Path
import tempfile

from uav_foundation_isaaclab.airframes.sampling import sample_airframe, validate_airframe_sample


class SamplingSmokeTests(unittest.TestCase):
    def test_sample_is_self_consistent(self) -> None:
        rng = random.Random(0)
        for index in range(8):
            sample = sample_airframe(rng, index)
            validate_airframe_sample(sample)
            self.assertGreater(sample.mass_kg, 0.0)
            self.assertGreater(sample.arm_length_m, 0.0)
            self.assertEqual(sample.ctrl_range, (0.0, 1.0))


class UsdRoundtripTests(unittest.TestCase):
    def test_usd_writes_and_reloads(self) -> None:
        try:
            from pxr import Usd  # noqa: F401
        except ImportError:
            self.skipTest("pxr not available; skipping USD roundtrip test.")
        from uav_foundation_isaaclab.airframes.usd import build_airframe_usd
        from uav_foundation_isaaclab.airframes.spec import AirframeSpec

        rng = random.Random(0)
        sample = sample_airframe(rng, 0)
        with tempfile.TemporaryDirectory() as tmp:
            usd_path = Path(tmp) / f"{sample.variant_id}.usd"
            build_airframe_usd(sample, usd_path)
            self.assertTrue(usd_path.exists())
            spec = AirframeSpec.from_usd(usd_path)
            self.assertEqual(spec.variant_id, sample.variant_id)
            self.assertAlmostEqual(spec.mass_kg, sample.mass_kg, places=6)
            self.assertAlmostEqual(spec.arm_length_m, sample.arm_length_m, places=6)
            self.assertEqual(tuple(spec.ctrl_range), tuple(sample.ctrl_range))


if __name__ == "__main__":
    unittest.main()
