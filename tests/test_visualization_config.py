import random
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from uav_foundation_isaaclab.airframes.sampling import sample_airframe


class AirframeUsdVisualTests(unittest.TestCase):
    def test_generated_visual_geometry_is_renderable(self) -> None:
        try:
            from pxr import Usd, UsdGeom
        except ImportError:
            self.skipTest("pxr not available; skipping USD visual purpose test.")
        from uav_foundation_isaaclab.airframes.usd import build_airframe_usd

        sample = sample_airframe(random.Random(0), 0)
        with tempfile.TemporaryDirectory() as tmp:
            usd_path = Path(tmp) / f"{sample.variant_id}.usd"
            build_airframe_usd(sample, usd_path)
            stage = Usd.Stage.Open(str(usd_path))
            self.assertIsNotNone(stage)

            visual_paths = ["/World/uav/body"]
            visual_paths.extend(f"/World/uav/arm{i}" for i in range(4))
            visual_paths.extend(f"/World/uav/prop{i}" for i in range(4))

            for prim_path in visual_paths:
                prim = stage.GetPrimAtPath(prim_path)
                self.assertTrue(prim.IsValid(), prim_path)
                purpose = UsdGeom.Imageable(prim).GetPurposeAttr().Get()
                self.assertNotEqual(purpose, UsdGeom.Tokens.guide, prim_path)


class TeacherEnvVisualizationCfgTests(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("UAV_ISAACLAB_RUN_APP_TESTS") == "1",
        "set UAV_ISAACLAB_RUN_APP_TESTS=1 and run this test in isolation to start Isaac Sim",
    )
    def test_teacher_env_cfg_has_viewer_references_lighting_and_render_interval(self) -> None:
        if any(name == "pxr" or name.startswith("pxr.") for name in sys.modules):
            self.skipTest("pxr was imported before SimulationApp; run this AppLauncher test in isolation.")
        try:
            from isaaclab.app import AppLauncher
        except ImportError:
            self.skipTest("isaaclab not available; skipping teacher env visualization cfg test.")

        app_launcher = AppLauncher(headless=True)
        simulation_app = app_launcher.app
        try:
            from uav_foundation_isaaclab.airframes.spec import AirframeSpec
            from uav_foundation_isaaclab.airframes.usd import build_airframe_usd
            from uav_foundation_isaaclab.envs.teacher.env_cfg import build_teacher_env_cfg
            from isaaclab.assets import AssetBaseCfg
            from isaaclab.terrains import TerrainImporterCfg

            sample = sample_airframe(random.Random(0), 0)
            with tempfile.TemporaryDirectory() as tmp:
                usd_path = Path(tmp) / f"{sample.variant_id}.usd"
                build_airframe_usd(sample, usd_path)
                cfg = build_teacher_env_cfg(
                    AirframeSpec.from_usd(usd_path),
                    num_envs=4,
                    device="cuda:0",
                    decimation=10,
                )

            self.assertEqual(cfg.sim.render_interval, cfg.decimation)
            self.assertEqual(cfg.viewer.origin_type, "world")
            self.assertIsNone(cfg.viewer.asset_name)
            self.assertEqual(cfg.viewer.lookat, (0.0, 0.0, 0.8))
            self.assertGreater(cfg.viewer.eye[2], 0.0)
            self.assertIsInstance(cfg.scene.terrain, TerrainImporterCfg)
            self.assertEqual(cfg.scene.terrain.terrain_type, "plane")
            self.assertIsInstance(cfg.scene.dome_light, AssetBaseCfg)
            self.assertIsInstance(cfg.scene.key_light, AssetBaseCfg)
            self.assertEqual(cfg.scene.dome_light.spawn.prim_type, "DomeLight")
            self.assertEqual(cfg.scene.key_light.spawn.prim_type, "DistantLight")
            self.assertGreater(cfg.scene.dome_light.spawn.intensity, 0.0)
            self.assertGreater(cfg.scene.key_light.spawn.intensity, 0.0)
        finally:
            simulation_app.close()


class TeacherCliVisualizationTests(unittest.TestCase):
    def test_rendering_mode_is_not_a_user_facing_cli_argument(self) -> None:
        from uav_foundation_isaaclab.cli.train_teacher import parse_args

        with mock.patch(
            "sys.argv",
            [
                "train_teacher",
                "--usd-path",
                "artifacts/airframes/smoke/teacher_uav_random_0000.usd",
            ],
        ):
            args = parse_args()

        self.assertFalse(hasattr(args, "rendering_mode"))


if __name__ == "__main__":
    unittest.main()
