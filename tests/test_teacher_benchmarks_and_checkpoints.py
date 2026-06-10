import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch

from uav_foundation_isaaclab.envs.task import TeacherTaskConfig


class TeacherInitialStateSamplingTests(unittest.TestCase):
    def test_quat_apply_rotates_body_vectors_to_world_frame(self) -> None:
        from uav_foundation_isaaclab.envs.teacher.dynamics import quat_apply

        half = 2.0 ** -0.5
        quat_z_90 = torch.tensor([[half, 0.0, 0.0, half]], dtype=torch.float32)
        body_x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)

        torch.testing.assert_close(
            quat_apply(quat_z_90, body_x),
            torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32),
            atol=1.0e-6,
            rtol=1.0e-6,
        )


class TeacherRotorDynamicsTests(unittest.TestCase):
    def test_body_wrench_from_rotor_thrusts_matches_perf_general_formula(self) -> None:
        from uav_foundation_isaaclab.envs.teacher.dynamics import body_wrench_from_rotor_thrusts

        rotor_positions = torch.tensor(
            [
                [0.20, 0.30, 0.0],
                [-0.25, 0.35, 0.0],
                [-0.15, -0.40, 0.0],
                [0.33, -0.22, 0.0],
            ],
            dtype=torch.float32,
        )
        torque_coeffs = torch.tensor([0.010, -0.011, 0.013, -0.017], dtype=torch.float32)
        thrusts = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)

        force_b, torque_b = body_wrench_from_rotor_thrusts(
            rotor_positions_b=rotor_positions,
            torque_coeffs=torque_coeffs,
            thrusts=thrusts,
        )

        expected_force_b = torch.tensor([[0.0, 0.0, 10.0]], dtype=torch.float32)
        expected_torque_b = torch.stack(
            [
                (thrusts * rotor_positions[:, 1]).sum(dim=-1),
                -(thrusts * rotor_positions[:, 0]).sum(dim=-1),
                (thrusts * torque_coeffs).sum(dim=-1),
            ],
            dim=-1,
        )
        torch.testing.assert_close(force_b, expected_force_b)
        torch.testing.assert_close(torque_b, expected_torque_b)


class TeacherBenchmarkReferenceTests(unittest.TestCase):
    def test_all_teacher_benchmark_references_have_expected_shapes(self) -> None:
        from uav_foundation_isaaclab.envs.teacher.benchmarks import (
            BENCHMARK_TASK_NAMES,
            build_benchmark_reference,
        )

        cfg = TeacherTaskConfig()
        self.assertEqual(BENCHMARK_TASK_NAMES, ("circle", "figure8", "star", "waypoint_hover"))
        for task_name in BENCHMARK_TASK_NAMES:
            reference = build_benchmark_reference(
                task_name,
                target_pos=cfg.target_pos,
                control_dt=cfg.control_dt,
                device=torch.device("cpu"),
                config=cfg,
            )
            self.assertEqual(reference.task_name, task_name)
            self.assertGreater(reference.total_steps, 0)
            self.assertEqual(reference.p_ref.shape, (reference.total_steps, 3))
            self.assertEqual(reference.score_mask.shape, (reference.total_steps,))
            self.assertTrue(reference.score_mask.any().item())
            if reference.v_ref is not None:
                self.assertEqual(reference.v_ref.shape, (reference.total_steps, 3))

    def test_circle_reference_starts_on_positive_x_radius(self) -> None:
        from uav_foundation_isaaclab.envs.teacher.benchmarks import build_benchmark_reference

        cfg = TeacherTaskConfig()
        reference = build_benchmark_reference(
            "circle",
            target_pos=cfg.target_pos,
            control_dt=cfg.control_dt,
            device=torch.device("cpu"),
            config=cfg,
        )
        expected = torch.tensor(
            [
                cfg.target_pos[0] + cfg.benchmark_circle_radius_m,
                cfg.target_pos[1],
                cfg.target_pos[2],
            ],
            dtype=torch.float32,
        )
        torch.testing.assert_close(reference.p_ref[0], expected)


class TeacherEvalSelectionTests(unittest.TestCase):
    def test_best_eval_prefers_return_then_length_then_termination_then_step(self) -> None:
        from uav_foundation_isaaclab.training.teacher_eval import TeacherEvalMetrics, is_better_eval

        incumbent = TeacherEvalMetrics(
            variant_id="teacher_uav_random_0000",
            env_steps=100,
            task="both",
            num_episodes=4,
            returns_mean=40.0,
            returns_std=2.0,
            episode_length_mean=500.0,
            episode_length_std=0.0,
            share_terminated=0.0,
            reached_max_length_rate=1.0,
            accepted=False,
            accept_min_return=300.0,
            metric_name="returns_mean",
            metric_value=40.0,
        )
        higher_return = TeacherEvalMetrics(**{**asdict(incumbent), "returns_mean": 41.0, "metric_value": 41.0})
        longer_episode = TeacherEvalMetrics(**{**asdict(incumbent), "episode_length_mean": 550.0})
        higher_step = TeacherEvalMetrics(**{**asdict(incumbent), "env_steps": 200})
        more_termination = TeacherEvalMetrics(**{**asdict(incumbent), "share_terminated": 0.5})

        self.assertTrue(is_better_eval(higher_return, incumbent))
        self.assertTrue(is_better_eval(longer_episode, incumbent))
        self.assertTrue(is_better_eval(higher_step, incumbent))
        self.assertFalse(is_better_eval(more_termination, incumbent))

    def test_eval_metric_json_identifies_training_reward_eval(self) -> None:
        from uav_foundation_isaaclab.training.teacher_eval import TeacherEvalMetrics

        metrics = TeacherEvalMetrics(
            variant_id="teacher_uav_random_0000",
            env_steps=100,
            task="both",
            num_episodes=4,
            returns_mean=40.0,
            returns_std=2.0,
            episode_length_mean=500.0,
            episode_length_std=0.0,
            share_terminated=0.0,
            reached_max_length_rate=1.0,
            accepted=False,
            accept_min_return=300.0,
            metric_name="returns_mean",
            metric_value=40.0,
        )

        self.assertEqual(metrics.to_dict()["eval_kind"], "training_reward")


class TeacherBenchmarkEvalTests(unittest.TestCase):
    def test_single_task_eval_uses_reference_score_mask_for_tracking_error(self) -> None:
        from types import SimpleNamespace

        from uav_foundation_isaaclab.training.teacher import _evaluate_single_benchmark_task

        class _FakeCommandManager:
            def __init__(self, env):
                self._env = env
                self._term = SimpleNamespace(
                    benchmark_reference=SimpleNamespace(score_mask=torch.tensor([False, False, True, True]))
                )

            def get_command(self, name):
                del name
                return torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])

            def get_term(self, name):
                del name
                return self._term

        class _FakeEnv:
            num_envs = 1
            max_episode_length = 4

            def __init__(self) -> None:
                self.step_index = 0
                self.scene = {
                    "robot": SimpleNamespace(
                        data=SimpleNamespace(root_pos_w=torch.zeros(1, 3)),
                    )
                }
                self.command_manager = _FakeCommandManager(self)

            def reset(self, seed=None):
                del seed
                self.step_index = 0
                return {"actor": torch.zeros(1, 26)}, {}

            def step(self, action):
                del action
                error = 10.0 if self.step_index < 2 else 0.0
                self.scene["robot"].data.root_pos_w = torch.tensor([[error, 0.0, 0.0]])
                self.step_index += 1
                truncated = torch.tensor([self.step_index >= self.max_episode_length])
                return {"actor": torch.zeros(1, 26)}, torch.zeros(1), torch.tensor([False]), truncated, {}

        class _FakeAgent:
            device = torch.device("cpu")

            def select_action(self, obs, deterministic=False):
                del deterministic
                return torch.zeros(obs.shape[0], 4)

        metrics = _evaluate_single_benchmark_task(
            env=_FakeEnv(),
            agent=_FakeAgent(),
            task_name="circle",
            episodes=1,
            seed=0,
        )

        self.assertEqual(metrics["tracking_error_mean"], 0.0)

    def test_single_task_eval_falls_back_to_full_error_if_terminated_before_score_mask(self) -> None:
        from types import SimpleNamespace

        from uav_foundation_isaaclab.training.teacher import _evaluate_single_benchmark_task

        class _FakeCommandManager:
            def __init__(self):
                self._term = SimpleNamespace(
                    benchmark_reference=SimpleNamespace(score_mask=torch.tensor([False, False, True, True]))
                )

            def get_command(self, name):
                del name
                return torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])

            def get_term(self, name):
                del name
                return self._term

        class _FakeEnv:
            num_envs = 1
            max_episode_length = 4

            def __init__(self) -> None:
                self.step_index = 0
                self.scene = {
                    "robot": SimpleNamespace(
                        data=SimpleNamespace(root_pos_w=torch.zeros(1, 3)),
                    )
                }
                self.command_manager = _FakeCommandManager()

            def reset(self, seed=None):
                del seed
                self.step_index = 0
                return {"actor": torch.zeros(1, 26)}, {}

            def step(self, action):
                del action
                self.scene["robot"].data.root_pos_w = torch.tensor([[3.0, 0.0, 0.0]])
                self.step_index += 1
                terminated = torch.tensor([self.step_index >= 2])
                return {"actor": torch.zeros(1, 26)}, torch.zeros(1), terminated, torch.tensor([False]), {}

        class _FakeAgent:
            device = torch.device("cpu")

            def select_action(self, obs, deterministic=False):
                del deterministic
                return torch.zeros(obs.shape[0], 4)

        metrics = _evaluate_single_benchmark_task(
            env=_FakeEnv(),
            agent=_FakeAgent(),
            task_name="circle",
            episodes=1,
            seed=0,
        )

        self.assertEqual(metrics["tracking_error_mean"], 3.0)

    def test_single_task_eval_records_alive_episode_at_step_budget(self) -> None:
        from types import SimpleNamespace

        from uav_foundation_isaaclab.training.teacher import _evaluate_single_benchmark_task

        class _FakeCommandManager:
            def __init__(self):
                self._term = SimpleNamespace(
                    benchmark_reference=SimpleNamespace(score_mask=torch.tensor([True, True, True, True]))
                )

            def get_command(self, name):
                del name
                return torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])

            def get_term(self, name):
                del name
                return self._term

        class _FakeEnv:
            num_envs = 1
            max_episode_length = 100

            def __init__(self) -> None:
                self.step_index = 0
                self.scene = {
                    "robot": SimpleNamespace(
                        data=SimpleNamespace(root_pos_w=torch.ones(1, 3)),
                    )
                }
                self.command_manager = _FakeCommandManager()

            def reset(self, seed=None):
                del seed
                self.step_index = 0
                return {"actor": torch.zeros(1, 26)}, {}

            def step(self, action):
                del action
                self.step_index += 1
                return (
                    {"actor": torch.zeros(1, 26)},
                    torch.ones(1),
                    torch.tensor([False]),
                    torch.tensor([False]),
                    {},
                )

        class _FakeAgent:
            device = torch.device("cpu")

            def select_action(self, obs, deterministic=False):
                del deterministic
                return torch.zeros(obs.shape[0], 4)

        metrics = _evaluate_single_benchmark_task(
            env=_FakeEnv(),
            agent=_FakeAgent(),
            task_name="circle",
            episodes=1,
            seed=0,
            max_steps=3,
        )

        self.assertEqual(metrics["num_episodes"], 1)
        self.assertEqual(metrics["episode_length_mean"], 3.0)
        self.assertEqual(metrics["return_mean"], 3.0)
        self.assertEqual(metrics["share_terminated"], 0.0)


class TeacherTrainingTaskEvalTests(unittest.TestCase):
    def test_training_task_eval_accumulates_episode_returns_without_benchmark_switch(self) -> None:
        from types import SimpleNamespace

        from uav_foundation_isaaclab.training.teacher import evaluate_teacher_training_task_in_env

        class _FakeCommand:
            def __init__(self) -> None:
                self.task_config = TeacherTaskConfig(tracking_probability=0.25)
                self.benchmark_task_name = None
                self.set_benchmark_calls: list[str | None] = []

            def set_benchmark_task(self, task_name):
                self.set_benchmark_calls.append(task_name)
                self.benchmark_task_name = task_name

        class _FakeCommandManager:
            def __init__(self, command: _FakeCommand) -> None:
                self.command = command

            def get_term(self, name):
                del name
                return self.command

        class _FakeEnv:
            num_envs = 2
            max_episode_length = 3

            def __init__(self) -> None:
                self.command = _FakeCommand()
                self.command_manager = _FakeCommandManager(self.command)
                self.step_index = 0

            def reset(self, seed=None):
                del seed
                self.step_index = 0
                return {"actor": torch.zeros(self.num_envs, 26)}, {}

            def step(self, action):
                del action
                self.step_index += 1
                reward = torch.tensor([1.0, 2.0])
                truncated = torch.tensor([self.step_index >= self.max_episode_length] * self.num_envs)
                terminated = torch.zeros(self.num_envs, dtype=torch.bool)
                return {"actor": torch.zeros(self.num_envs, 26)}, reward, terminated, truncated, {}

        class _FakeActor:
            training = True

            def eval(self):
                self.training = False

            def train(self, mode=True):
                self.training = mode

        class _FakeAgent:
            device = torch.device("cpu")
            actor = _FakeActor()

            def select_action(self, obs, deterministic=False):
                self.last_deterministic = deterministic
                return torch.zeros(obs.shape[0], 4)

        env = _FakeEnv()
        agent = _FakeAgent()
        metrics = evaluate_teacher_training_task_in_env(
            agent=agent,
            variant_id="teacher_uav_random_0000",
            env=env,
            task_config=TeacherTaskConfig(),
            eval_task="tracking",
            eval_episodes=2,
            env_steps=123,
            accept_min_return=8.0,
            seed=0,
        )

        self.assertEqual(env.command.set_benchmark_calls, [None, None])
        self.assertEqual(env.command.task_config.tracking_probability, 0.25)
        self.assertEqual(metrics.task, "tracking")
        self.assertEqual(metrics.num_episodes, 2)
        self.assertEqual(metrics.returns_mean, 4.5)
        self.assertEqual(metrics.episode_length_mean, 3.0)
        self.assertTrue(metrics.accepted is False)
        self.assertTrue(agent.last_deterministic)

    def test_training_task_eval_restores_torch_rng_state(self) -> None:
        from types import SimpleNamespace

        from uav_foundation_isaaclab.training.teacher import evaluate_teacher_training_task_in_env

        class _FakeCommandManager:
            def get_term(self, name):
                del name
                return SimpleNamespace(task_config=TeacherTaskConfig(), benchmark_task_name=None)

        class _FakeEnv:
            num_envs = 1
            max_episode_length = 1
            command_manager = _FakeCommandManager()

            def reset(self, seed=None):
                if seed is not None:
                    torch.manual_seed(int(seed))
                return {"actor": torch.zeros(self.num_envs, 26)}, {}

            def step(self, action):
                del action
                obs = {"actor": torch.zeros(self.num_envs, 26)}
                reward = torch.ones(self.num_envs)
                done = torch.ones(self.num_envs, dtype=torch.bool)
                return obs, reward, torch.zeros(self.num_envs, dtype=torch.bool), done, {}

        class _FakeActor:
            training = True

            def eval(self):
                self.training = False

            def train(self, mode=True):
                self.training = mode

        class _FakeAgent:
            device = torch.device("cpu")
            actor = _FakeActor()

            def select_action(self, obs, deterministic=False):
                del deterministic
                return torch.zeros(obs.shape[0], 4)

        torch.manual_seed(1234)
        expected_state = torch.random.get_rng_state().clone()
        evaluate_teacher_training_task_in_env(
            agent=_FakeAgent(),
            variant_id="teacher_uav_random_0000",
            env=_FakeEnv(),
            task_config=TeacherTaskConfig(),
            eval_task="both",
            eval_episodes=1,
            env_steps=100,
            seed=0,
        )

        torch.testing.assert_close(torch.random.get_rng_state(), expected_state)


class TeacherCheckpointTests(unittest.TestCase):
    def test_teacher_checkpoint_payload_and_step_retention(self) -> None:
        from uav_foundation_isaaclab.rl.sac import SACAgent, SACConfig
        from uav_foundation_isaaclab.training.teacher_checkpoint import (
            prune_step_checkpoints,
            save_teacher_checkpoint,
        )

        agent = SACAgent(obs_dim=26, act_dim=4, device=torch.device("cpu"), config=SACConfig())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for step in (100, 200, 300, 400):
                save_teacher_checkpoint(
                    root / f"step_{step:09d}.pt",
                    agent=agent,
                    env_step=step,
                    variant_id="teacher_uav_random_0000",
                    usd_path=Path("/tmp/teacher.usd"),
                    obs_dim=26,
                    act_dim=4,
                    task_config=TeacherTaskConfig(),
                    sac_config=SACConfig(),
                )
            prune_step_checkpoints(root, keep=2)

            remaining = sorted(path.name for path in root.glob("step_*.pt"))
            self.assertEqual(remaining, ["step_000000300.pt", "step_000000400.pt"])

            payload = torch.load(root / "step_000000400.pt", map_location="cpu", weights_only=False)
            self.assertEqual(payload["checkpoint_type"], "teacher_sac")
            self.assertEqual(payload["variant_id"], "teacher_uav_random_0000")
            self.assertEqual(payload["env_step"], 400)
            self.assertEqual(payload["obs_dim"], 26)
            self.assertEqual(payload["act_dim"], 4)
            self.assertIn("actor", payload)


class TeacherStudentCheckpointResolutionTests(unittest.TestCase):
    def test_teacher_bank_falls_back_to_final_when_best_is_missing(self) -> None:
        from uav_foundation_isaaclab.rl.sac import SACAgent, SACConfig
        from uav_foundation_isaaclab.distill.teacher_bank import load_accepted_teacher_bank
        from uav_foundation_isaaclab.training.teacher_checkpoint import save_teacher_checkpoint

        agent = SACAgent(obs_dim=26, act_dim=4, device=torch.device("cpu"), config=SACConfig())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            usd = root / "teacher.usd"
            usd.write_text("#usda 1.0\n", encoding="utf-8")
            teacher_dir = root / "teacher_uav_random_0000"
            teacher_dir.mkdir()
            (teacher_dir / "usd_path.txt").write_text(str(usd), encoding="utf-8")
            save_teacher_checkpoint(
                teacher_dir / "final.pt",
                agent=agent,
                env_step=100,
                variant_id="teacher_uav_random_0000",
                usd_path=usd,
                obs_dim=26,
                act_dim=4,
                task_config=TeacherTaskConfig(),
                sac_config=SACConfig(),
            )

            bank = load_accepted_teacher_bank(
                root=root,
                device="cpu",
                obs_dim=26,
                act_dim=4,
                checkpoint_filename="best.pt",
            )

        self.assertEqual(bank.num_teachers, 1)
        self.assertEqual(bank.entries[0].checkpoint_path.name, "final.pt")


class TeacherCliParserTests(unittest.TestCase):
    def test_train_teacher_parser_exposes_eval_and_retention_defaults(self) -> None:
        from uav_foundation_isaaclab.cli.train_teacher import parse_args
        from unittest import mock

        with mock.patch(
            "sys.argv",
            [
                "train_teacher",
                "--usd-path",
                "artifacts/airframes/smoke/teacher_uav_random_0000.usd",
            ],
        ):
            args = parse_args()

        self.assertEqual(args.num_envs, 128)
        self.assertEqual(args.eval_interval, 10_000)
        self.assertEqual(args.eval_envs, 16)
        self.assertEqual(args.eval_episodes, 20)
        self.assertEqual(args.eval_task, "both")
        self.assertEqual(args.accept_min_return, 300.0)
        self.assertEqual(args.keep_step_checkpoints, 2)
        self.assertIsNone(args.updates_per_step)
        self.assertEqual(args.learning_starts, 10_000)
        self.assertEqual(args.batch_size, 8192)

    def test_train_teacher_builds_task_config_from_perf_style_overrides(self) -> None:
        from uav_foundation_isaaclab.cli.train_teacher import build_task_config, parse_args
        from unittest import mock

        with mock.patch(
            "sys.argv",
            [
                "train_teacher",
                "--usd-path",
                "artifacts/airframes/smoke/teacher_uav_random_0000.usd",
                "--task-mix",
                "0.25",
                "--init-guidance-prob",
                "0.8",
                "--init-max-position-factor",
                "3.0",
                "--init-max-angle-rad",
                "0.35",
                "--init-max-linear-velocity",
                "0.3",
                "--init-max-angular-velocity",
                "0.3",
                "--max-position-factor",
                "18.0",
                "--max-linear-velocity",
                "1.8",
                "--max-angular-velocity",
                "30.0",
            ],
        ):
            args = parse_args()

        task_cfg = build_task_config(args)
        self.assertEqual(task_cfg.tracking_probability, 0.25)
        self.assertEqual(task_cfg.init_guidance_prob, 0.8)
        self.assertEqual(task_cfg.init_max_position_factor, 3.0)
        self.assertEqual(task_cfg.init_max_angle_rad, 0.35)
        self.assertEqual(task_cfg.init_max_linear_velocity, 0.3)
        self.assertEqual(task_cfg.init_max_angular_velocity, 0.3)
        self.assertEqual(task_cfg.max_position_factor, 18.0)
        self.assertEqual(task_cfg.max_linear_velocity, 1.8)
        self.assertEqual(task_cfg.max_angular_velocity, 30.0)

    def test_teacher_defaults_match_mjlab_perf_formal_fast_density(self) -> None:
        from uav_foundation_isaaclab.rl.sac import SACConfig

        task_cfg = TeacherTaskConfig()
        sac_cfg = SACConfig()

        self.assertEqual(task_cfg.tracking_probability, 0.5)
        self.assertEqual(task_cfg.langevin_gamma, 1.0)
        self.assertEqual(task_cfg.langevin_omega, 2.0)
        self.assertEqual(task_cfg.langevin_sigma, 0.5)
        self.assertEqual(task_cfg.langevin_alpha, 0.01)
        self.assertEqual(sac_cfg.lr_alpha, 1.0e-4)
        self.assertEqual(sac_cfg.target_entropy, -2.0)

    def test_isaaclab_reward_weight_cancels_manager_dt_scaling(self) -> None:
        from uav_foundation_isaaclab.envs.task import isaaclab_reward_weight_for_unscaled_returns

        self.assertEqual(isaaclab_reward_weight_for_unscaled_returns(0.01), 100.0)

    def test_train_student_defaults_to_best_checkpoint(self) -> None:
        from uav_foundation_isaaclab.cli.train_student import parse_args
        from unittest import mock

        with mock.patch(
            "sys.argv",
            [
                "train_student",
                "--teacher-root",
                "artifacts/checkpoints/teacher_100",
            ],
        ):
            args = parse_args()

        self.assertEqual(args.checkpoint_filename, "best.pt")


class TeacherEvalJsonTests(unittest.TestCase):
    def test_write_eval_json_files(self) -> None:
        from uav_foundation_isaaclab.training.teacher_eval import (
            TeacherEvalMetrics,
            append_eval_history,
            write_best_eval,
        )

        metrics = TeacherEvalMetrics(
            variant_id="teacher_uav_random_0000",
            env_steps=123,
            task="both",
            num_episodes=4,
            returns_mean=50.0,
            returns_std=1.0,
            episode_length_mean=500.0,
            episode_length_std=0.0,
            share_terminated=0.0,
            reached_max_length_rate=1.0,
            accepted=True,
            accept_min_return=10.0,
            metric_name="returns_mean",
            metric_value=50.0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_best_eval(root / "best_eval.json", metrics)
            append_eval_history(root / "eval_history.jsonl", metrics)

            best = json.loads((root / "best_eval.json").read_text(encoding="utf-8"))
            history = json.loads((root / "eval_history.jsonl").read_text(encoding="utf-8"))

        self.assertEqual(best["returns_mean"], 50.0)
        self.assertEqual(history["env_steps"], 123)
        self.assertEqual(best["eval_kind"], "training_reward")
        self.assertNotIn("score_mean", best)


class TeacherTrainingLoopTests(unittest.TestCase):
    def test_rollout_uses_actor_before_training_warmup_by_default(self) -> None:
        from uav_foundation_isaaclab.training.teacher import train_teacher

        class _FakeEnv:
            num_envs = 4

            def __init__(self) -> None:
                self.actions: list[torch.Tensor] = []

            def reset(self, seed=None):
                del seed
                return {"actor": torch.zeros(self.num_envs, 26)}, {}

            def step(self, action):
                self.actions.append(action.detach().clone())
                obs = {"actor": torch.zeros(self.num_envs, 26)}
                reward = torch.zeros(self.num_envs)
                done = torch.zeros(self.num_envs, dtype=torch.bool)
                return obs, reward, done, done, {}

        class _FakeAgent:
            device = torch.device("cpu")
            act_dim = 4

            def select_action(self, obs, deterministic=False):
                del deterministic
                return torch.full((obs.shape[0], self.act_dim), 0.25)

        class _FakeReplay:
            size = 0

            def add_batch(self, obs, action, reward, next_obs, terminated, truncated):
                del obs, action, reward, next_obs, terminated, truncated
                self.size += 4

        env = _FakeEnv()
        train_teacher(
            env=env,
            agent=_FakeAgent(),
            replay=_FakeReplay(),
            total_env_steps=4,
            learning_starts=10_000,
            batch_size=8192,
            log_every=1000,
            save_every=1000,
            eval_interval=0,
            save_dir=None,
        )

        torch.testing.assert_close(env.actions[0], torch.full((4, 4), 0.25))

    def test_default_update_density_runs_one_sac_update_per_collected_transition(self) -> None:
        from uav_foundation_isaaclab.training.teacher import train_teacher

        class _FakeEnv:
            num_envs = 4

            def reset(self, seed=None):
                del seed
                return {"actor": torch.zeros(self.num_envs, 26)}, {}

            def step(self, action):
                del action
                obs = {"actor": torch.zeros(self.num_envs, 26)}
                reward = torch.zeros(self.num_envs)
                done = torch.zeros(self.num_envs, dtype=torch.bool)
                return obs, reward, done, done, {}

        class _FakeAgent:
            device = torch.device("cpu")
            act_dim = 4

            def __init__(self) -> None:
                self.update_calls = 0

            def select_action(self, obs, deterministic=False):
                del deterministic
                return torch.zeros(obs.shape[0], self.act_dim)

            def update(self, batch):
                del batch
                self.update_calls += 1
                return {}

        class _FakeReplay:
            size = 0

            def add_batch(self, obs, action, reward, next_obs, terminated, truncated):
                del obs, action, reward, next_obs, terminated, truncated
                self.size += 4

            def sample(self, batch_size):
                del batch_size
                return {}

        agent = _FakeAgent()
        result = train_teacher(
            env=_FakeEnv(),
            agent=agent,
            replay=_FakeReplay(),
            total_env_steps=8,
            learning_starts=0,
            batch_size=1,
            log_every=1000,
            save_every=1000,
            eval_interval=0,
            save_dir=None,
        )

        self.assertEqual(result["env_steps"], 8)
        self.assertEqual(result["updates"], 8)
        self.assertEqual(agent.update_calls, 8)

    def test_teacher_reward_smooth_penalty_uses_previous_policy_action(self) -> None:
        import importlib
        import sys
        from unittest import mock
        from types import SimpleNamespace

        class _FakeSceneEntityCfg:
            def __init__(self, name):
                self.name = name

        fake_modules = {
            "isaaclab": SimpleNamespace(),
            "isaaclab.managers": SimpleNamespace(),
            "isaaclab.managers.command_manager": SimpleNamespace(CommandTerm=object, CommandTermCfg=object),
            "isaaclab.managers.scene_entity_cfg": SimpleNamespace(SceneEntityCfg=_FakeSceneEntityCfg),
            "isaaclab.utils": SimpleNamespace(configclass=lambda cls: cls),
        }
        sys.modules.pop("uav_foundation_isaaclab.envs.teacher.mdp", None)
        with mock.patch.dict(sys.modules, fake_modules):
            mdp = importlib.import_module("uav_foundation_isaaclab.envs.teacher.mdp")
            sys.modules.pop("uav_foundation_isaaclab.envs.teacher.mdp", None)

        class _ActionManager:
            def __init__(self) -> None:
                self.term = SimpleNamespace(
                    raw_actions=torch.full((1, 4), 0.2),
                    previous_raw_actions=torch.full((1, 4), 0.1),
                    processed_actions=torch.full((1, 4), 500.0),
                )

            def get_term(self, name):
                del name
                return self.term

        class _CommandManager:
            def get_command(self, name):
                del name
                return torch.zeros(1, 6)

        env = SimpleNamespace(
            scene={
                "robot": SimpleNamespace(
                    data=SimpleNamespace(
                        root_pos_w=torch.zeros(1, 3),
                        root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
                    )
                )
            },
            command_manager=_CommandManager(),
            action_manager=_ActionManager(),
            termination_manager=SimpleNamespace(terminated=torch.zeros(1, dtype=torch.bool)),
        )

        reward = mdp.teacher_reward(env, TeacherTaskConfig())

        torch.testing.assert_close(reward, torch.tensor([1.3]))

    def test_eval_interval_zero_disables_training_loop_eval_resets(self) -> None:
        from uav_foundation_isaaclab.training.teacher import train_teacher

        class _FakeEnv:
            num_envs = 2

            def __init__(self) -> None:
                self.reset_count = 0

            def reset(self, seed=None):
                del seed
                self.reset_count += 1
                return {"actor": torch.zeros(self.num_envs, 26)}, {}

            def step(self, action):
                del action
                obs = {"actor": torch.zeros(self.num_envs, 26)}
                reward = torch.zeros(self.num_envs)
                done = torch.zeros(self.num_envs, dtype=torch.bool)
                return obs, reward, done, done, {}

        class _FakeAgent:
            device = torch.device("cpu")
            act_dim = 4

            def select_action(self, obs, deterministic=False):
                del deterministic
                return torch.zeros(obs.shape[0], self.act_dim)

        class _FakeReplay:
            size = 0

            def add_batch(self, obs, action, reward, next_obs, terminated, truncated):
                del obs, action, reward, next_obs, terminated, truncated
                self.size += 2

        env = _FakeEnv()
        train_teacher(
            env=env,
            agent=_FakeAgent(),
            replay=_FakeReplay(),
            total_env_steps=4,
            learning_starts=1000,
            batch_size=1000,
            log_every=1000,
            save_every=1000,
            eval_interval=0,
            save_dir=None,
        )

        self.assertEqual(env.reset_count, 1)

    def test_training_periodic_eval_uses_training_reward_eval_without_benchmark_eval(self) -> None:
        from unittest import mock

        from uav_foundation_isaaclab.training import teacher as teacher_module
        from uav_foundation_isaaclab.training.teacher import train_teacher

        class _FakeEnv:
            num_envs = 1

            def __init__(self) -> None:
                self.reset_count = 0

            def reset(self, seed=None):
                del seed
                self.reset_count += 1
                return {"actor": torch.zeros(self.num_envs, 26)}, {}

            def step(self, action):
                del action
                obs = {"actor": torch.zeros(self.num_envs, 26)}
                reward = torch.zeros(self.num_envs)
                done = torch.zeros(self.num_envs, dtype=torch.bool)
                return obs, reward, done, done, {}

        class _FakeAgent:
            device = torch.device("cpu")
            act_dim = 4

            def select_action(self, obs, deterministic=False):
                del deterministic
                return torch.zeros(obs.shape[0], self.act_dim)

        class _FakeReplay:
            size = 0

            def add_batch(self, obs, action, reward, next_obs, terminated, truncated):
                del obs, action, reward, next_obs, terminated, truncated
                self.size += 1

        def _fake_train_eval(**kwargs):
            self.assertIs(kwargs["env"], env)
            return teacher_module.TeacherEvalMetrics(
                variant_id="teacher_uav_random_0000",
                env_steps=kwargs["env_steps"],
                task="both",
                num_episodes=4,
                returns_mean=1.0,
                returns_std=0.0,
                episode_length_mean=1.0,
                episode_length_std=0.0,
                share_terminated=0.0,
                reached_max_length_rate=1.0,
                accepted=False,
                accept_min_return=300.0,
                metric_name="returns_mean",
                metric_value=1.0,
            )

        env = _FakeEnv()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            teacher_module,
            "evaluate_teacher_benchmarks",
            side_effect=AssertionError("train-time eval must not run benchmark tasks"),
        ), mock.patch.object(
            teacher_module,
            "evaluate_teacher_benchmarks_in_env",
            side_effect=AssertionError("train-time eval must not run benchmark tasks"),
        ), mock.patch.object(
            teacher_module,
            "evaluate_teacher_training_task_in_env",
            side_effect=_fake_train_eval,
        ) as train_eval, mock.patch.object(
            teacher_module,
            "save_teacher_checkpoint",
        ):
            train_teacher(
                env=env,
                agent=_FakeAgent(),
                replay=_FakeReplay(),
                total_env_steps=1,
                learning_starts=1000,
                batch_size=1000,
                log_every=1000,
                save_every=1000,
                eval_interval=1,
                save_dir=Path(tmp),
                usd_path=Path("/tmp/teacher.usd"),
            )

        self.assertIs(train_eval.call_args.kwargs["env"], env)
        self.assertEqual(train_eval.call_args.kwargs["eval_task"], "both")

    def test_training_log_identifies_eval_source_and_episode_reward(self) -> None:
        from contextlib import redirect_stdout
        from io import StringIO

        from uav_foundation_isaaclab.training.teacher import train_teacher

        class _FakeEnv:
            num_envs = 1

            def reset(self, seed=None):
                del seed
                return {"actor": torch.zeros(self.num_envs, 26)}, {}

            def step(self, action):
                del action
                obs = {"actor": torch.zeros(self.num_envs, 26)}
                reward = torch.ones(self.num_envs)
                done = torch.ones(self.num_envs, dtype=torch.bool)
                return obs, reward, torch.zeros(self.num_envs, dtype=torch.bool), done, {}

        class _FakeAgent:
            device = torch.device("cpu")
            act_dim = 4

            def select_action(self, obs, deterministic=False):
                del deterministic
                return torch.zeros(obs.shape[0], self.act_dim)

        class _FakeReplay:
            size = 0

            def add_batch(self, obs, action, reward, next_obs, terminated, truncated):
                del obs, action, reward, next_obs, terminated, truncated
                self.size += 1

        output = StringIO()
        with redirect_stdout(output):
            train_teacher(
                env=_FakeEnv(),
                agent=_FakeAgent(),
                replay=_FakeReplay(),
                total_env_steps=1,
                learning_starts=1000,
                batch_size=1000,
                log_every=1,
                save_every=1000,
                eval_interval=1,
                eval_envs=20,
                eval_episodes=20,
                eval_task="both",
                save_dir=None,
            )

        text = output.getvalue()
        self.assertIn("eval_kind=training_reward", text)
        self.assertIn("best_metric=returns_mean", text)
        self.assertIn("checkpoint_best_by=training_reward.returns_mean", text)
        self.assertIn("return20=", text)
        self.assertIn("episode_return20=", text)
        self.assertIn("len20=", text)
        self.assertIn("episode_len20=", text)
        self.assertIn("alpha=", text)
        self.assertIn("reward/step=", text)

    def test_training_periodic_eval_uses_training_reward_eval_even_when_eval_envs_is_smaller(self) -> None:
        from unittest import mock

        from uav_foundation_isaaclab.training import teacher as teacher_module
        from uav_foundation_isaaclab.training.teacher import train_teacher

        class _FakeEnv:
            num_envs = 4

            def reset(self, seed=None):
                del seed
                return {"actor": torch.zeros(self.num_envs, 26)}, {}

            def step(self, action):
                del action
                obs = {"actor": torch.zeros(self.num_envs, 26)}
                reward = torch.zeros(self.num_envs)
                done = torch.zeros(self.num_envs, dtype=torch.bool)
                return obs, reward, done, done, {}

        class _FakeAgent:
            device = torch.device("cpu")
            act_dim = 4

            def select_action(self, obs, deterministic=False):
                del deterministic
                return torch.zeros(obs.shape[0], self.act_dim)

        class _FakeReplay:
            size = 0

            def add_batch(self, obs, action, reward, next_obs, terminated, truncated):
                del obs, action, reward, next_obs, terminated, truncated
                self.size += 4

        def _fake_train_eval(**kwargs):
            self.assertEqual(kwargs["max_eval_envs"], 1)
            return teacher_module.TeacherEvalMetrics(
                variant_id="teacher_uav_random_0000",
                env_steps=kwargs["env_steps"],
                task="both",
                num_episodes=4,
                returns_mean=1.0,
                returns_std=0.0,
                episode_length_mean=1.0,
                episode_length_std=0.0,
                share_terminated=0.0,
                reached_max_length_rate=1.0,
                accepted=False,
                accept_min_return=300.0,
                metric_name="returns_mean",
                metric_value=1.0,
            )

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            teacher_module,
            "evaluate_teacher_benchmarks",
            side_effect=AssertionError("train-time eval must not run benchmark tasks"),
        ), mock.patch.object(
            teacher_module,
            "evaluate_teacher_benchmarks_in_env",
            side_effect=AssertionError("train-time eval must not run benchmark tasks"),
        ), mock.patch.object(
            teacher_module,
            "evaluate_teacher_training_task_in_env",
            side_effect=_fake_train_eval,
        ) as train_eval, mock.patch.object(
            teacher_module,
            "save_teacher_checkpoint",
        ):
            train_teacher(
                env=_FakeEnv(),
                agent=_FakeAgent(),
                replay=_FakeReplay(),
                total_env_steps=4,
                learning_starts=1000,
                batch_size=1000,
                log_every=1000,
                save_every=1000,
                eval_interval=4,
                eval_envs=1,
                save_dir=Path(tmp),
                usd_path=Path("/tmp/teacher.usd"),
            )

        self.assertEqual(train_eval.call_count, 1)

    def test_training_resets_without_seed_after_reused_env_eval(self) -> None:
        from unittest import mock

        from uav_foundation_isaaclab.training import teacher as teacher_module
        from uav_foundation_isaaclab.training.teacher import train_teacher

        class _FakeEnv:
            num_envs = 1

            def __init__(self) -> None:
                self.reset_seeds: list[int | None] = []

            def reset(self, seed=None):
                self.reset_seeds.append(seed)
                return {"actor": torch.zeros(self.num_envs, 26)}, {}

            def step(self, action):
                del action
                obs = {"actor": torch.zeros(self.num_envs, 26)}
                reward = torch.zeros(self.num_envs)
                done = torch.ones(self.num_envs, dtype=torch.bool)
                return obs, reward, torch.zeros(self.num_envs, dtype=torch.bool), done, {}


        class _FakeAgent:
            device = torch.device("cpu")
            act_dim = 4

            def select_action(self, obs, deterministic=False):
                del deterministic
                return torch.zeros(obs.shape[0], self.act_dim)

        class _FakeReplay:
            size = 0

            def add_batch(self, obs, action, reward, next_obs, terminated, truncated):
                del obs, action, reward, next_obs, terminated, truncated
                self.size += 1

        def _fake_train_eval(**kwargs):
            return teacher_module.TeacherEvalMetrics(
                variant_id="teacher_uav_random_0000",
                env_steps=kwargs["env_steps"],
                task="both",
                num_episodes=1,
                returns_mean=1.0,
                returns_std=0.0,
                episode_length_mean=1.0,
                episode_length_std=0.0,
                share_terminated=0.0,
                reached_max_length_rate=1.0,
                accepted=False,
                accept_min_return=300.0,
                metric_name="returns_mean",
                metric_value=1.0,
            )

        env = _FakeEnv()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            teacher_module,
            "evaluate_teacher_training_task_in_env",
            side_effect=_fake_train_eval,
        ), mock.patch.object(
            teacher_module,
            "save_teacher_checkpoint",
        ):
            train_teacher(
                env=env,
                agent=_FakeAgent(),
                replay=_FakeReplay(),
                total_env_steps=1,
                learning_starts=1000,
                batch_size=1000,
                log_every=1000,
                save_every=1000,
                eval_interval=1,
                save_dir=Path(tmp),
                usd_path=Path("/tmp/teacher.usd"),
                seed=99,
            )

        self.assertEqual(env.reset_seeds[0], 99)
        self.assertIn(None, env.reset_seeds[1:])


if __name__ == "__main__":
    unittest.main()
