"""Training and validation callbacks for PPO monitoring, TensorBoard, and checkpointing."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from opendrivelab.experiments.runner import atomic_write_text


def _evaluate_policy_on_seeds(
    model: Any,
    val_env: Any,
    val_seeds: list[int],
    max_steps: int,
) -> dict[str, Any]:
    """Run deterministic policy evaluation on a disjoint validation environment."""
    rewards: list[float] = []
    route_comps: list[float] = []
    arrivals: list[float] = []
    collisions: list[float] = []
    off_roads: list[float] = []
    speeds: list[float] = []
    smoothness_vals: list[float] = []
    ttc_counts: list[int] = []
    min_ttcs: list[float] = []

    for seed in val_seeds:
        obs, _ = val_env.reset(seed=seed)
        done = False
        ep_summary: dict[str, Any] = {}
        for _ in range(max_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, _rew, terminated, truncated, info = val_env.step(action)
            done = bool(terminated) or bool(truncated)
            if done:
                ep_summary = dict(info.get("episode_summary", {}))
                break
        if ep_summary:
            rewards.append(float(ep_summary.get("episode_reward", 0.0)))
            if ep_summary.get("route_completion") is not None:
                route_comps.append(float(ep_summary["route_completion"]))
            if ep_summary.get("arrive_dest") is not None:
                arrivals.append(1.0 if ep_summary["arrive_dest"] else 0.0)
            if ep_summary.get("collision_occurred") is not None:
                collisions.append(1.0 if ep_summary["collision_occurred"] else 0.0)
            if ep_summary.get("off_road_occurred") is not None:
                off_roads.append(1.0 if ep_summary["off_road_occurred"] else 0.0)
            if ep_summary.get("mean_speed_m_s") is not None:
                speeds.append(float(ep_summary["mean_speed_m_s"]))
            if ep_summary.get("action_smoothness") is not None:
                smoothness_vals.append(float(ep_summary["action_smoothness"]))
            ttc_counts.append(int(ep_summary.get("valid_ttc_obs_count", 0)))
            if ep_summary.get("min_valid_ttc_s") is not None:
                min_ttcs.append(float(ep_summary["min_valid_ttc_s"]))

    def _mean(xs: list[float]) -> float | None:
        return None if not xs else float(np.mean(xs))

    arr_rate = _mean(arrivals)
    col_rate = _mean(collisions)
    rc_mean = _mean(route_comps)
    # Documented validation selection score (safety-weighted; never uses training reward):
    #   score = route_completion + 0.5 * arrival_rate - 1.0 * collision_rate
    val_score = (
        (rc_mean or 0.0) + 0.5 * (arr_rate or 0.0) - 1.0 * (col_rate or 0.0)
    )
    return {
        "n_episodes": len(rewards),
        "val_score": val_score,
        "mean_reward": _mean(rewards),
        "route_completion": rc_mean,
        "arrival_rate": arr_rate,
        "collision_rate": col_rate,
        "off_road_rate": _mean(off_roads),
        "mean_speed_m_s": _mean(speeds),
        "action_smoothness": _mean(smoothness_vals),
        "valid_ttc_obs_total": sum(ttc_counts),
        "mean_min_valid_ttc_s": _mean(min_ttcs),
    }


def _write_rows_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
    atomic_write_text(path, buf.getvalue())


class OpenDriveLabCallback(BaseCallback):
    """Logs training metrics, periodic checkpoints, and validation-selected best model."""

    def __init__(
        self,
        run_dir: Path,
        checkpoint_freq: int = 10_000,
        val_env: Any = None,
        val_seeds: list[int] | None = None,
        val_eval_freq: int = 10_000,
        val_max_steps: int = 800,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self.run_dir = run_dir
        self.checkpoint_dir = run_dir / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_freq = checkpoint_freq
        self.val_env = val_env
        self.val_seeds = val_seeds or []
        self.val_eval_freq = val_eval_freq
        self.val_max_steps = val_max_steps

        self.episode_rows: list[dict[str, Any]] = []
        self.eval_rows: list[dict[str, Any]] = []
        self.best_val_score: float = float("-inf")
        self._last_ckpt_step = 0
        self._last_eval_step = 0

    def _on_training_start(self) -> None:
        self._last_ckpt_step = int(self.num_timesteps)
        self._last_eval_step = int(self.num_timesteps)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            ep = info.get("episode_summary")
            if ep is None:
                continue
            row: dict[str, Any] = {
                "timesteps": self.num_timesteps,
                "episode_reward": ep.get("episode_reward"),
                "episode_length": ep.get("steps"),
                "route_completion": ep.get("route_completion"),
                "arrive_dest": ep.get("arrive_dest"),
                "collision_occurred": ep.get("collision_occurred"),
                "off_road_occurred": ep.get("off_road_occurred"),
                "mean_speed_m_s": ep.get("mean_speed_m_s"),
                "action_smoothness": ep.get("action_smoothness"),
                "valid_ttc_obs_count": ep.get("valid_ttc_obs_count"),
                "mean_valid_ttc_s": ep.get("mean_valid_ttc_s"),
                "termination_reason": ep.get("termination_reason"),
            }
            self.episode_rows.append(row)

            # Mirror key driving metrics into TensorBoard.
            if self.logger is not None:
                for k in (
                    "episode_reward",
                    "route_completion",
                    "mean_speed_m_s",
                    "action_smoothness",
                    "valid_ttc_obs_count",
                ):
                    v = row.get(k)
                    if v is not None:
                        self.logger.record(f"driving/{k}", float(v))
                if row.get("collision_occurred") is not None:
                    self.logger.record(
                        "safety/collision", 1.0 if row["collision_occurred"] else 0.0
                    )
                if row.get("off_road_occurred") is not None:
                    self.logger.record(
                        "safety/off_road", 1.0 if row["off_road_occurred"] else 0.0
                    )
                if row.get("arrive_dest") is not None:
                    self.logger.record("driving/arrival", 1.0 if row["arrive_dest"] else 0.0)

        if self.num_timesteps - self._last_ckpt_step >= self.checkpoint_freq:
            self._last_ckpt_step = self.num_timesteps
            ckpt_path = self.checkpoint_dir / f"ppo_step_{self.num_timesteps}"
            self.model.save(str(ckpt_path))

        if (
            self.val_env is not None
            and self.val_seeds
            and self.num_timesteps - self._last_eval_step >= self.val_eval_freq
        ):
            self._last_eval_step = self.num_timesteps
            val_metrics = _evaluate_policy_on_seeds(
                self.model, self.val_env, self.val_seeds, self.val_max_steps
            )
            val_row = {"timesteps": self.num_timesteps, **val_metrics}
            self.eval_rows.append(val_row)
            if self.logger is not None and val_metrics["val_score"] is not None:
                self.logger.record("val/score", float(val_metrics["val_score"]))
                if val_metrics["route_completion"] is not None:
                    self.logger.record(
                        "val/route_completion", float(val_metrics["route_completion"])
                    )
                if val_metrics["collision_rate"] is not None:
                    self.logger.record("val/collision_rate", float(val_metrics["collision_rate"]))
            if val_metrics["val_score"] > self.best_val_score:
                self.best_val_score = float(val_metrics["val_score"])
                self.model.save(str(self.checkpoint_dir / "best_model"))

        return True

    def _on_training_end(self) -> None:
        self.flush_csvs()

    def flush_csvs(self) -> None:
        """Atomically persist collected training and validation CSV metrics."""
        _write_rows_csv(self.run_dir / "training_metrics.csv", self.episode_rows)
        _write_rows_csv(self.run_dir / "evaluation_metrics.csv", self.eval_rows)
