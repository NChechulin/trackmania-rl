"""PPO client with detailed action/feature logging for debugging stop/oscillate issues."""
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import torch

from clients.ppo import PPOClient
from state import InputState


@dataclass
class DebugLog:
    """Stores debug info for analysis."""
    times: list[int] = field(default_factory=list)
    gas_actions: list[float] = field(default_factory=list)
    steer_actions: list[float] = field(default_factory=list)
    speeds: list[float] = field(default_factory=list)
    progress: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    stuck_steps: list[int] = field(default_factory=list)


class PPODebugClient(PPOClient):
    """PPO client that logs actions and features for debugging."""

    def __init__(self, *args, log_every_ms: int = 1000, **kwargs):
        super().__init__(*args, **kwargs)
        self.log_every_ms = log_every_ms
        self.debug_log = DebugLog()
        self._last_reward = 0.0

    def on_registered(self, iface) -> None:
        super().on_registered(iface)
        self.debug_log = DebugLog()
        self._last_reward = 0.0

    def on_run_step(self, iface, time: int) -> None:
        super().on_run_step(iface, time)
        
        if time < 0 or self.last_feat is None:
            super().on_run_step(iface, time)
            return

        state = iface.get_simulation_state()
        current_feat = self.last_feat
        current_obs = self._feature_to_obs(current_feat)
        is_finished = bool(self.finished and state.race_time == self.finish_time)
        is_timed_out = bool(
            state.race_time >= self.max_episode_time_ms and not is_finished
        )

        # Handle pending transition
        if (
            self._pending_obs is not None
            and self._pending_action is not None
            and self._pending_log_prob is not None
            and self._pending_value is not None
            and self._pending_feat is not None
        ):
            action_state = InputState(
                gas=float(self._pending_action[0]), steer=float(self._pending_action[1])
            )
            reward = self.reward_calculator.calculate(
                previous_feat=self._pending_feat,
                current_feat=current_feat,
                action=action_state,
                current_time_ms=state.race_time,
                done=is_finished,
            )
            self._last_reward = reward
            self._episode_return += reward
            self._episode_length += 1
            self._append_transition(
                obs=self._pending_obs,
                action=self._pending_action,
                log_prob=self._pending_log_prob,
                reward=reward,
                done=is_finished or is_timed_out,
                value=self._pending_value,
            )

            # Log debug info
            self.debug_log.times.append(state.race_time)
            self.debug_log.gas_actions.append(float(self._pending_action[0]))
            self.debug_log.steer_actions.append(float(self._pending_action[1]))
            self.debug_log.speeds.append(float(current_feat.speed_norm))
            self.debug_log.progress.append(float(current_feat.track_progress))
            self.debug_log.rewards.append(reward)
            self.debug_log.stuck_steps.append(self.reward_calculator._stuck_steps)

        if is_finished or is_timed_out:
            self._maybe_train(force=True)
            if is_finished:
                self._total_game_time += state.race_time
            self.on_registered(iface)
            return

        action, log_prob, value = self._sample_action(current_obs)
        self._pending_obs = current_obs
        self._pending_action = action
        self._pending_log_prob = log_prob
        self._pending_value = value
        self._pending_feat = current_feat

        # Log at intervals
        if state.race_time % self.log_every_ms == 0 and state.race_time > 0:
            speed = float(current_feat.speed_norm)
            progress = float(current_feat.track_progress)
            gas = float(action[0])
            steer = float(action[1])
            print(
                f"[{state.race_time:6d}ms] gas={gas:+.3f} steer={steer:+.3f} "
                f"speed={speed:.3f} progress={progress:.3f} reward={self._last_reward:.4f} "
                f"stuck={self.reward_calculator._stuck_steps}"
            )

        # Send input
        iface.set_input_state(
            **InputState(gas=float(action[0]), steer=float(action[1])).to_tm_input(),
            sim_clear_buffer=True,
        )

    def get_debug_report(self) -> dict:
        """Generate a debugging report from logged data."""
        if not self.debug_log.times:
            return {"message": "No data logged yet"}

        times = np.array(self.debug_log.times)
        speeds = np.array(self.debug_log.speeds)
        progress = np.array(self.debug_log.progress)
        gas = np.array(self.debug_log.gas_actions)
        rewards = np.array(self.debug_log.rewards)
        stuck = np.array(self.debug_log.stuck_steps)

        # Find oscillation regions (low speed, small gas/steer, low progress change)
        low_speed_mask = speeds < 0.05
        small_gas_mask = np.abs(gas) < 0.1
        stuck_mask = stuck > 0

        report = {
            "total_steps": len(times),
            "avg_speed": float(np.mean(speeds)),
            "avg_gas": float(np.mean(gas)),
            "avg_reward": float(np.mean(rewards)),
            "final_progress": float(progress[-1]) if len(progress) > 0 else 0.0,
            "stuck_steps_count": int(np.sum(stuck > 0)),
            "low_speed_steps": int(np.sum(low_speed_mask)),
            "small_gas_steps": int(np.sum(small_gas_mask)),
            "steps_both_low_speed_and_small_gas": int(
                np.sum(low_speed_mask & small_gas_mask)
            ),
        }
        return report
