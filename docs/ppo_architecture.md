# PPO Architecture

```mermaid
flowchart LR
    MD["MetaDrive 0.5.0<br/>(headless)"] --> TR["MetaDriveObjectTracker<br/>(ground-truth TTC / THW)"]
    MD --> OBS["extract_compact_observation<br/>(36-dim float32 in [-1, 1])"]
    TR --> OBS
    OBS --> ENV["MetaDriveGymEnv<br/>(Gymnasium API)"]
    ENV --> PPO["PPOAgent<br/>(SB3 MlpPolicy [128,128])"]
    PPO -->|action in [-1,1]^2| ENV
    ENV --> RW["RewardConfig<br/>(component tracking)"]
    PPO --> CB["OpenDriveLabCallback<br/>(CSV + TensorBoard + ckpts)"]
```

## Observation Space (`Box(-1.0, 1.0, (36,), float32)`)
- `[0..5]` Ego state: `speed_norm`, `heading_err`, `lateral_pos`, `steering`, `last_steer`, `last_throttle`.
- `[6..17]` 12 angular sector minimums covering the forward 180° LiDAR arc (`rays -60..+60`).
- `[18..26]` Nearest tracked object (9 floats): `present_flag`, `x_rel/60`, `y_rel/20`, `vx_rel/30`, `vy_rel/15`, `rel_heading/pi`, `ttc_valid_flag`, `1/(1+ttc)` (`0.0` when invalid), `1/(1+thw)`.
- `[27..35]` Second-nearest tracked object (same 9 floats).

The explicit `ttc_valid_flag` prevents unavailable TTC values from being conflated with `TTC = 0`.

## Action Space (`Box(-1.0, 1.0, (2,), float32)`)
- `action[0]`: steering (`+1` = left, `-1` = right; verified against MetaDrive 0.5.0).
- `action[1]`: throttle / brake (`+1` = full throttle, `-1` = full brake).

## Engine Constraint
MetaDrive 0.5.0 allows only **one** active simulation engine per Python process. `train_ppo_run()` therefore closes `train_env` cleanly before opening `val_env` on the disjoint validation seeds.
