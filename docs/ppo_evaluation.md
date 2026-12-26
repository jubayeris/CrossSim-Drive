# PPO Evaluation Protocol

## Evaluating Against Baselines
```bash
.venv/bin/python scripts/eval_ppo.py \
  --checkpoint experiments/ppo_runs/<run_id>/checkpoints/best_model.zip \
  --num-seeds 20 \
  --max-steps 800 \
  --densities 0.05 0.10 0.20
```

All four agents (`random`, `rule_based_pid`, `safety_aware_pid`, `ppo`) are evaluated on identical unseen seeds and identical simulator settings:
- Continuous metrics: paired Student's t-test + 95% CI + Holm-Bonferroni correction.
- Binary outcomes (`collision_occurred`, `arrive_dest`): exact McNemar test + Wilson 95% CI + Holm-Bonferroni correction.
- Unavailable metrics (e.g., `min_ttc_s` when no closing vehicle is encountered) remain `null`/empty and are never replaced with zero.
