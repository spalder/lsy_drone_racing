# 26h: reward experiment (2026-12-11), fine-tune of 26g (final): less reward for closing distance,
# a higher crash penalty, the hover cutoff as costly as a crash, larger gate bonuses; per-step shaping
# scaled with the progress coefficient. Settings of run 26 / 26f / 26g, then the overrides.
source "$(dirname "${BASH_SOURCE[0]}")/run26g_args.sh"
ARGS+=(--resume runs/racer/20261210-222737 --total_timesteps 40000000
  --approach_start_frac 0.5 --front_start_frac 0.2 --pole_start_frac 0.1
  --progress_coef 2 --crash_penalty 60 --stall_penalty 60 --gate_bonus 20 --finish_bonus 20
  --rate_coef 0.004 --heading_coef 0.008 --velocity_heading_coef 0.04)
