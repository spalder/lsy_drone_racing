# 26g: fine-tune of 26f (final) with a much stronger pole clearance penalty. Run 26's settings come
# from run26f_args.sh; the flags after it override (fire keeps the last value of a repeated flag).
source "$(dirname "${BASH_SOURCE[0]}")/run26f_args.sh"
ARGS+=(--resume runs/racer/20261210-175801 --sigma_scale 1.0 --pole_coef 1.0 --pole_margin 0.5)
