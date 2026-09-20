#!/bin/zsh
# Train one seed of one weight matrix, then evaluate it once on test. Usage: scripts_run_seed.sh <matrix> <seed>
set -e
MATRIX=$1; SEED=$2
cd /Users/aunbakht/Desktop/knee-oa-replication
export PYTHONDONTWRITEBYTECODE=1
# MATRIX=ce trains the cross-entropy arm (--wloss 0, no weight matrix)
if [[ "$MATRIX" == "ce" ]]; then
  LOSS_ARGS=(--wloss 0)
else
  LOSS_ARGS=(--wloss 1 --matrix $MATRIX)
fi
.venv/bin/python -m src.train.train --seed $SEED "${LOSS_ARGS[@]}" --net_type vgg --depth 19 --optim SGD \
  --lr 5e-4 --lr_decay_epoch 5 --weight_decay 5e-4 --num_epoch 16 --batch_size 24 \
  --data_dir data/interim/kneeKL224 --device mps 2>&1 | tail -3
RUN=$(.venv/bin/python - "$MATRIX" "$SEED" <<'PY'
import json, glob, sys, os
matrix, seed = sys.argv[1], sys.argv[2]
for cfg in glob.glob("outputs/runs/*/config.json"):
    cfg_matrix = json.load(open(cfg))["matrix"] or "ce"
    if cfg_matrix == matrix:
        d = os.path.join(os.path.dirname(cfg), seed)
        if os.path.exists(os.path.join(d, "best.pt")):
            print(d); break
PY
)
echo "RUN DIR: $RUN"
.venv/bin/python -W ignore -m src.eval.eval_shipped --run $RUN --weights $RUN/best.pt \
  --name target_${MATRIX} --suffix _seed${SEED} --splits test --claims 0,0,0 --no-paper 2>&1 | sed -n '/== test/,$p' | head -14
