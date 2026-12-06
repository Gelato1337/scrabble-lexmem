#!/bin/bash
#SBATCH --account=project_462001611
#SBATCH --partition=small-g
#SBATCH --nodes=1 --ntasks-per-node=1 --gpus-per-node=4 --cpus-per-task=32 --mem=160G
#SBATCH --time=08:00:00
#SBATCH --job-name=sq-sweep
#SBATCH --output=logs/sq_sweep_%j.out
# The board as 225 square tokens (lexmem/policy.py SqPolicyNet; idea from Pawn's geometric attention bias), against the reference
# net. Two nets on one stream of batches (train/imitate_sweep.py), the recipe of simsoft_scratch_nolex (width 256, 3 layers, LR 3e-4,
# 200-step warm-up, 30,000 steps of 48, soft targets TAU 1, simsoft_0-30): square tokens without attention biases (sq) and with them
# (sqgeo). The reference trained on this same stream. Then the reference and both nets against the teacher on the same NAGREE
# held-out positions of simsoft_31 (eval/policy_agree.py, paired with the reference). 4 GPUs with 32 cores bill what 1 GPU with 32
# cores bills (2 GPU-h per hour; the 32 data workers need the cores). Games: lumi/bignet_games.sh (CPU), only if this passes.
# Env: SWEEP STEPS REF NAGREE MAXH (hours, default 7).
source lumi/common.sh
export MACONDO=/scratch/project_462001611/macondo PYTHONPATH=.
P=simsoft_scratch_nolex
SWEEP=${SWEEP:-"${P}_sq:256:3:3e-4:200:sq ${P}_sqgeo:256:3:3e-4:200:sqgeo"}
REF=${REF:-data/policy_$P.pt}
TRAIN=${TRAIN:-$(seq -s, -f "simsoft_%g" 0 30)}
SWEEP="$SWEEP" TRAIN=$TRAIN TEST=simsoft_31 LEXICON=data/NWL23.txt TAU=1.0 MARGIN=0 STEPS=${STEPS:-30000} B=48 \
  NEV=600 EVAL_EVERY=2000 NGPU=4 MAXH=${MAXH:-7} python train/imitate_sweep.py || exit 1
TEST=simsoft_31 N=${NAGREE:-5000} OUT=data/agree_sq_$SLURM_JOB_ID.pkl timeout 45m python eval/policy_agree.py $REF $(for c in $SWEEP; do echo data/policy_${c%%:*}.pt; done) || exit 1
echo "=== SQ SWEEP DONE"
