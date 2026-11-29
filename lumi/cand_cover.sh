#!/bin/bash
#SBATCH --account=project_462001611
#SBATCH --partition=small
#SBATCH --nodes=1 --ntasks-per-node=1 --cpus-per-task=128 --mem=100G
#SBATCH --time=03:00:00
#SBATCH --job-name=cand-cover
#SBATCH --output=logs/cand_cover_%j.out
# Candidate coverage, CPU only (eval/cand_cover.py, go/lexmem_simrack MODE=cover): every legal play simulated with the
# opponent's true kept tiles; is the best play ever outside the teacher's top 100 by static equity, and by how much?
# Env: NPOS (default all) WORKERS (default cpus - 8) ITERS1 (stage 1, default 300) ITERS (stage 2, default 3000)
# ITERS3 (stage 3, default 6000) ITERSE (stage 3 rollouts to the end of the game, default 1000; 0 = off) COVER_MAX PREFIX.
PROJ=/scratch/project_462001611/scrabble-lexmem; M=/scratch/project_462001611/macondo; cd $PROJ || exit 1
W=${WORKERS:-$((SLURM_CPUS_PER_TASK - 8))}; export PREFIX=${PREFIX:-cover}
/usr/bin/python3 eval/cand_cover.py prep || exit 1
(cd $M && MODE=cover WORKERS=$W ITERS1=${ITERS1:-300} ITERS=${ITERS:-3000} ITERS3=${ITERS3:-6000} ITERSE=${ITERSE:-1000} \
  COVER_MAX=${COVER_MAX:-2000} ./bin/lexmem_simrack < $PROJ/data/${PREFIX}_in.jsonl 2> $PROJ/logs/${PREFIX}_${SLURM_JOB_ID}.err) \
  > data/${PREFIX}_out.jsonl || exit 1
echo "[cover] $(tail -1 logs/${PREFIX}_${SLURM_JOB_ID}.err)"
/usr/bin/python3 eval/cand_cover.py analyze || exit 1
echo "=== CAND COVER DONE"
