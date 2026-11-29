#!/bin/bash
#SBATCH --account=project_462001611
#SBATCH --partition=small
#SBATCH --nodes=1 --ntasks-per-node=1 --cpus-per-task=128 --mem=200G
#SBATCH --time=03:00:00
#SBATCH --job-name=endgame-br
#SBATCH --output=logs/endgame_br_%j.out
# Best response to HastyBot's known policy vs Macondo's solvers in the endgame, CPU only (go/lexmem_br, eval/endgame_br.py).
# Env: NG7 (games for empty-bag positions, default 3000) NG8 (games for one-in-the-bag positions, default 0 = skipped: every
# playout needs full 7-against-7 endgame solves, many minutes of CPU per position) SECS
# (solver seconds per move, default 20) K7 / K8 (first moves tried: 0 = all legal (default with an empty bag); 10 with one tile
# in the bag, where every move is played out for each of the 8 possible bag tiles) WORKERS (default cpus - 8) PREFIX (br).
PROJ=/scratch/project_462001611/scrabble-lexmem; M=/scratch/project_462001611/macondo; cd $PROJ || exit 1
W=${WORKERS:-$((SLURM_CPUS_PER_TASK - 8))}; P=${PREFIX:-br}
for U in 7 8; do
  if [ $U = 7 ]; then NG=${NG7:-3000}; K=${K7:-0}; else NG=${NG8:-0}; K=${K8:-10}; fi
  [ "$NG" = 0 ] && continue
  (cd $M && MODE=gen UNSEEN=$U NGAMES=$NG SEED=900000 ./bin/lexmem_br 2>/dev/null) > data/${P}${U}_in.jsonl || exit 1
  echo "[gen] unseen $U: $(wc -l < data/${P}${U}_in.jsonl) positions"
  (cd $M && K=$K SECS=${SECS:-20} WORKERS=$W GOMEMLIMIT=1GiB ./bin/lexmem_br < $PROJ/data/${P}${U}_in.jsonl 2> $PROJ/logs/${P}${U}_${SLURM_JOB_ID}.err) > data/${P}${U}_out.jsonl || exit 1
done
/usr/bin/python3 eval/endgame_br.py analyze data/${P}7_out.jsonl $(ls data/${P}8_out.jsonl 2>/dev/null)
echo "=== ENDGAME BR DONE"
