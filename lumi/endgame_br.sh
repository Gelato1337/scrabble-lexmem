#!/bin/bash
#SBATCH --account=project_462001611
#SBATCH --partition=small
#SBATCH --nodes=1 --ntasks-per-node=1 --cpus-per-task=128 --mem=200G
#SBATCH --time=03:00:00
#SBATCH --job-name=endgame-br
#SBATCH --output=logs/endgame_br_%j.out
# Best response to HastyBot's known policy vs Macondo's solvers in the endgame, CPU only (go/lexmem_br, eval/endgame_br.py).
# Macondo's endgame solver has one transposition table per process, so the positions are split over WORKERS processes with
# one position at a time each (GOMEMLIMIT 1GiB each: the table takes its minimum, 2^24 entries = 256 MB).
# Env: NG7 (games for empty-bag positions, default 3000) NG8 (games for one-in-the-bag positions, default 0 = skipped: every
# playout needs full 7-against-7 endgame solves, many minutes of CPU per position) SECS (solver seconds per move, default 20)
# K7 / K8 (first moves tried, best first by static equity, + the solver's own move: default 20 with an empty bag (all legal
# moves, K7=0, ran out of 3 h with 2000 positions on 120 processes: job 24138244), 10 with one tile in the bag, where every
# move is played out for each of the 8 possible bag tiles) NPOS / NPOS7 / NPOS8 (first n positions only) WORKERS (processes, default cpus - 8)
# PREFIX (default br). Per-process outputs stay in data/<PREFIX>_parts_<job>/.
PROJ=/scratch/project_462001611/scrabble-lexmem; M=/scratch/project_462001611/macondo; cd $PROJ || exit 1
W=${WORKERS:-$((SLURM_CPUS_PER_TASK - 8))}; P=${PREFIX:-br}
T=$PROJ/data/${P}_parts_$SLURM_JOB_ID; mkdir -p $T   # on scratch, written line by line: a time-out keeps what is done
for U in 7 8; do
  if [ $U = 7 ]; then NG=${NG7:-3000}; K=${K7:-20}; NP=${NPOS7:-${NPOS:-100000}}; else NG=${NG8:-0}; K=${K8:-10}; NP=${NPOS8:-${NPOS:-100000}}; fi
  [ "$NG" = 0 ] && continue
  (cd $M && MODE=gen UNSEEN=$U NGAMES=$NG SEED=900000 ./bin/lexmem_br 2>/dev/null) | head -$NP > data/${P}${U}_in.jsonl || exit 1
  echo "[gen] unseen $U: $(wc -l < data/${P}${U}_in.jsonl) positions"
  rm -f $T/part_*; split -n r/$W -d -a 3 data/${P}${U}_in.jsonl $T/part_
  for f in $T/part_*; do
    (cd $M && K=$K SECS=${SECS:-20} GOMEMLIMIT=1GiB ./bin/lexmem_br < $f 2>> $PROJ/logs/${P}${U}_${SLURM_JOB_ID}.err > $f.out) &
  done
  wait
  cat $T/part_*.out > data/${P}${U}_out.jsonl
  echo "[br] unseen $U: $(wc -l < data/${P}${U}_out.jsonl) positions, $(grep -c '"err"' data/${P}${U}_out.jsonl) errors"
done
/usr/bin/python3 eval/endgame_br.py analyze data/${P}7_out.jsonl $(ls data/${P}8_out.jsonl 2>/dev/null)
echo "=== ENDGAME BR DONE"
