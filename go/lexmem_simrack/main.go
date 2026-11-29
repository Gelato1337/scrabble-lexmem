// lexmem_simrack: does modelling the opponent's rack change what Macondo's simulator plays, and is the change better?
// Each position is simulated exactly as SIMMING_BOT does it (ai/bot LexmemSim = the set-up of nonEndgameBest: the top 100
// plays by static equity, 2 plies, or the number of unseen tiles when 9-14 are unseen, Stop99, one thread); the only thing
// that varies is where the opponent's rack comes from in each iteration:
//
//	no "okeep"     a uniform rack from the tiles unseen to the mover (SIMMING_BOT as it is)
//	"okeep": [..]  kept tiles drawn from this list (equal weights; repeat a rack to weight it) + a refill from the bag:
//	               posterior samples of an inference method, or the one true kept rack (perfect inference)
//
// stdin: one JSON per line {"id", "cgp" (mover on turn, its rack only), "okeep"?, "plays"? (MODE=eval)}; the files
// data/planinf_<cond>.jsonl of eval/plan_infer.py have this form. stdout: one JSON per line.
//
//	MODE=choose (default): SECS seconds per position (default 10) -> "best", "iters", the top CANDS plays by win probability
//	               ("p" play, "w" win probability, "e" equity, "n" iterations).
//	MODE=eval:     exactly ITERS iterations (default 4000) over the plays in "plays" only, no stopping rule, nothing pruned
//	               -> every play's "w" / "e"; plays not among the top 100 are listed in "miss". Every play of an iteration
//	               meets the same opponent rack and bag order, so differences between plays are paired.
//
// "plies": 0 = at most 8 tiles unseen: SIMMING_BOT hands the position to its pre-endgame / endgame solver and samples no
// rack, so the position is skipped (no difference between rack sources there).
// PLIES=n: simulate n plies after the candidate play wherever SIMMING_BOT would simulate fewer (4, 6: deeper lookahead with
// the same static rollouts and leaf; 99: every rollout runs to the end of the game, so the value is the game's result).
//
//	MODE=cover:    candidate coverage: are better plays hiding outside SIMMING_BOT's top 100? Three stages, every one a
//	               fresh simulation (the game of a CGP is unseeded, so each stage draws new racks and bags: a play's value in a
//	               later stage is not biased by its having been selected in an earlier one):
//	               1. every legal play (up to COVER_MAX by static equity, default 2000), ITERS1 iterations (default 300);
//	               2. the TOP2 best of stage 1 (default 24) + the COVER_IN best of stage 1 among the top 100 by static equity
//	                  (default 8) + "plays", ITERS iterations;
//	               3. the stage-2 best among the top 100 ("in"), the stage-2 best of all ("all") and "plays", ITERS3
//	                  iterations (default 6000); with ITERSE > 0 (default 0) also ITERSE iterations of rollouts to the end
//	                  of the game.
//	               -> "nall" (legal plays simulated), "cover": per stage-2 play "p", "r" (rank by static equity, 1 = best;
//	               <= 100 = inside SIMMING_BOT's list), "s" score, "t" tiles played, "x" exchange, "eq" static equity,
//	               "w1" / "w2" / "e2" win probability and equity of stages 1 and 2, "w3" / "e3" / "we" of stage 3 (stage-3
//	               plays only), "k" ("in", "all", "in,all", "" ).
//
// Env: MODE SECS ITERS CANDS (default 5) WORKERS (default 8; one single-threaded simulation each) PLIES
// ITERS1 ITERS3 ITERSE COVER_MAX TOP2 COVER_IN (MODE=cover), EVALALL=1 (MODE=eval: "plays" may be any legal play).
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/domino14/word-golib/tilemapping"
	"github.com/rs/zerolog"

	"github.com/domino14/macondo/ai/bot"
	"github.com/domino14/macondo/cgp"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/montecarlo"
	"github.com/domino14/macondo/move"
)

type In struct {
	ID    int      `json:"id"`
	CGP   string   `json:"cgp"`
	OKeep []string `json:"okeep,omitempty"`
	Plays []string `json:"plays,omitempty"`
}

type Cand struct {
	P string  `json:"p"`
	W float64 `json:"w"`
	E float64 `json:"e"`
	N int     `json:"n"`
}

type Out struct {
	ID     int      `json:"id"`
	Plies  int      `json:"plies"`
	Best   string   `json:"best,omitempty"`
	Iters  int      `json:"iters,omitempty"`
	NMoves int      `json:"nmoves,omitempty"`
	NKeep  int      `json:"nkeep,omitempty"`
	Cands  []Cand   `json:"cands,omitempty"`
	Miss   []string `json:"miss,omitempty"`
	NAll   int      `json:"nall,omitempty"`
	Cover  []CovP   `json:"cover,omitempty"`
	Secs   float64  `json:"secs,omitempty"`
	Err    string   `json:"err,omitempty"`
}

type CovP struct {
	P  string  `json:"p"`
	R  int     `json:"r"`
	S  int     `json:"s"`
	T  int     `json:"t"`
	X  bool    `json:"x,omitempty"`
	EQ float64 `json:"eq"`
	W1 float64 `json:"w1"`
	W2 float64 `json:"w2"`
	E2 float64 `json:"e2"`
	W3 float64 `json:"w3,omitempty"`
	E3 float64 `json:"e3,omitempty"`
	WE float64 `json:"we,omitempty"`
	K  string  `json:"k,omitempty"`
}

var coverMax, iters1, iters3, itersE, top2, coverIn int
var evalAll bool // EVALALL=1: MODE=eval finds "plays" among all legal plays, not only the top 100

func desc(m *move.Move) string { return strings.TrimSpace(m.ShortDescription()) }

// winEq: win probability and equity of every play of the last simulation.
func winEq(tp *bot.BotTurnPlayer) (map[string][2]float64, []string) {
	st, order := map[string][2]float64{}, []string{}
	for _, sp := range tp.Simmer().PlaysByWinProb().PlaysNoLock() {
		d := desc(sp.Move())
		st[d] = [2]float64{sp.WinProb(), sp.EquityMean()}
		order = append(order, d)
	}
	return st, order
}

// cover: MODE=cover (see the header).
func cover(tp *bot.BotTurnPlayer, in In, out *Out, racks []montecarlo.InferredRack, iters int) error {
	all := tp.GenerateMoves(coverMax)
	out.NAll = len(all)
	rank, byDesc := map[string]int{}, map[string]*move.Move{}
	for i, m := range all {
		rank[desc(m)], byDesc[desc(m)] = i+1, m
	}
	if err := tp.LexmemSim(context.Background(), out.Plies, all, racks, iters1); err != nil {
		return err
	}
	s1, order := winEq(tp)
	sel := map[string]bool{}
	nTop, nIn := 0, 0
	for _, d := range order {
		if nTop < top2 {
			sel[d] = true
			nTop++
		}
		if rank[d] <= 100 && nIn < coverIn {
			sel[d] = true
			nIn++
		}
	}
	given := []string{}
	for _, want := range in.Plays {
		if _, ok := byDesc[want]; ok {
			sel[want] = true
			given = append(given, want)
		} else {
			out.Miss = append(out.Miss, want)
		}
	}
	pick := func(set map[string]bool) []*move.Move { // in static-equity order, so runs do not depend on map order
		var ms []*move.Move
		for _, m := range all {
			if set[desc(m)] {
				ms = append(ms, m)
			}
		}
		return ms
	}
	if err := tp.LexmemSim(context.Background(), out.Plies, pick(sel), racks, iters); err != nil {
		return err
	}
	s2, order2 := winEq(tp)
	kind := map[string]string{}
	for _, d := range order2 {
		if rank[d] <= 100 {
			kind[d] = "in"
			break
		}
	}
	if k := kind[order2[0]]; k != "" {
		kind[order2[0]] = k + ",all"
	} else {
		kind[order2[0]] = "all"
	}
	sel3 := map[string]bool{}
	for d := range kind {
		sel3[d] = true
	}
	for _, d := range given {
		sel3[d] = true
	}
	if err := tp.LexmemSim(context.Background(), out.Plies, pick(sel3), racks, iters3); err != nil {
		return err
	}
	s3, _ := winEq(tp)
	sE := map[string][2]float64{}
	if itersE > 0 {
		if err := tp.LexmemSim(context.Background(), 99, pick(sel3), racks, itersE); err != nil {
			return err
		}
		sE, _ = winEq(tp)
	}
	for _, m := range pick(sel) {
		d := desc(m)
		c := CovP{P: d, R: rank[d], S: m.Score(), T: m.TilesPlayed(), X: m.Action() == move.MoveTypeExchange, EQ: m.Equity(),
			W1: s1[d][0], W2: s2[d][0], E2: s2[d][1], K: kind[d]}
		if sel3[d] {
			c.W3, c.E3, c.WE = s3[d][0], s3[d][1], sE[d][0]
		}
		out.Cover = append(out.Cover, c)
	}
	return nil
}

func envI(k string, d int) int {
	if v, err := strconv.Atoi(os.Getenv(k)); err == nil {
		return v
	}
	return d
}

func run(conf *bot.BotConfig, in In, mode string, secs float64, iters, ncand, plies int) (out Out) {
	eval := mode == "eval"
	out.ID = in.ID
	defer func() {
		if r := recover(); r != nil {
			out.Err = fmt.Sprintf("panic: %v", r)
		}
	}()
	pg, err := cgp.ParseCGP(&conf.Config, in.CGP)
	if err != nil {
		out.Err = err.Error()
		return
	}
	pg.RecalculateBoard()
	pg.SetBackupMode(game.InteractiveGameplayMode)
	pg.SetStateStackLength(1)
	tp, err := bot.NewBotTurnPlayerFromGame(pg.Game, conf, pb.BotRequest_SIMMING_BOT)
	if err != nil {
		out.Err = err.Error()
		return
	}
	out.Plies = tp.LexmemSimPlies()
	if out.Plies == 0 {
		return
	}
	if plies > out.Plies {
		out.Plies = plies
	}
	var racks []montecarlo.InferredRack
	for _, k := range in.OKeep {
		mls, err := tilemapping.ToMachineLetters(k, pg.Alphabet())
		if err != nil {
			out.Err = "okeep: " + err.Error()
			return
		}
		racks = append(racks, montecarlo.InferredRack{Leave: mls, Weight: 1})
	}
	out.NKeep = len(racks)
	if mode == "cover" {
		t0 := time.Now()
		if err := cover(tp, in, &out, racks, iters); err != nil {
			out.Err = err.Error()
		}
		out.Secs = time.Since(t0).Seconds()
		return
	}
	moves := tp.GenerateMoves(100) // SIMMING_BOT's candidate list
	if eval && evalAll {
		moves = tp.GenerateMoves(1 << 20) // every legal play can be evaluated
	}
	out.NMoves = len(moves)
	t0 := time.Now()
	if eval {
		var sel []*move.Move
		for _, want := range in.Plays {
			found := false
			for _, m := range moves {
				if strings.TrimSpace(m.ShortDescription()) == want {
					sel, found = append(sel, m), true
					break
				}
			}
			if !found {
				out.Miss = append(out.Miss, want)
			}
		}
		if len(sel) == 0 {
			return
		}
		err = tp.LexmemSim(context.Background(), out.Plies, sel, racks, iters)
	} else {
		ctx, cancel := context.WithTimeout(context.Background(), time.Duration(secs*float64(time.Second)))
		err = tp.LexmemSim(ctx, out.Plies, moves, racks, 0)
		cancel()
	}
	if err != nil {
		out.Err = err.Error()
		return
	}
	out.Secs = time.Since(t0).Seconds()
	sm := tp.Simmer()
	out.Iters = sm.Iterations()
	if !eval {
		out.Best = strings.TrimSpace(sm.WinningPlay().Move().ShortDescription())
	}
	for i, sp := range sm.PlaysByWinProb().PlaysNoLock() {
		if !eval && i >= ncand {
			break
		}
		out.Cands = append(out.Cands, Cand{P: strings.TrimSpace(sp.Move().ShortDescription()), W: sp.WinProb(), E: sp.EquityMean(), N: sp.WinProbIterations()})
	}
	return
}

func main() {
	zerolog.SetGlobalLevel(zerolog.ErrorLevel)
	ex, _ := os.Executable()
	cfg := &config.Config{}
	cfg.Load(os.Args[1:])
	cfg.AdjustRelativePaths(filepath.Dir(ex))
	conf := &bot.BotConfig{Config: *cfg, SimThreads: 1} // one shared config, built before the workers start (Config holds a lock)
	mode := os.Getenv("MODE")
	coverMax, iters1, iters3, itersE = envI("COVER_MAX", 2000), envI("ITERS1", 300), envI("ITERS3", 6000), envI("ITERSE", 0)
	top2, coverIn = envI("TOP2", 24), envI("COVER_IN", 8)
	evalAll = os.Getenv("EVALALL") == "1"
	secs := 10.0
	if v, err := strconv.ParseFloat(os.Getenv("SECS"), 64); err == nil {
		secs = v
	}
	iters, ncand, W, plies := envI("ITERS", 4000), envI("CANDS", 5), envI("WORKERS", 8), envI("PLIES", 0)
	in := make(chan In, 1024)
	outc := make(chan Out, 1024)
	var wg sync.WaitGroup
	for w := 0; w < W; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for x := range in {
				outc <- run(conf, x, mode, secs, iters, ncand, plies)
			}
		}()
	}
	go func() { wg.Wait(); close(outc) }()
	go func() {
		sc := bufio.NewScanner(os.Stdin)
		sc.Buffer(make([]byte, 1<<22), 1<<22)
		for sc.Scan() {
			var x In
			if err := json.Unmarshal(sc.Bytes(), &x); err != nil {
				fmt.Fprintf(os.Stderr, "bad line: %v\n", err)
				continue
			}
			in <- x
		}
		close(in)
	}()
	w := bufio.NewWriter(os.Stdout)
	defer w.Flush()
	n, nsim, nerr, its := 0, 0, 0, 0
	for o := range outc {
		b, _ := json.Marshal(o)
		w.Write(b)
		w.WriteByte('\n')
		n++
		if o.Err != "" {
			nerr++
		} else if o.Plies > 0 {
			nsim++
			its += o.Iters
		}
	}
	mean := 0
	if nsim > 0 {
		mean = its / nsim
	}
	fmt.Fprintf(os.Stderr, "%d positions: %d simulated (mean %d iterations), %d solver stage, %d errors\n", n, nsim, mean, n-nsim-nerr, nerr)
}
