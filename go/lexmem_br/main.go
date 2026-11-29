// lexmem_br: does playing the BEST RESPONSE to the opponent's known policy beat Macondo's solvers in the endgame?
// Macondo's endgame solver (SIMMING_BOT with an empty bag) is a minimax search: it assumes the opponent replies perfectly.
// Our opponent, HastyBot, always plays its highest-equity move (with Macondo's endgame adjustment when the bag is empty), so
// with an empty bag (both racks known) the rest of the game is a deterministic function of our moves. For every candidate
// first move we play the game out: our later moves by the solver, the opponent's by HastyBot -> final spread. The best of
// these ("one-step best response") vs the solver's own first move measures what modelling the opponent is worth here.
// With one tile in the bag (8 unseen) the same is done for every split of the unseen tiles into the bag tile and the
// opponent's rack (equal weights): our first move then the playout, averaged over the splits; the baseline is SIMMING_BOT's
// own first move (Macondo's pre-endgame solver), also averaged over the splits.
//
//	MODE=gen  NGAMES HastyBot-vs-HastyBot games from SEED (bags seeded as lexmem_search); for every game the first position
//	          with an empty bag (UNSEEN=7: at most 7 unseen) or with exactly 8 unseen (UNSEEN=8), from the side of the player on
//	          turn -> stdout {"id", "cgp" (both racks), "unseen"}
//	MODE=br   stdin positions -> {"id", "solver" (SIMMING_BOT's first move), "base" (its mean final spread), "cands":
//	          [{"p", "sp" mean final spread, "win" share of splits won (ties 1/2)}] (K first moves best first by static
//	          equity, K=0: all; the solver's move is added when not among them; sorted by win, then spread), "nsplit", "trueb" / "truer" (final spread on the true split of
//	          the solver's move / of the best response)}
//
// Env: MODE, NGAMES (default 1000), SEED (777000), UNSEEN (7), K (0), SECS (solver seconds per move, default 20).
// One position at a time per process (the endgame solver's transposition table is global): parallelise with processes.
package main

import (
	"bufio"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/domino14/word-golib/tilemapping"
	"github.com/rs/zerolog"

	"github.com/domino14/macondo/ai/bot"
	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/cgp"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
)

var (
	cfg   *config.Config
	conf  *bot.BotConfig
	rules *game.GameRules
	secs  float64
)

func envI(k string, d int) int {
	if v, err := strconv.Atoi(os.Getenv(k)); err == nil {
		return v
	}
	return d
}

func letter(ml tilemapping.MachineLetter) byte {
	if ml == 0 {
		return '?'
	}
	if ml.IsBlanked() {
		return byte('a' + int(ml.Unblank()) - 1)
	}
	return byte('A' + int(ml) - 1)
}

func rackStr(mw []tilemapping.MachineLetter) string {
	var sb strings.Builder
	for _, t := range mw {
		sb.WriteByte(letter(t))
	}
	return sb.String()
}

func boardRows(g *game.Game) string {
	bd := g.Board()
	rows := make([]string, 15)
	for r := 0; r < 15; r++ {
		var sb strings.Builder
		run := 0
		for c := 0; c < 15; c++ {
			ml := bd.GetLetter(r, c)
			if ml == 0 {
				run++
				continue
			}
			if run > 0 {
				sb.WriteString(strconv.Itoa(run))
				run = 0
			}
			sb.WriteByte(letter(ml))
		}
		if run > 0 {
			sb.WriteString(strconv.Itoa(run))
		}
		rows[r] = sb.String()
	}
	return strings.Join(rows, "/")
}

func cgpOf(g *game.Game, myRack, oppRack string) string {
	me := g.PlayerOnTurn()
	return fmt.Sprintf("%s %s/%s %d/%d %d lex NWL23;", boardRows(g), myRack, oppRack, g.PointsFor(me), g.PointsFor(1-me), g.ScorelessTurns())
}

func desc(m *move.Move) string { return strings.TrimSpace(m.ShortDescription()) }

func hasty(g *game.Game) *move.Move {
	tp, err := bot.NewBotTurnPlayerFromGame(g.Copy(), conf, pb.BotRequest_HASTY_BOT)
	if err != nil {
		panic(err)
	}
	return tp.GenerateMoves(1)[0]
}

// solver: SIMMING_BOT's move; when its endgame search would have fewer than 2 plies (one tile each, say) Macondo refuses,
// and the move is HastyBot's (the static best with the endgame adjustment, which is exact at one ply)
func solver(g *game.Game) (m *move.Move) {
	defer func() {
		if r := recover(); r != nil {
			if !strings.Contains(fmt.Sprint(r), "at least 2 plies") {
				panic(r)
			}
			m = hasty(g)
		}
	}()
	tp, err := bot.NewBotTurnPlayerFromGame(g.Copy(), conf, pb.BotRequest_SIMMING_BOT)
	if err != nil {
		panic(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Duration(secs*float64(time.Second)))
	defer cancel()
	m, err = tp.BestPlay(ctx)
	if err != nil {
		panic(err)
	}
	return m
}

// playout: the rest of the game from g, our moves by the solver, the opponent's by HastyBot -> our final spread
func playout(g *game.Game, me int) int {
	for n := 0; g.Playing() != pb.PlayState_GAME_OVER && n < 60; n++ {
		var m *move.Move
		if g.PlayerOnTurn() == me {
			m = solver(g)
		} else {
			m = hasty(g)
		}
		if err := g.PlayMove(m, false, 0); err != nil {
			panic(err)
		}
	}
	return g.PointsFor(me) - g.PointsFor(1-me)
}

func legal(g *game.Game, k int) []*move.Move {
	tp, err := bot.NewBotTurnPlayerFromGame(g.Copy(), conf, pb.BotRequest_HASTY_BOT)
	if err != nil {
		panic(err)
	}
	n := k
	if n <= 0 {
		n = 1 << 20
	}
	return tp.GenerateMoves(n)
}

func parse(s string) *game.Game {
	pg, err := cgp.ParseCGP(cfg, s)
	if err != nil {
		panic(err)
	}
	pg.RecalculateBoard()
	pg.SetBackupMode(game.InteractiveGameplayMode)
	pg.SetStateStackLength(1)
	return pg.Game
}

type In struct {
	ID     int    `json:"id"`
	CGP    string `json:"cgp"`
	Unseen int    `json:"unseen"`
}

type Cand struct {
	P   string  `json:"p"`
	SP  float64 `json:"sp"`
	Win float64 `json:"win"`
}

type Out struct {
	ID     int     `json:"id"`
	Solver string  `json:"solver,omitempty"`
	Base   float64 `json:"base"`
	BaseW  float64 `json:"basew"`
	TrueB  int     `json:"trueb"`
	TrueR  int     `json:"truer"`
	NSplit int     `json:"nsplit"`
	Cands  []Cand  `json:"cands,omitempty"`
	Secs   float64 `json:"secs"`
	Err    string  `json:"err,omitempty"`
}

func winOf(sp int) float64 {
	if sp > 0 {
		return 1
	}
	if sp == 0 {
		return 0.5
	}
	return 0
}

// splits: the full-information games consistent with the position (one tile in the bag: one per unseen tile)
func splits(x In) []string {
	f := strings.Fields(x.CGP)
	racks := strings.Split(f[1], "/")
	if x.Unseen <= 7 {
		return []string{x.CGP}
	}
	opp := racks[1] // the true opponent rack + bag tile are the unseen tiles; build every split
	g := parse(x.CGP)
	bagTiles := rackStr(g.Bag().Peek())
	unseen := opp + bagTiles
	var out []string
	seen := map[string]bool{}
	for i := range unseen {
		r := []byte(unseen[:i] + unseen[i+1:])
		sort.Slice(r, func(a, b int) bool { return r[a] < r[b] })
		key := string(r) + "|" + string(unseen[i])
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, strings.Join(append([]string{f[0], racks[0] + "/" + string(r)}, f[2:]...), " "))
	}
	return out
}

func br(x In, k int) (o Out) {
	o.ID = x.ID
	defer func() {
		if r := recover(); r != nil {
			o.Err = fmt.Sprintf("panic: %v", r)
		}
	}()
	t0 := time.Now()
	sps := splits(x)
	o.NSplit = len(sps)
	games := make([]*game.Game, len(sps))
	for i, s := range sps {
		games[i] = parse(s)
	}
	me := games[0].PlayerOnTurn()
	// baseline: SIMMING_BOT's first move, chosen without knowing the split (it sees our rack only), then the playout
	view := parse(strings.Join(append([]string{strings.Fields(x.CGP)[0], strings.Split(strings.Fields(x.CGP)[1], "/")[0] + "/"}, strings.Fields(x.CGP)[2:]...), " "))
	first := solver(view)
	o.Solver = desc(first)
	byDesc := func(g *game.Game, d string) *move.Move {
		for _, m := range legal(g, 0) {
			if desc(m) == d {
				return m
			}
		}
		if d == "(Pass)" {
			return move.NewPassMove(g.RackFor(g.PlayerOnTurn()).TilesOn(), g.Alphabet())
		}
		panic("move not found: " + d)
	}
	run := func(d string) (float64, float64) {
		sum, win := 0.0, 0.0
		for _, g := range games {
			gc := g.Copy()
			if err := gc.PlayMove(byDesc(gc, d), false, 0); err != nil {
				panic(err)
			}
			sp := playout(gc, me)
			sum += float64(sp)
			win += winOf(sp)
		}
		return sum / float64(len(games)), win / float64(len(games))
	}
	o.Base, o.BaseW = run(o.Solver)
	cands, hasSolver := legal(games[0], k), false
	for _, m := range cands {
		hasSolver = hasSolver || desc(m) == o.Solver
	}
	if !hasSolver { // the solver's own move is always a candidate, so the best response is never worse than the solver
		cands = append(cands, byDesc(games[0], o.Solver))
	}
	for _, m := range cands {
		d := desc(m)
		sp, w := run(d)
		o.Cands = append(o.Cands, Cand{P: d, SP: sp, Win: w})
	}
	sort.Slice(o.Cands, func(i, j int) bool {
		if o.Cands[i].Win != o.Cands[j].Win {
			return o.Cands[i].Win > o.Cands[j].Win
		}
		return o.Cands[i].SP > o.Cands[j].SP
	})
	// on the true split (the position as generated): final spread of the solver's move and of the best response
	tg := parse(x.CGP)
	for i, d := range []string{o.Solver, o.Cands[0].P} {
		gc := tg.Copy()
		if err := gc.PlayMove(byDesc(gc, d), false, 0); err != nil {
			panic(err)
		}
		if sp := playout(gc, me); i == 0 {
			o.TrueB = sp
		} else {
			o.TrueR = sp
		}
	}
	o.Secs = time.Since(t0).Seconds()
	return
}

func gen(n int, seed0 int64, unseenWant int, w *bufio.Writer) {
	g, err := game.NewGame(rules, []*pb.PlayerInfo{{Nickname: "p1", RealName: "p1"}, {Nickname: "p2", RealName: "p2"}})
	if err != nil {
		panic(err)
	}
	for gi := 0; gi < n; gi++ {
		var sd [32]byte
		binary.LittleEndian.PutUint64(sd[:], uint64(seed0+int64(gi)))
		g.SeedBag(sd)
		g.StartGame()
		g.SetBackupMode(game.InteractiveGameplayMode)
		g.SetStateStackLength(1)
		for g.Playing() != pb.PlayState_GAME_OVER {
			me := g.PlayerOnTurn()
			unseen := g.Bag().TilesRemaining() + int(g.RackFor(1-me).NumTiles())
			hit := (unseenWant <= 7 && g.Bag().TilesRemaining() == 0) || (unseenWant == 8 && unseen == 8)
			if hit {
				b, _ := json.Marshal(In{ID: gi, CGP: cgpOf(g, rackStr(g.RackFor(me).TilesOn()), rackStr(g.RackFor(1-me).TilesOn())), Unseen: unseen})
				w.Write(b)
				w.WriteByte('\n')
				break
			}
			if unseen < unseenWant { // passed the point without hitting it
				break
			}
			if err := g.PlayMove(hasty(g), false, 0); err != nil {
				panic(err)
			}
		}
	}
}

func main() {
	zerolog.SetGlobalLevel(zerolog.ErrorLevel)
	ex, _ := os.Executable()
	cfg = &config.Config{}
	cfg.Load(nil)
	cfg.AdjustRelativePaths(filepath.Dir(ex))
	conf = &bot.BotConfig{Config: *cfg, SimThreads: 1}
	var err error
	rules, err = game.NewBasicGameRules(cfg, "NWL23", board.CrosswordGameLayout, "English", game.CrossScoreAndSet, game.VarClassic)
	if err != nil {
		panic(err)
	}
	secs = float64(envI("SECS", 20))
	w := bufio.NewWriter(os.Stdout)
	defer w.Flush()
	if os.Getenv("MODE") == "gen" {
		gen(envI("NGAMES", 1000), int64(envI("SEED", 777000)), envI("UNSEEN", 7), w)
		return
	}
	// One position at a time: Macondo's endgame solver keeps ONE transposition table per process (a global), so solves in
	// parallel goroutines overwrite each other's table (job 24134653: every position failed). Run several processes instead.
	k, W := envI("K", 0), 1
	in, outc := make(chan In, 64), make(chan Out, 64)
	var wg sync.WaitGroup
	for i := 0; i < W; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for x := range in {
				outc <- br(x, k)
			}
		}()
	}
	go func() { wg.Wait(); close(outc) }()
	go func() {
		sc := bufio.NewScanner(os.Stdin)
		sc.Buffer(make([]byte, 1<<20), 1<<22)
		for sc.Scan() {
			var x In
			if json.Unmarshal(sc.Bytes(), &x) == nil {
				in <- x
			}
		}
		close(in)
	}()
	for o := range outc {
		b, _ := json.Marshal(o)
		w.Write(b)
		w.WriteByte('\n')
		w.Flush()
	}
}
