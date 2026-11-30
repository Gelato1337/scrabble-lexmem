// lexmem_llm: a small Macondo service for the LLM experiments of scrabble-lexmem (eval/llm_reason.py, eval/llm_games.py).
// One JSON request per stdin line, one JSON reply per stdout line ("err" set on failure).
//
//	{"op":"moves","cgp":C,"n":N}        legal plays of the player on turn, best first by static equity (all when N = 0)
//	                                    -> "nall", "moves": [{"p" Macondo notation, "c" coordinates, "w" whole word, "s" score,
//	                                    "eq" static equity, "lv" leave, "t" tiles played, "x" exchange}]
//	{"op":"find","cgp":C,"move":M}      the legal play written as M -> "ok", "p", "s", "eq", "lv", "t" (or "err"). M is
//	                                    coordinates + the whole word ("8H WORD", "H8 WORD"; letters already on the board
//	                                    included, optionally in parentheses; lowercase = a blank), "exch ABC" / "exchange
//	                                    ABC" ('?' = blank), or "pass". Several blank choices: the exact case wins, then equity.
//	{"op":"sim","cgp":C,"secs":S,"cands":K,"okeep":[..]}
//	                                    SIMMING_BOT's simulation (the top 100 plays by static equity; 2 plies, or the number of
//	                                    unseen tiles when 9-14 are unseen; Stop99; THREADS threads) for S seconds; okeep as in
//	                                    lexmem_simrack -> "best", "iters", "plies", "cands": [{"p","w","e","n","s","lv","ig"}].
//	                                    At most 8 unseen tiles: no simulation; SIMMING_BOT's own endgame / pre-endgame solver
//	                                    plays ("best", "solver": true).
//	{"op":"evalsim","cgp":C,"plays":[M..],"iters":N,"kept":[..]}
//	                                    the simulation of SIMMING_BOT (its plies) over exactly these plays (written as in
//	                                    "find"), N iterations each, no pruning, the plays of an iteration share racks and bags;
//	                                    "kept": the opponent's kept tiles are drawn from this list (+ a refill) instead of a
//	                                    uniform rack -> "evals": [{"p","w","e","n","s","lv"}] in the order given, "plies"
//	{"op":"replies","cgp":C,"move":M,"n":N,"kept":[..]}
//	                                    N samples of the opponent's rack (kept tiles from "kept" in turn, or none, + random
//	                                    tiles from the unseen pool; all unseen tiles when at most 7 are unseen), our move
//	                                    played, then HastyBot's reply -> "replies": [{"kept","rack","p","c","w","s","t"}]
//	{"op":"new","seed":N}               a new game (bag seeded with N, as lexmem_search) -> "gid", "first" (player on turn)
//	{"op":"state","gid":G}              -> "cgp" (player on turn, own rack only), "full" (both racks), "turn" (player on
//	                                    turn), "racks", "scores", "bag", "over", "zeros"
//	{"op":"play","gid":G,"move":M}      plays M (as in "find") for the player on turn -> "p", "s", "c" + "w" (whole word) or
//	                                    "nx" (tiles exchanged)
//	{"op":"bot","gid":G,"code":B,"secs":S}
//	                                    the move bot B plays for the player on turn, played: HASTY_BOT (sees both racks, as in
//	                                    Macondo's autoplay) or SIMMING_BOT (sees its own rack only) -> "p", "s"
//
// Env: THREADS (simulation threads, default 4). Data: Macondo's data directory next to bin/.
package main

import (
	"bufio"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/domino14/word-golib/tilemapping"
	"github.com/rs/zerolog"

	"github.com/domino14/macondo/ai/bot"
	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/cgp"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/montecarlo"
	"github.com/domino14/macondo/move"
)

type Req struct {
	Op    string   `json:"op"`
	CGP   string   `json:"cgp"`
	N     int      `json:"n"`
	Move  string   `json:"move"`
	Secs  float64  `json:"secs"`
	Cands int      `json:"cands"`
	OKeep []string `json:"okeep"`
	Seed  int64    `json:"seed"`
	GID   int      `json:"gid"`
	Code  string   `json:"code"`
	Plays []string `json:"plays"`
	Iters int      `json:"iters"`
	Kept  []string `json:"kept"`
}

type MoveOut struct {
	P  string  `json:"p"`
	C  string  `json:"c,omitempty"`
	W  string  `json:"w,omitempty"`
	S  int     `json:"s"`
	EQ float64 `json:"eq"`
	LV string  `json:"lv"`
	T  int     `json:"t"`
	X  bool    `json:"x,omitempty"`
}

type Cand struct {
	P  string  `json:"p"`
	W  float64 `json:"w"`
	E  float64 `json:"e"`
	N  int     `json:"n"`
	S  int     `json:"s"`
	LV string  `json:"lv"`
	IG bool    `json:"ig,omitempty"`
}

type Resp struct {
	Err    string    `json:"err,omitempty"`
	NAll   int       `json:"nall,omitempty"`
	Moves  []MoveOut `json:"moves,omitempty"`
	OK     bool      `json:"ok,omitempty"`
	P      string    `json:"p,omitempty"`
	S      int       `json:"s,omitempty"`
	EQ     float64   `json:"eq,omitempty"`
	LV     string    `json:"lv,omitempty"`
	T      int       `json:"t,omitempty"`
	Best   string    `json:"best,omitempty"`
	Iters  int       `json:"iters,omitempty"`
	Plies  int       `json:"plies,omitempty"`
	Solver bool      `json:"solver,omitempty"`
	Cands  []Cand    `json:"cands,omitempty"`
	GID    int       `json:"gid,omitempty"`
	First  int       `json:"first"`
	CGPOut string    `json:"cgp,omitempty"`
	Full   string    `json:"full,omitempty"`
	Turn   int       `json:"turn"`
	Racks  []string  `json:"racks,omitempty"`
	Scores []int     `json:"scores,omitempty"`
	Bag    int       `json:"bag"`
	Over   bool      `json:"over,omitempty"`
	Zeros  int       `json:"zeros"`
	Coords string    `json:"c,omitempty"`
	Word   string    `json:"w,omitempty"`
	NX     int       `json:"nx,omitempty"`
	Evals  []Cand    `json:"evals,omitempty"`
	Reps   []Reply   `json:"replies,omitempty"`
}

type Reply struct {
	Kept string `json:"kept"`
	Rack string `json:"rack"`
	P    string `json:"p"`
	C    string `json:"c,omitempty"`
	W    string `json:"w,omitempty"`
	S    int    `json:"s"`
	T    int    `json:"t"`
}

var (
	cfg     *config.Config
	conf    *bot.BotConfig
	rules   *game.GameRules
	games   = map[int]*game.Game{}
	nextGID = 1
)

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

// toCGP: the position for the player on turn; withOpp = also the opponent's rack (Macondo reads it as known)
func toCGP(g *game.Game, withOpp bool) string {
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
	me := g.PlayerOnTurn()
	opp := ""
	if withOpp {
		opp = rackStr(g.RackFor(1 - me).TilesOn())
	}
	return fmt.Sprintf("%s %s/%s %d/%d %d lex NWL23;", strings.Join(rows, "/"), rackStr(g.RackFor(me).TilesOn()), opp,
		g.PointsFor(me), g.PointsFor(1-me), g.ScorelessTurns())
}

func desc(m *move.Move) string { return strings.TrimSpace(m.ShortDescription()) }

// whole word of a tile play: played-through squares filled from the board
func wholeWord(g *game.Game, m *move.Move) string {
	r, c, vert := m.CoordsAndVertical()
	var sb strings.Builder
	for i, t := range m.Tiles() {
		rr, cc := r, c+i
		if vert {
			rr, cc = r+i, c
		}
		if t == 0 {
			t = g.Board().GetLetter(rr, cc)
		}
		sb.WriteByte(letter(t))
	}
	return sb.String()
}

func moveOut(g *game.Game, m *move.Move) MoveOut {
	o := MoveOut{P: desc(m), S: m.Score(), EQ: m.Equity(), LV: m.LeaveString(), T: m.TilesPlayed()}
	switch m.Action() {
	case move.MoveTypePlay:
		o.C = strings.Fields(o.P)[0]
		o.W = wholeWord(g, m)
	case move.MoveTypeExchange:
		o.X = true
	}
	return o
}

func turnPlayer(g *game.Game, code pb.BotRequest_BotCode) (*bot.BotTurnPlayer, error) {
	return bot.NewBotTurnPlayerFromGame(g, conf, code)
}

func parseCGP(s string) (*game.Game, error) {
	pg, err := cgp.ParseCGP(cfg, s)
	if err != nil {
		return nil, err
	}
	pg.RecalculateBoard()
	pg.SetBackupMode(game.InteractiveGameplayMode)
	pg.SetStateStackLength(1)
	return pg.Game, nil
}

// legal: every legal move of the player on turn (passes included), best first by static equity
func legal(g *game.Game) ([]*move.Move, error) {
	tp, err := turnPlayer(g.Copy(), pb.BotRequest_SIMMING_BOT)
	if err != nil {
		return nil, err
	}
	return tp.GenerateMoves(1 << 20), nil
}

var reExch = regexp.MustCompile(`(?i)^\(?\s*exch(?:ange)?\s+([A-Za-z?]+)\s*\)?$`)
var rePlay = regexp.MustCompile(`^([0-9]{1,2}[A-Oa-o]|[A-Oa-o][0-9]{1,2})\s+([A-Za-z()?.]+)$`)

func sortedUpper(s string) string {
	b := []byte(strings.ToUpper(s))
	sort.Slice(b, func(i, j int) bool { return b[i] < b[j] })
	return string(b)
}

// find: the legal move written as s (see the header)
func find(g *game.Game, s string) (*move.Move, error) {
	s = strings.TrimSpace(strings.Trim(strings.TrimSpace(s), "\"'`"))
	ms, err := legal(g)
	if err != nil {
		return nil, err
	}
	if strings.EqualFold(s, "pass") || strings.EqualFold(s, "(pass)") {
		return move.NewPassMove(g.RackFor(g.PlayerOnTurn()).TilesOn(), g.Alphabet()), nil
	}
	if x := reExch.FindStringSubmatch(s); x != nil {
		want := sortedUpper(x[1])
		for _, m := range ms {
			if m.Action() == move.MoveTypeExchange && sortedUpper(rackStr(m.Tiles())) == want {
				return m, nil
			}
		}
		return nil, fmt.Errorf("exchange %s is not legal here (tiles must be on your rack; at least 7 tiles must be in the bag)", x[1])
	}
	x := rePlay.FindStringSubmatch(s)
	if x == nil {
		return nil, fmt.Errorf("cannot read %q: write coordinates and the whole word (e.g. 8H WORD or H8 WORD), exch LETTERS, or pass", s)
	}
	coords := strings.ToUpper(x[1])
	word := strings.NewReplacer("(", "", ")", "").Replace(x[2])
	var best *move.Move
	exact := false
	for _, m := range ms {
		if m.Action() != move.MoveTypePlay || strings.Fields(desc(m))[0] != coords {
			continue
		}
		w := wholeWord(g, m)
		if !strings.EqualFold(w, word) {
			continue
		}
		ex := w == word
		if best == nil || (ex && !exact) || (ex == exact && m.Equity() > best.Equity()) {
			best, exact = m, ex
		}
	}
	if best == nil {
		return nil, fmt.Errorf("%s %s is not a legal play here (check the coordinates, the direction, that every letter you place is on your rack, and that every word formed is in NWL23)", coords, word)
	}
	return best, nil
}

func sim(r Req) (resp Resp) {
	g, err := parseCGP(r.CGP)
	if err != nil {
		resp.Err = err.Error()
		return
	}
	tp, err := turnPlayer(g, pb.BotRequest_SIMMING_BOT)
	if err != nil {
		resp.Err = err.Error()
		return
	}
	resp.Plies = tp.LexmemSimPlies()
	secs := r.Secs
	if secs <= 0 {
		secs = 10
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Duration(secs*float64(time.Second)))
	defer cancel()
	if resp.Plies == 0 {
		m, err := tp.BestPlay(ctx)
		if err != nil {
			resp.Err = err.Error()
			return
		}
		resp.Best, resp.Solver = desc(m), true
		return
	}
	var racks []montecarlo.InferredRack
	for _, k := range r.OKeep {
		mls, err := tilemapping.ToMachineLetters(k, g.Alphabet())
		if err != nil {
			resp.Err = "okeep: " + err.Error()
			return
		}
		racks = append(racks, montecarlo.InferredRack{Leave: mls, Weight: 1})
	}
	moves := tp.GenerateMoves(100)
	if err := tp.LexmemSim(ctx, resp.Plies, moves, racks, 0); err != nil {
		resp.Err = err.Error()
		return
	}
	sm := tp.Simmer()
	resp.Iters = sm.Iterations()
	resp.Best = desc(sm.WinningPlay().Move())
	k := r.Cands
	if k <= 0 {
		k = 10
	}
	for i, sp := range sm.PlaysByWinProb().PlaysNoLock() {
		if i >= k {
			break
		}
		m := sp.Move()
		resp.Cands = append(resp.Cands, Cand{P: desc(m), W: sp.WinProb(), E: sp.EquityMean(), N: sp.WinProbIterations(),
			S: m.Score(), LV: m.LeaveString(), IG: sp.IsIgnored()})
	}
	return
}

func state(g *game.Game) Resp {
	me := g.PlayerOnTurn()
	return Resp{CGPOut: toCGP(g, false), Full: toCGP(g, true), Turn: me,
		Racks:  []string{rackStr(g.RackFor(0).TilesOn()), rackStr(g.RackFor(1).TilesOn())},
		Scores: []int{g.PointsFor(0), g.PointsFor(1)}, Bag: g.Bag().TilesRemaining(),
		Over: g.Playing() == pb.PlayState_GAME_OVER, Zeros: g.ScorelessTurns()}
}

// playIn plays m -> "p", "s", and "c" + "w" (whole word) for a tile play or "nx" (number of tiles) for an exchange
func playIn(g *game.Game, m *move.Move) Resp {
	o := moveOut(g, m)
	if err := g.PlayMove(m, true, 0); err != nil {
		return Resp{Err: err.Error()}
	}
	r := Resp{P: o.P, S: o.S, Coords: o.C, Word: o.W}
	if o.X {
		r.NX = o.T
	}
	return r
}

func botPlay(g *game.Game, code string, secs float64) Resp {
	switch code {
	case "HASTY_BOT":
		tp, err := turnPlayer(g.Copy(), pb.BotRequest_HASTY_BOT)
		if err != nil {
			return Resp{Err: err.Error()}
		}
		return playIn(g, tp.GenerateMoves(1)[0])
	case "SIMMING_BOT":
		r := sim(Req{CGP: toCGP(g, false), Secs: secs})
		if r.Err != "" {
			return r
		}
		m, err := find(g, r.Best)
		if err != nil {
			mm := r.Best // Macondo notation ('.' = played through): match it among the legal moves directly
			ms, _ := legal(g)
			for _, x := range ms {
				if desc(x) == mm {
					m, err = x, nil
					break
				}
			}
			if err != nil {
				return Resp{Err: "bot move not found: " + mm}
			}
		}
		return playIn(g, m)
	}
	return Resp{Err: "unknown bot " + code}
}

// keptRacks: kept-tile strings -> inferred racks; each must be drawable from the unseen tiles (the mover's view: all in the
// bag), or the simulation would silently run no iterations
func keptRacks(g *game.Game, kept []string) ([]montecarlo.InferredRack, error) {
	var racks []montecarlo.InferredRack
	unseen := map[tilemapping.MachineLetter]int{}
	for _, t := range g.Bag().Peek() {
		unseen[t]++
	}
	for _, k := range kept {
		mls, err := tilemapping.ToMachineLetters(k, g.Alphabet())
		if err != nil {
			return nil, err
		}
		need := map[tilemapping.MachineLetter]int{}
		for _, t := range mls {
			need[t]++
			if need[t] > unseen[t] {
				return nil, fmt.Errorf("%q is not possible: the unseen tiles are %s", k, rackStr(g.Bag().Peek()))
			}
		}
		if len(mls) > game.RackTileLimit {
			return nil, fmt.Errorf("%q has more than 7 tiles", k)
		}
		racks = append(racks, montecarlo.InferredRack{Leave: mls, Weight: 1})
	}
	return racks, nil
}

func evalsim(r Req) (resp Resp) {
	g, err := parseCGP(r.CGP)
	if err != nil {
		return Resp{Err: err.Error()}
	}
	tp, err := turnPlayer(g, pb.BotRequest_SIMMING_BOT)
	if err != nil {
		return Resp{Err: err.Error()}
	}
	resp.Plies = tp.LexmemSimPlies()
	if resp.Plies == 0 {
		resp.Plies = 99 // at most 8 unseen: SIMMING_BOT would solve; simulate to the end of the game instead
	}
	var plays []*move.Move
	for _, s := range r.Plays {
		m, err := find(g, s)
		if err != nil {
			return Resp{Err: s + ": " + err.Error()}
		}
		plays = append(plays, m)
	}
	if len(plays) == 0 {
		return Resp{Err: "no plays"}
	}
	racks, err := keptRacks(g, r.Kept)
	if err != nil {
		return Resp{Err: "kept: " + err.Error()}
	}
	iters := r.Iters
	if iters <= 0 {
		iters = 2000
	}
	if err := tp.LexmemSim(context.Background(), resp.Plies, plays, racks, iters); err != nil {
		return Resp{Err: err.Error()}
	}
	st := map[string]Cand{}
	for _, sp := range tp.Simmer().PlaysByWinProb().PlaysNoLock() {
		m := sp.Move()
		st[desc(m)] = Cand{P: desc(m), W: sp.WinProb(), E: sp.EquityMean(), N: sp.WinProbIterations(), S: m.Score(), LV: m.LeaveString()}
	}
	for _, m := range plays {
		resp.Evals = append(resp.Evals, st[desc(m)])
	}
	return
}

func replies(r Req) (resp Resp) {
	g, err := parseCGP(r.CGP)
	if err != nil {
		return Resp{Err: err.Error()}
	}
	m, err := find(g, r.Move)
	if err != nil {
		return Resp{Err: err.Error()}
	}
	me := g.PlayerOnTurn()
	unseen := g.Bag().Peek() // the mover's view: every unseen tile is in the bag
	n := r.N
	if n <= 0 {
		n = 20
	}
	rng := rand.New(rand.NewSource(int64(len(r.CGP)) + int64(n)*7919))
	for i := 0; i < n; i++ {
		pool := append([]tilemapping.MachineLetter{}, unseen...)
		var rack []tilemapping.MachineLetter
		kept := ""
		if len(r.Kept) > 0 {
			kept = r.Kept[i%len(r.Kept)]
			if _, err := keptRacks(g, []string{kept}); err != nil {
				return Resp{Err: "kept: " + err.Error()}
			}
			mls, _ := tilemapping.ToMachineLetters(kept, g.Alphabet())
			for _, t := range mls {
				for j, u := range pool {
					if u == t {
						pool = append(pool[:j], pool[j+1:]...)
						rack = append(rack, t)
						break
					}
				}
			}
		}
		rng.Shuffle(len(pool), func(a, b int) { pool[a], pool[b] = pool[b], pool[a] })
		for len(rack) < game.RackTileLimit && len(pool) > 0 {
			rack, pool = append(rack, pool[0]), pool[1:]
		}
		gc := g.Copy()
		rk := tilemapping.NewRack(g.Alphabet())
		rk.Set(rack)
		if err := gc.SetRackForOnly(1-me, rk); err != nil {
			return Resp{Err: err.Error()}
		}
		if err := gc.PlayMove(m, false, 0); err != nil {
			return Resp{Err: err.Error()}
		}
		if gc.Playing() == pb.PlayState_GAME_OVER {
			resp.Reps = append(resp.Reps, Reply{Kept: kept, Rack: rackStr(rack), P: "(game over: you went out)"})
			continue
		}
		tp, err := turnPlayer(gc.Copy(), pb.BotRequest_HASTY_BOT)
		if err != nil {
			return Resp{Err: err.Error()}
		}
		rm := tp.GenerateMoves(1)[0]
		o := moveOut(gc, rm)
		resp.Reps = append(resp.Reps, Reply{Kept: kept, Rack: rackStr(rack), P: o.P, C: o.C, W: o.W, S: o.S, T: o.T})
	}
	return
}

func handle(r Req) (resp Resp) {
	defer func() {
		if x := recover(); x != nil {
			resp = Resp{Err: fmt.Sprintf("panic: %v", x)}
		}
	}()
	switch r.Op {
	case "moves", "find":
		g, err := parseCGP(r.CGP)
		if err != nil {
			return Resp{Err: err.Error()}
		}
		if r.Op == "find" {
			m, err := find(g, r.Move)
			if err != nil {
				return Resp{Err: err.Error()}
			}
			o := moveOut(g, m)
			return Resp{OK: true, P: o.P, S: o.S, EQ: o.EQ, LV: o.LV, T: o.T}
		}
		ms, err := legal(g)
		if err != nil {
			return Resp{Err: err.Error()}
		}
		resp.NAll = len(ms)
		for i, m := range ms {
			if r.N > 0 && i >= r.N {
				break
			}
			resp.Moves = append(resp.Moves, moveOut(g, m))
		}
		return
	case "sim":
		return sim(r)
	case "evalsim":
		return evalsim(r)
	case "replies":
		return replies(r)
	case "new":
		g, err := game.NewGame(rules, []*pb.PlayerInfo{{Nickname: "p1", RealName: "p1"}, {Nickname: "p2", RealName: "p2"}})
		if err != nil {
			return Resp{Err: err.Error()}
		}
		var sd [32]byte
		binary.LittleEndian.PutUint64(sd[:], uint64(r.Seed))
		g.SeedBag(sd)
		g.StartGame()
		g.SetBackupMode(game.InteractiveGameplayMode)
		g.SetStateStackLength(1)
		gid := nextGID
		nextGID++
		games[gid] = g
		return Resp{GID: gid, First: g.PlayerOnTurn()}
	case "state", "play", "bot":
		g := games[r.GID]
		if g == nil {
			return Resp{Err: "no such game"}
		}
		switch r.Op {
		case "state":
			return state(g)
		case "play":
			if g.Playing() == pb.PlayState_GAME_OVER {
				return Resp{Err: "game over"}
			}
			m, err := find(g, r.Move)
			if err != nil {
				return Resp{Err: err.Error()}
			}
			return playIn(g, m)
		default:
			if g.Playing() == pb.PlayState_GAME_OVER {
				return Resp{Err: "game over"}
			}
			return botPlay(g, r.Code, r.Secs)
		}
	}
	return Resp{Err: "unknown op " + r.Op}
}

func main() {
	zerolog.SetGlobalLevel(zerolog.ErrorLevel)
	ex, _ := os.Executable()
	cfg = &config.Config{}
	cfg.Load(nil)
	cfg.AdjustRelativePaths(filepath.Dir(ex))
	threads := 4
	if v, err := strconv.Atoi(os.Getenv("THREADS")); err == nil {
		threads = v
	}
	conf = &bot.BotConfig{Config: *cfg, SimThreads: threads}
	var err error
	rules, err = game.NewBasicGameRules(cfg, "NWL23", board.CrosswordGameLayout, "English", game.CrossScoreAndSet, game.VarClassic)
	if err != nil {
		panic(err)
	}
	sc := bufio.NewScanner(os.Stdin)
	sc.Buffer(make([]byte, 1<<22), 1<<24)
	w := bufio.NewWriter(os.Stdout)
	for sc.Scan() {
		var r Req
		var resp Resp
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			resp = Resp{Err: "bad request: " + err.Error()}
		} else {
			resp = handle(r)
		}
		b, _ := json.Marshal(resp)
		w.Write(b)
		w.WriteByte('\n')
		w.Flush()
	}
}
