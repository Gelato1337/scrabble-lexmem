"""A strong LLM (Claude Opus) as the reasoner on Scrabble decisions, position level. Runs on the Mac: the engine is the local
Macondo build (~/.local/src/macondo: bin/lexmem_llm, bin/lexmem_simrack), the model calls go through the Claude Code CLI on
the subscription (tools/claude_calls.py: shared usage guard, start cap 0.80, hard stop 0.94 of the 5-hour window).

Positions: the rack-inference held-out positions (data/llm/planinf_true.jsonl: the board after the opponent's play, from the
side of the player who moves next; the opponent is HastyBot, the static bot that always plays its highest-equity move),
grouped into scenarios (opening, pre-endgame, close call, behind, ahead, awkward rack, power tiles, opponent's tiles matter,
random). Arms (what the model is shown; every arm sees the board, the rack, the scores, the unseen tiles and the opponent's
last play, and is told what kind of player the opponent is):
  solo      nothing else: it must find its own words (moves are checked; an illegal move gets one retry with the reason)
  list      + the top LIST legal moves by static equity (score, leave, equity), no simulation
  engine    + the engine's analysis (Macondo's simulation, SIMS s on THREADS threads: win %, equity, iterations of its top
            CANDS plays) + the opponent's kept tiles inferred from its last play (exact inversion of the static bot); it gives
            a probability per option (Jev-style), may propose up to 3 moves outside the list, and picks one
Judge: the simulation with the opponent's TRUE kept tiles + a refill (lexmem_simrack MODE=eval EVALALL=1, JITERS iterations,
every judged play of a position meets the same racks and bags), and rollouts to the end of the game (JITERSE iterations).
Baselines judged with them: the engine's own best play (the same analysis the engine arm saw) and the teacher's 10 s choice.

  scenarios                     -> data/llm/scen.jsonl (env NPER per scenario, default 25; SEED)
  analyse-engine                 local engine analysis of every scenario position -> data/llm/engine.jsonl (env SIMS, THREADS)
  jobs ARM [EFFORT] [N]          -> data/llm/jobs_<ARM>_<EFFORT>.jsonl (+ system / schema files); N = first N positions only
  run ARM [EFFORT]              tools/claude_calls.py on those jobs -> data/llm/out_<ARM>_<EFFORT>/results.jsonl
  retry ARM [EFFORT]            illegal moves of a run: one more call with the reason -> .../results_retry.jsonl
  judge                          every arm's choice (and every engine-arm proposal) -> data/llm/judge.jsonl
  analyze                        tables
Env: MODEL (default claude-opus-5-5), WORKERS (default 3), MACONDO (default ~/.local/src/macondo)."""
import collections, json, math, os, random, re, subprocess, sys
D = "data/llm/"
MAC = os.path.expanduser(os.environ.get("MACONDO", "~/.local/src/macondo"))
MODEL = os.environ.get("MODEL", "claude-opus-5-5")
LIST = 40
CANDS = 10
LAYOUT = ["=  '   =   '  =", " -   \"   \"   - ", "  -   ' '   -  ", "'  -   '   -  '", "    -     -    ",
          " \"   \"   \"   \" ", "  '   ' '   '  ", "=  '   -   '  =", "  '   ' '   '  ", " \"   \"   \"   \" ",
          "    -     -    ", "'  -   '   -  '", "  -   ' '   -  ", " -   \"   \"   - ", "=  '   =   '  ="]
PREM = {"=": "3W", "-": "2W", '"': "3L", "'": "2L", " ": " ."}
DIST = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ?", [9, 2, 2, 4, 12, 2, 3, 2, 9, 1, 1, 4, 2, 6, 8, 2, 1, 6, 4, 6, 4, 2, 2, 1, 2, 1, 2]))
VAL = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ?", [1, 3, 3, 2, 1, 4, 2, 4, 1, 8, 5, 1, 3, 1, 1, 3, 10, 1, 1, 1, 1, 4, 4, 8, 4, 10, 0]))
COLS = "ABCDEFGHIJKLMNO"


# ---------------------------------------------------------------- positions
def parse_cgp(cgp):
    f = cgp.split()
    rows = []
    for r in f[0].split("/"):
        row = []
        for m in re.finditer(r"\d+|[A-Za-z]", r):
            t = m.group()
            row += [None] * int(t) if t.isdigit() else [t]
        rows.append(row)
    racks = f[1].split("/")
    sc = [int(x) for x in f[2].split("/")]
    return rows, racks[0], (racks[1] if len(racks) > 1 else ""), sc, int(f[3])


def unseen_of(rows, rack):
    c = collections.Counter(DIST)
    for row in rows:
        for t in row:
            if t:
                c["?" if t.islower() else t] -= 1
    for t in rack:
        c[t] -= 1
    return c


def board_text(rows):
    out = ["     " + "  ".join(COLS)]
    for r in range(15):
        cells = []
        for c in range(15):
            t = rows[r][c]
            cells.append((" " + t) if t else PREM[LAYOUT[r][c]])
        out.append("%3d  %s" % (r + 1, " ".join(c.rjust(2) for c in cells)))
    return "\n".join(out)


def pool_text(c):
    return " ".join("%s%s" % (k, "" if c[k] == 1 else "x%d" % c[k]) for k in sorted(c, key=lambda k: (k == "?", k)) if c[k] > 0)


def load_jsonl(p):
    return [json.loads(l) for l in open(p)]


def last_play(prev, cgp):  # the opponent's last play and its score
    _, _, _, sc_prev, _ = parse_cgp(prev["cgp"])
    _, _, _, sc, _ = parse_cgp(cgp)
    pts = sc[1] - sc_prev[0]
    if prev.get("coords"):
        rows = parse_cgp(cgp)[0]
        co = prev["coords"].upper()
        if co[0].isdigit():
            r, c, dr, dc = int(co[:-1]) - 1, COLS.index(co[-1]), 0, 1
        else:
            r, c, dr, dc = int(co[1:]) - 1, COLS.index(co[0]), 1, 0
        word = "".join(rows[r + k * dr][c + k * dc] if ch == "." else ch for k, ch in enumerate(prev["tiles"]))
        return "%s %s for %d points (it placed the tiles %s and drew %d new tiles from the bag)" % (
            co, word, pts, prev["played"], len(prev["played"]))
    return "an exchange or a pass (0 points)"


def scenarios():
    rnd = random.Random(int(os.environ.get("SEED", 7)))
    nper = int(os.environ.get("NPER", 25))
    true = {o["id"]: o for o in load_jsonl(D + "planinf_true.jsonl")}
    prev = {o["i"]: o for o in load_jsonl(D + "inferpos_test.jsonl")}
    uni = {o["id"]: o for o in load_jsonl(D + "simrack_uni10.jsonl")}
    tru = {o["id"]: o for o in load_jsonl(D + "simrack_true10.jsonl")}
    ev = {o["id"]: {c["p"]: c["w"] for c in o.get("cands", [])} for o in load_jsonl(D + "simrack_eval.jsonl")}
    tags = {}
    for i, t in true.items():
        u = uni.get(i, {})
        if not u.get("best") or i not in prev:
            continue  # solver stage or no history
        rows, rack, _, sc, _ = parse_cgp(t["cgp"])
        un = unseen_of(rows, rack)
        bag = sum(un.values()) - 7
        lead = sc[0] - sc[1]
        tg = []
        if bag >= 75:
            tg.append("opening")
        if 2 <= bag <= 7:
            tg.append("pre-endgame")
        cs = u.get("cands") or []
        if bag > 7 and len(cs) >= 2 and abs(cs[0]["w"] - cs[1]["w"]) <= 0.01:
            tg.append("close-call")
        if 8 <= bag <= 50 and -150 <= lead <= -40:
            tg.append("behind")
        if 8 <= bag <= 50 and 40 <= lead <= 150:
            tg.append("ahead")
        cnt = collections.Counter(rack)
        vow = sum(cnt[v] for v in "AEIOU")
        if bag >= 7 and (any(v >= 3 for v in cnt.values()) or sum(1 for v in cnt.values() if v >= 2) >= 2 or ("Q" in rack and "U" not in rack)
                         or vow >= 5 or vow == 0):
            tg.append("awkward-rack")
        if "?" in rack or cnt["S"] >= 2 or any(x in rack for x in "JQXZ"):
            tg.append("power-tiles")
        e = ev.get(i, {})
        tb = tru.get(i, {}).get("best")
        if tb and tb in e and u["best"] in e and e[tb] - e[u["best"]] >= 0.02:
            tg.append("tiles-matter")
        tags[i] = tg
    chosen, used = [], set()
    order = ["pre-endgame", "tiles-matter", "close-call", "behind", "ahead", "awkward-rack", "power-tiles", "opening", "random"]
    for s in order:
        pool = sorted(i for i in tags if i not in used and (s == "random" or s in tags[i]))
        rnd.shuffle(pool)
        for i in pool[:nper]:
            used.add(i)
            chosen.append(dict(id=i, scen=s, tags=tags[i]))
        print("%-13s %4d available, %d taken" % (s, len(pool), min(nper, len(pool))))
    exact = {o["id"]: o["okeep"] for o in load_jsonl(D + "planinf_exact.jsonl")}
    with open(D + "scen.jsonl", "w") as f:
        for c in chosen:
            i = c["id"]
            c.update(cgp=true[i]["cgp"], okeep_true=true[i]["okeep"], okeep_exact=exact.get(i, []),
                     last=last_play(prev[i], true[i]["cgp"]), teacher=uni[i]["best"])
            f.write(json.dumps(c) + "\n")
    print("%d positions -> %sscen.jsonl" % (len(chosen), D))


# ---------------------------------------------------------------- engine
class Engine:
    def __init__(self, threads=4):
        env = dict(os.environ, THREADS=str(threads), GOMEMLIMIT="3GiB")
        self.p = subprocess.Popen([MAC + "/bin/lexmem_llm"], cwd=MAC, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, env=env)

    def __call__(self, **req):
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())


def notation(m):  # Macondo move -> what the model reads and writes
    if m.get("x"):
        return "exch " + m["p"][6:-1]
    if m["p"].startswith("(Pass"):
        return "pass"
    return "%s %s" % (m["c"], m["w"])


def analyse_engine():
    secs, thr = float(os.environ.get("SIMS", 10)), int(os.environ.get("THREADS", 8))
    eng = Engine(thr)
    done = {o["id"] for o in load_jsonl(D + "engine.jsonl")} if os.path.exists(D + "engine.jsonl") else set()
    sc = [s for s in load_jsonl(D + "scen.jsonl") if s["id"] not in done]
    with open(D + "engine.jsonl", "a") as f:
        for k, s in enumerate(sc):
            mv = eng(op="moves", cgp=s["cgp"], n=0)
            sim = eng(op="sim", cgp=s["cgp"], secs=secs, cands=CANDS)
            f.write(json.dumps(dict(id=s["id"], nall=mv["nall"], moves=mv["moves"][:300], sim=sim)) + "\n")
            f.flush()
            print("%d/%d id %d: %d legal, best %s (%d iterations)" % (k + 1, len(sc), s["id"], mv["nall"], sim.get("best"), sim.get("iters", 0)), flush=True)


# ---------------------------------------------------------------- prompts
SYSTEM = """You are a world-class tournament Scrabble player. Lexicon: NWL23 (North American). Standard English tile set (100 tiles, 2 blanks) and the standard 15x15 board.

You will see one position of a two-player game, from the side of the player about to move (you). Choose the move that gives you the best chance of WINNING THE GAME (final score higher than the opponent's), not the most points this turn.

The opponent is a fixed computer program: on every turn it plays the single move with the highest score plus the value of the tiles it keeps (static equity). It never thinks ahead, never blocks or sets up deliberately, never models your rack, and exchanges only when an exchange has the highest static equity. Its rack is unknown to you: the tiles it holds come from the unseen pool shown to you.

Board notation: rows 1-15 (top to bottom), columns A-O (left to right). Letters are tiles on the board; a lowercase letter is a blank standing for that letter. Empty squares show their bonus: 3W triple word, 2W double word, 3L triple letter, 2L double letter, . none.
Move notation: coordinates then the WHOLE word formed along the line of play, including letters already on the board (in parentheses or not). Row number first means horizontal: 8H WORD starts at row 8, column H, reading right. Column letter first means vertical: H8 WORD starts at column H, row 8, reading down. Use a lowercase letter for a blank (e.g. 8H WORd). Exchange: "exch LETTERS" (needs at least 7 tiles in the bag). Pass: "pass".
Rules reminders: every letter you place must come from your rack; all words formed must be valid; a play using all 7 tiles scores 50 extra points; when the bag is empty and a player goes out, that player gains twice the value of the opponent's remaining tiles."""

SOLO = "\nAnswer with your chosen move, up to three alternatives you considered, and a short reason (at most 60 words)."
LISTA = ("\nYou are also given a list of legal moves, best first by static equity (score plus the value of the leave). The list is "
         "a convenience, not advice: any legal move may be played. Answer with your chosen move, up to three alternatives, and a short reason (at most 60 words).")
ENGINE = ("\nYou are also given the analysis of a strong engine (a Monte Carlo simulation over its top candidate moves: win %, mean equity in "
          "points, iterations; it assumes the opponent's rack is a uniform random draw from the unseen tiles) and what the opponent's last "
          "play reveals about the tiles it kept (an exact inference that assumes it played its highest-equity move). The engine is strong "
          "but not perfect: its candidate list comes from static equity, its simulation looks only 2 moves ahead (more in the pre-endgame), "
          "it ignores what the opponent's play reveals, and close win % values are within noise. Think about what it may be missing.\n"
          "Give, for each move you consider seriously (engine candidates and your own), the probability that it is the best move in this "
          "position (probabilities sum to at most 1). You may propose up to 3 legal moves that are not in the engine's list. Then choose "
          "the move you would play and give a short reason (at most 60 words).")

ENGINE_GAME = ("\nYou are also given the analysis of a strong engine (a Monte Carlo simulation over its top candidate moves: win %, mean "
               "equity in points, iterations; it assumes the opponent's rack is a uniform random draw from the unseen tiles), or near the "
               "end of the game the move of its exact solver. The engine is strong but not perfect: its candidate list comes from static "
               "equity, its simulation looks only 2 moves ahead (more in the pre-endgame), it ignores what the opponent's plays reveal, and "
               "close win % values are within noise. Think about what it may be missing.\n"
               "Give, for each move you consider seriously (engine candidates and your own), the probability that it is the best move in "
               "this position (probabilities sum to at most 1). You may propose up to 3 legal moves that are not in the engine's list. Then "
               "choose the move you would play and give a short reason (at most 60 words).")

SCHEMA_PICK = {"type": "object", "additionalProperties": False, "required": ["choice", "alternatives", "reason"],
               "properties": {"choice": {"type": "string"}, "alternatives": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
                              "reason": {"type": "string"}}}
SCHEMA_ENGINE = {"type": "object", "additionalProperties": False, "required": ["options", "proposals", "choice", "reason"],
                 "properties": {"options": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                                                       "required": ["move", "p"],
                                                                       "properties": {"move": {"type": "string"}, "p": {"type": "number"}}}},
                                "proposals": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
                                "choice": {"type": "string"}, "reason": {"type": "string"}}}


def kept_summary(samples, rack_left_after):
    if not samples:
        return "No inference available."
    c = collections.Counter("".join(sorted(s)) for s in samples)
    n = sum(c.values())
    lines = ["After its last play the opponent kept %d tile%s (then drew the rest of its rack at random from the bag). Most likely kept tiles:"
             % (len(samples[0]), "" if len(samples[0]) == 1 else "s")]
    for k, v in c.most_common(8):
        lines.append("  %-8s %5.1f %%" % (k or "(none)", 100.0 * v / n))
    if len(c) > 8:
        lines.append("  (%d other combinations: %.1f %%)" % (len(c) - 8, 100.0 * sum(v for k, v in c.most_common()[8:]) / n))
    marg = []
    for t in "?SJQXZ":
        p = sum(v for k, v in c.items() if t in k) / n
        if p > 0.005:
            marg.append("%s %.0f %%" % ("blank" if t == "?" else t, 100 * p))
    if marg:
        lines.append("Chance it kept: " + ", ".join(marg))
    return "\n".join(lines)


def position_text(s):
    rows, rack, _, sc, zeros = parse_cgp(s["cgp"])
    un = unseen_of(rows, rack)
    nun = sum(un.values())
    bag, opp = max(0, nun - 7), min(7, nun)
    t = ["Board:", board_text(rows), "",
         "Your rack: %s" % " ".join(rack),
         "Score: you %d, opponent %d (%s)" % (sc[0], sc[1], "level" if sc[0] == sc[1] else "you are %s by %d" % ("ahead" if sc[0] > sc[1] else "behind", abs(sc[0] - sc[1]))),
         "Tiles in the bag: %d. The opponent holds %d tiles%s." % (bag, opp, " (the bag is empty, so you know them exactly: they are the unseen tiles)" if bag == 0 else ""),
         "Unseen tiles (bag + opponent's rack, %d): %s" % (nun, pool_text(un)),
         "Opponent's last play: %s" % s["last"]]
    return "\n".join(t)


def write_jobs(arm, effort, n):
    sc = load_jsonl(D + "scen.jsonl")[:n] if n else load_jsonl(D + "scen.jsonl")
    if os.environ.get("IDX"):  # positions by index in scen.jsonl (a pilot)
        allp = load_jsonl(D + "scen.jsonl")
        sc = [allp[int(k)] for k in os.environ["IDX"].split(",")]
    E = {o["id"]: o for o in load_jsonl(D + "engine.jsonl")} if arm in ("list", "engine") else {}
    sysf = D + "system_%s.txt" % arm
    open(sysf, "w").write(SYSTEM + {"solo": SOLO, "list": LISTA, "engine": ENGINE}[arm])
    schf = D + "schema_%s.json" % ("engine" if arm == "engine" else "pick")
    json.dump(SCHEMA_ENGINE if arm == "engine" else SCHEMA_PICK, open(schf, "w"))
    path = D + "jobs_%s_%s.jsonl" % (arm, effort)
    k = 0
    with open(path, "w") as f:
        for s in sc:
            p = position_text(s)
            if arm in ("list", "engine"):
                e = E.get(s["id"])
                if not e:
                    continue
                if arm == "list":
                    p += "\n\nLegal moves by static equity (top %d of %d):\n" % (min(LIST, e["nall"]), e["nall"])
                    p += "\n".join("  %-22s score %3d  keep %-7s equity %6.1f" % (notation(m), m["s"], m["lv"] or "-", m["eq"]) for m in e["moves"][:LIST])
                else:
                    sim = e["sim"]
                    if sim.get("solver") or not sim.get("cands"):
                        continue
                    byp = {m["p"]: m for m in e["moves"]}
                    p += "\n\nEngine analysis (%d iterations, %d-move lookahead), best first by win %%:\n" % (sim["iters"], sim["plies"])
                    for c in sim["cands"]:
                        m = byp.get(c["p"])
                        name = notation(m) if m else c["p"]
                        p += "  %-22s score %3d  keep %-7s win %5.1f %%  equity %6.1f  (%d iterations%s)\n" % (
                            name, c["s"], c["lv"] or "-", 100 * c["w"], c["e"], c["n"], ", pruned early" if c.get("ig") else "")
                    rows, rack, _, _, _ = parse_cgp(s["cgp"])
                    p += "\nWhat the opponent's last play reveals:\n" + kept_summary(s["okeep_exact"], None)
            f.write(json.dumps(dict(job_id="%s_%s_%d" % (arm, effort, s["id"]), system_file=sysf, schema_file=schf, prompt=p)) + "\n")
            k += 1
    print("%d jobs -> %s" % (k, path))
    return path


def run(arm, effort, retry=False):
    tag = "%s_%s" % (arm, effort)
    jobs = D + ("jobs_%s_retry.jsonl" % tag if retry else "jobs_%s.jsonl" % tag)
    out = D + "out_%s%s" % (tag, "_retry" if retry else "")
    cmd = [sys.executable, "-I", "tools/claude_calls.py", jobs, out, "--model", MODEL, "--effort", effort,
           "--workers", os.environ.get("WORKERS", "3"), "--start-cap", "0.80", "--cap", "0.94"]
    print(" ".join(cmd), flush=True)
    sys.exit(subprocess.call(cmd))


def results(tag):
    r = {}
    for sub in ("", "_retry"):
        p = D + "out_%s%s/results.jsonl" % (tag, sub)
        if os.path.exists(p):
            for o in load_jsonl(p):
                if o.get("ok"):
                    r[(int(re.search(r"_(\d+)(?:_r)?$", o["job_id"]).group(1)), sub)] = o
    return r


def make_retry(arm, effort):
    """Illegal choices of a run: one more call per position, with the engine's reason appended to the prompt."""
    tag = "%s_%s" % (arm, effort)
    eng = Engine(2)
    sc = {s["id"]: s for s in load_jsonl(D + "scen.jsonl")}
    jobs = {json.loads(l)["job_id"]: json.loads(l) for l in open(D + "jobs_%s.jsonl" % tag)}
    k = 0
    with open(D + "jobs_%s_retry.jsonl" % tag, "w") as f:
        for (i, sub), o in results(tag).items():
            if sub:
                continue
            ch = o["output"]["choice"]
            r = eng(op="find", cgp=sc[i]["cgp"], move=ch)
            if r.get("ok"):
                continue
            j = dict(jobs["%s_%d" % (tag, i)])
            j["job_id"] += "_r"
            j["prompt"] += "\n\nYour previous answer %r was rejected: %s. Choose again." % (ch, r["err"])
            f.write(json.dumps(j) + "\n")
            k += 1
    print("%d retries -> %sjobs_%s_retry.jsonl" % (k, D, tag))


# ---------------------------------------------------------------- judge
def judge():
    sc = load_jsonl(D + "scen.jsonl")
    E = {o["id"]: o for o in load_jsonl(D + "engine.jsonl")}
    EI = {o["id"]: o for o in load_jsonl(D + "engine_inf.jsonl")} if os.path.exists(D + "engine_inf.jsonl") else {}
    tags = sorted({os.path.basename(p)[4:] for p in os.listdir(D) if p.startswith("out_") and not p.endswith("_retry")
                   and p != "out_analyst"})
    eng = Engine(2)
    picks = {}  # id -> {label: Macondo notation}
    for s in sc:
        i = s["id"]
        P = picks.setdefault(i, {"teacher": s["teacher"]})
        if i in E and E[i]["sim"].get("best") and not E[i]["sim"].get("solver"):
            P["engine"] = E[i]["sim"]["best"]
        if i in E and E[i]["moves"]:
            P["static"] = E[i]["moves"][0]["p"]  # the top move by static equity (what HastyBot would play)
        if i in EI and EI[i]["sim"].get("best") and not EI[i]["sim"].get("solver"):
            P["engine_inf"] = EI[i]["sim"]["best"]  # the engine with the inferred opponent tiles (non-LLM control)
    legal_log = {}
    for tag in tags:
        R = results(tag)
        for (i, sub), o in R.items():
            if sub or i not in picks:
                continue
            out = o["output"]
            ch = out["choice"]
            r = eng(op="find", cgp=next(s["cgp"] for s in sc if s["id"] == i), move=ch)
            ok1 = bool(r.get("ok"))
            if not ok1 and (i, "_retry") in R:
                ch = R[(i, "_retry")]["output"]["choice"]
                r = eng(op="find", cgp=next(s["cgp"] for s in sc if s["id"] == i), move=ch)
            legal_log[(tag, i)] = (ok1, bool(r.get("ok")))
            if r.get("ok"):
                picks[i][tag] = r["p"]
            for k, pr in enumerate(out.get("proposals") or []):
                rp = eng(op="find", cgp=next(s["cgp"] for s in sc if s["id"] == i), move=pr)
                if rp.get("ok"):
                    picks[i]["%s#prop%d" % (tag, k)] = rp["p"]
    with open(D + "judge_in.jsonl", "w") as f:
        for s in sc:
            if not any(l not in ("teacher", "engine", "static", "engine_inf") for l in picks[s["id"]]):
                continue  # no model answer for this position yet
            pl = sorted(set(picks[s["id"]].values()))
            f.write(json.dumps(dict(id=s["id"], cgp=s["cgp"], okeep=s["okeep_true"], plays=pl)) + "\n")
    json.dump({str(i): p for i, p in picks.items()}, open(D + "judge_picks.json", "w"))
    json.dump({"%s|%d" % k: v for k, v in legal_log.items()}, open(D + "judge_legal.json", "w"))
    W = os.environ.get("JWORKERS", "8")
    for name, extra in (("judge", {}), ("judge_end", {"PLIES": "99"})):
        it = os.environ.get("JITERS", "6000") if name == "judge" else os.environ.get("JITERSE", "1000")
        env = dict(os.environ, MODE="eval", EVALALL="1", ITERS=it, WORKERS=W, GOMEMLIMIT="3GiB", **extra)
        with open(D + "judge_in.jsonl") as fi, open(D + name + ".jsonl", "w") as fo:
            subprocess.run([MAC + "/bin/lexmem_simrack"], cwd=MAC, stdin=fi, stdout=fo, stderr=subprocess.DEVNULL, env=env, check=True)
        print("judged -> %s%s.jsonl" % (D, name), flush=True)


def ms(v):
    n = len(v)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(v) / n
    return m, (math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1) / n) if n > 1 else float("nan"))


def analyze():
    sc = {s["id"]: s for s in load_jsonl(D + "scen.jsonl")}
    picks = {int(k): v for k, v in json.load(open(D + "judge_picks.json")).items()}
    legal = json.load(open(D + "judge_legal.json"))
    for name in ("judge", "judge_end"):
        if not os.path.exists(D + name + ".jsonl"):
            continue
        J = {o["id"]: {c["p"]: c for c in o.get("cands", [])} for o in load_jsonl(D + name + ".jsonl") if not o.get("err")}
        labels = sorted({l for p in picks.values() for l in p if "#prop" not in l and l != "engine"})
        print("\n== %s (%s): win-%% of each arm's choice minus the engine's own best play, per decision" % (
            name, "true kept tiles, 2 plies" if name == "judge" else "true kept tiles, rollouts to the end of the game"))
        print("   %-22s %5s %8s %16s %10s" % ("arm", "n", "legal", "vs engine", "= engine"))
        for l in labels:
            d, same = [], 0
            for i, P in picks.items():
                if l in P and "engine" in P and i in J and P[l] in J[i] and P["engine"] in J[i]:
                    d.append(100 * (J[i][P[l]]["w"] - J[i][P["engine"]]["w"]))
                    same += P[l] == P["engine"]
            lg = [v for k, v in legal.items() if k.split("|")[0] == l]
            lgs = "%d/%d" % (sum(1 for a, b in lg if b), len(lg)) if lg else ""
            m, se = ms(d)
            print("   %-22s %5d %8s %+7.2f +- %5.2f %9.0f %%" % (l, len(d), lgs, m, se, 100.0 * same / max(1, len(d))))
        # by scenario for every arm
        scen = sorted({s["scen"] for s in sc.values()})
        print("   by scenario (vs engine):")
        print("   %-22s " % "arm" + " ".join("%12s" % s[:12] for s in scen))
        for l in labels:
            row = []
            for s in scen:
                d = [100 * (J[i][P[l]]["w"] - J[i][P["engine"]]["w"]) for i, P in picks.items()
                     if sc[i]["scen"] == s and l in P and "engine" in P and i in J and P[l] in J[i] and P["engine"] in J[i]]
                m, se = ms(d)
                row.append("%+5.1f+-%4.1f" % (m, se) if d else "          -")
            print("   %-22s " % l + " ".join(row))
        for a_, b_ in (("agent_high", "engine_inf"), ("engine_inf", "engine")):
            d = [100 * (J[i][P[a_]]["w"] - J[i][P[b_]]["w"]) for i, P in picks.items()
                 if a_ in P and b_ in P and i in J and P[a_] in J[i] and P[b_] in J[i]]
            if d:
                m, se = ms(d)
                print("   %s - %s (paired, same positions): %+.2f +- %.2f  (n=%d)" % (a_, b_, m, se, len(d)))
        props = [(i, l) for i, P in picks.items() for l in P if "#prop" in l]
        if props:
            better = [100 * (J[i][picks[i][l]]["w"] - J[i][picks[i]["engine"]]["w"]) for i, l in props
                      if i in J and picks[i][l] in J[i] and "engine" in picks[i] and picks[i]["engine"] in J[i]]
            print("   proposals outside the engine list: %d legal; better than the engine's play in %d (best +%.1f win-%%)"
                  % (len(better), sum(1 for b in better if b > 0), max(better) if better else 0))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "scenarios":
        scenarios()
    elif a[0] == "analyse-engine":
        analyse_engine()
    elif a[0] == "jobs":
        write_jobs(a[1], a[2] if len(a) > 2 else "high", int(a[3]) if len(a) > 3 else 0)
    elif a[0] == "run":
        run(a[1], a[2] if len(a) > 2 else "high")
    elif a[0] == "retry":
        make_retry(a[1], a[2] if len(a) > 2 else "high")
        run(a[1], a[2] if len(a) > 2 else "high", retry=True)
    elif a[0] == "judge":
        judge()
    elif a[0] == "analyze":
        analyze()
