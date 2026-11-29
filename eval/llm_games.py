"""Whole games with Claude Opus as a player (Mac: local Macondo build + Claude Code CLI on the subscription).
Players: hasty (HastyBot, Macondo's static bot: the yardstick of all our win rates), engine (Macondo's simulation, SIMS s on
THREADS threads; its own endgame solvers near the end), opus-solo / opus-list / opus-engine (the prompts of
eval/llm_reason.py built from the live game; no rack inference in games; opus-engine shows the engine's analysis of the
position, or its solver's move when at most 8 tiles are unseen). An illegal Opus move gets up to two retries with the reason;
after that the move is a pass (counted).
Game g: bag seed SEED+g (default 777000, as lexmem_search); P1 moves first in even games, second in odd games.
  play P1 P2 NGAMES [G0]   -> data/llm/games_<P1>_vs_<P2>.jsonl (one line per finished game; games already there are skipped)
  summary                  every games file: P1's win rate, spread, illegal moves, Opus calls, cost
Usage guard: tools/claude_calls.py (shared state; no new call at >= 0.80 of the 5-hour window, running calls stopped at
0.94); a game cut by the guard is not recorded and reruns from scratch.
Env: CONC (games at once, default 2), EFFORT (default high), MODEL, SIMS (default 10), THREADS (default 4), SEED."""
import concurrent.futures as cf
import json, math, os, sys, threading
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import claude_calls as cc
import llm_reason as lr

D = lr.D
EFFORT = os.environ.get("EFFORT", "high")
SIMS, THREADS = float(os.environ.get("SIMS", 10)), int(os.environ.get("THREADS", 4))
SEED = int(os.environ.get("SEED", 777000))
wlock = threading.Lock()


class Cut(Exception):
    pass


def files(arm):
    sysf, schf = D + "system_%s.txt" % arm, D + "schema_%s.json" % ("engine" if arm == "engine" else "pick")
    open(sysf, "w").write(lr.SYSTEM + {"solo": lr.SOLO, "list": lr.LISTA, "engine": lr.ENGINE_GAME}[arm])
    json.dump(lr.SCHEMA_ENGINE if arm == "engine" else lr.SCHEMA_PICK, open(schf, "w"))
    return sysf, schf


def last_text(r):
    if r is None:
        return "none (you move first)"
    if r.get("c"):
        return "%s %s for %d points" % (r["c"], r["w"], r["s"])
    if r.get("nx"):
        return "exchanged %d tiles (0 points)" % r["nx"]
    return "pass (0 points)"


def opus_prompt(eng, arm, st, last):
    p = lr.position_text({"cgp": st["cgp"], "last": last})
    if arm == "list":
        mv = eng(op="moves", cgp=st["cgp"], n=lr.LIST)
        p += "\n\nLegal moves by static equity (top %d of %d):\n" % (min(lr.LIST, mv["nall"]), mv["nall"])
        p += "\n".join("  %-22s score %3d  keep %-7s equity %6.1f" % (lr.notation(m), m["s"], m["lv"] or "-", m["eq"]) for m in mv["moves"])
    elif arm == "engine":
        sim = eng(op="sim", cgp=st["cgp"], secs=SIMS, cands=lr.CANDS)
        mv = eng(op="moves", cgp=st["cgp"], n=0)
        byp = {m["p"]: m for m in mv.get("moves", [])}
        name = lambda x: lr.notation(byp[x]) if x in byp else x
        if sim.get("solver"):
            p += "\n\nFew tiles are unseen, so the engine used its exact endgame / pre-endgame solver. It recommends: %s" % name(sim["best"])
        elif sim.get("cands"):
            p += "\n\nEngine analysis (%d iterations, %d-move lookahead), best first by win %%:\n" % (sim["iters"], sim["plies"])
            for c in sim["cands"]:
                p += "  %-22s score %3d  keep %-7s win %5.1f %%  equity %6.1f  (%d iterations%s)\n" % (
                    name(c["p"]), c["s"], c["lv"] or "-", 100 * c["w"], c["e"], c["n"], ", pruned early" if c.get("ig") else "")
    return p


def opus_move(eng, arm, gid, st, last, tag, turn, out_dir, rec):
    sysf, schf = files(arm)
    prompt = opus_prompt(eng, arm, st, last)
    for attempt in range(3):
        if cc.stop.is_set():
            raise Cut()
        r = cc.run_one(dict(job_id="%s_t%d_a%d" % (tag, turn, attempt), system_file=sysf, schema_file=schf, prompt=prompt),
                       out_dir, lr.MODEL, EFFORT)
        if r is None or not r.get("ok"):
            if cc.stop.is_set():
                raise Cut()
            rec["errors"] += 1
            continue
        rec["calls"] += 1
        rec["cost"] += r.get("cost_usd_list") or 0
        rec["out_tokens"] += (r.get("usage") or {}).get("output_tokens") or 0
        ch = r["output"]["choice"]
        res = eng(op="play", gid=gid, move=ch)
        if not res.get("err"):
            res["reason"], res["attempts"] = r["output"].get("reason", ""), attempt + 1
            return res
        rec["illegal"] += 1
        prompt += "\n\nYour previous answer %r was rejected: %s. Choose again." % (ch, res["err"])
    res = eng(op="play", gid=gid, move="pass")
    res["forced_pass"] = True
    return res


def play_game(p1, p2, g, out_dir):
    eng = lr.Engine(THREADS)
    gid = eng(op="new", seed=SEED + g)["gid"]
    first = eng(op="state", gid=gid)["turn"]
    seat = {first: p1, 1 - first: p2} if g % 2 == 0 else {first: p2, 1 - first: p1}
    p1seat = first if g % 2 == 0 else 1 - first
    rec = dict(g=g, seed=SEED + g, p1=p1, p2=p2, p1_first=g % 2 == 0, moves=[], calls=0, errors=0, illegal=0, cost=0.0, out_tokens=0)
    last, turn = None, 0
    while turn < 100:
        st = eng(op="state", gid=gid)
        if st.get("over"):
            break
        who = seat[st["turn"]]
        if who == "hasty":
            res = eng(op="bot", gid=gid, code="HASTY_BOT")
        elif who == "engine":
            res = eng(op="bot", gid=gid, code="SIMMING_BOT", secs=SIMS)
        else:
            res = opus_move(eng, who.split("-")[1], gid, st, last_text(last), "g%d_%s" % (g, who), turn, out_dir, rec)
        if res.get("err"):
            raise RuntimeError("game %d turn %d: %s" % (g, turn, res["err"]))
        res.update(player=who, turn=turn, bag=st["bag"], scores=st["scores"])
        rec["moves"].append(res)
        last, turn = res, turn + 1
    st = eng(op="state", gid=gid)
    rec["final"] = [st["scores"][p1seat], st["scores"][1 - p1seat]]
    rec["spread"] = rec["final"][0] - rec["final"][1]
    eng.p.kill()
    return rec


def play(p1, p2, n, g0):
    path = D + "games_%s_vs_%s.jsonl" % (p1, p2)
    done = {json.loads(l)["g"] for l in open(path)} if os.path.exists(path) else set()
    todo = [g for g in range(g0, g0 + n) if g not in done]
    out_dir = D + "gameraw_%s_vs_%s" % (p1, p2)
    os.makedirs(out_dir + "/raw", exist_ok=True)
    if any(x.startswith("opus") for x in (p1, p2)):
        cc.CAP, cc.START_CAP = 0.94, 0.80
        threading.Thread(target=cc.watch, daemon=True).start()
        if cc.level() is None:
            cc.probe()
        lv = cc.level()
        if lv is not None and lv >= cc.START_CAP:
            sys.exit("not starting: usage %s >= %s" % (lv, cc.START_CAP))
    print("%s vs %s: %d games to play (%d done)" % (p1, p2, len(todo), len(done)), flush=True)
    with cf.ThreadPoolExecutor(int(os.environ.get("CONC", 2))) as ex, open(path, "a") as fo:
        futs = {ex.submit(play_game, p1, p2, g, out_dir): g for g in todo}
        for f in cf.as_completed(futs):
            try:
                r = f.result()
            except Cut:
                print("game %d cut by the usage guard (not recorded)" % futs[f], flush=True)
                continue
            with wlock:
                fo.write(json.dumps(r) + "\n")
                fo.flush()
            print("game %d: %s %d - %d %s  (calls %d, illegal %d, $%.2f list)" % (r["g"], p1, r["final"][0], r["final"][1], p2,
                                                                                 r["calls"], r["illegal"], r["cost"]), flush=True)


def summary():
    for fn in sorted(os.listdir(D)):
        if not (fn.startswith("games_") and fn.endswith(".jsonl")):
            continue
        G = lr.load_jsonl(D + fn)
        n = len(G)
        w = [1.0 if g["spread"] > 0 else 0.5 if g["spread"] == 0 else 0.0 for g in G]
        m, se = lr.ms(w)
        sm, sse = lr.ms([g["spread"] for g in G])
        calls = sum(g["calls"] for g in G)
        print("%-40s n=%3d  P1 win %.1f %% +- %.1f  spread %+.1f +- %.1f  Opus calls %d (illegal answers %d, forced passes %d)  $%.2f list"
              % (fn[6:-6], n, 100 * m, 100 * se, sm, sse, calls, sum(g["illegal"] for g in G),
                 sum(1 for g in G for x in g["moves"] if x.get("forced_pass")), sum(g["cost"] for g in G)))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "play":
        play(a[1], a[2], int(a[3]), int(a[4]) if len(a) > 4 else 0)
    elif a[0] == "summary":
        summary()
