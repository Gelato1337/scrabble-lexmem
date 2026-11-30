#!/usr/bin/env python3
"""MCP server (stdio, stdlib only): tools for a model to investigate ONE Scrabble position with the local Macondo engine
(~/.local/src/macondo/bin/lexmem_llm). Used by eval/llm_agent.py through Claude Code (claude -p --mcp-config ...).
Env: SCRABBLE_POS (position id in data/llm/scen.jsonl), SCRABBLE_RUN (run tag, for the log), SCRABBLE_ROOT (repo root),
MACONDO, SIM_BUDGET (simulate calls allowed, default 12). Every call is logged to data/llm/agent_logs/<run>_<pos>.jsonl.
Moves are written as in the prompt: coordinates + the whole word ("8H WORD", "H8 WORD", lowercase = blank), "exch LETTERS",
"pass"."""
import collections, json, os, subprocess, sys, time

ROOT = os.environ.get("SCRABBLE_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAC = os.path.expanduser(os.environ.get("MACONDO", "~/.local/src/macondo"))
POS = int(os.environ["SCRABBLE_POS"])
RUN = os.environ.get("SCRABBLE_RUN", "agent")
BUDGET = int(os.environ.get("SIM_BUDGET", 12))
COLS = "ABCDEFGHIJKLMNO"
sys.path.insert(0, os.path.join(ROOT, "eval"))
import llm_reason as lr  # noqa: E402

scen = next(json.loads(l) for l in open(os.path.join(ROOT, "data/llm/scen.jsonl")) if json.loads(l)["id"] == POS)
CGP = scen["cgp"]
eng = subprocess.Popen([MAC + "/bin/lexmem_llm"], cwd=MAC, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                       stderr=subprocess.DEVNULL, text=True, env=dict(os.environ, THREADS="1", GOMEMLIMIT="2GiB"))
os.makedirs(os.path.join(ROOT, "data/llm/agent_logs"), exist_ok=True)
LOG = os.path.join(ROOT, "data/llm/agent_logs/%s_%d.jsonl" % (RUN, POS))
state = {"sims": 0}
_moves = None


def E(**req):
    eng.stdin.write(json.dumps(req) + "\n")
    eng.stdin.flush()
    return json.loads(eng.stdout.readline())


def all_moves():
    global _moves
    if _moves is None:
        _moves = E(op="moves", cgp=CGP, n=0)["moves"]
    return _moves


def squares(m):  # squares a tile play occupies, as "H8"-style names
    c = m["c"]
    if c[0].isdigit():
        r, col, dr, dc = int(c[:-1]) - 1, COLS.index(c[-1]), 0, 1
    else:
        r, col, dr, dc = int(c[1:]) - 1, COLS.index(c[0]), 1, 0
    return {"%s%d" % (COLS[col + k * dc], r + k * dr + 1) for k in range(len(m["w"]))}


def fmt(m):
    return "%-20s score %3d  keep %-7s equity %6.1f  tiles %d" % (lr.notation(m), m["s"], m["lv"] or "-", m["eq"], m["t"])


# ---------------------------------------------------------------- tools
def legal_moves(a):
    ms = all_moves()
    out = []
    for m in ms:
        if a.get("exchanges_only") and not m.get("x"):
            continue
        if a.get("line"):
            ln = str(a["line"]).upper().replace("ROW", "").replace("COLUMN", "").replace("COL", "").strip()
            if not m.get("c"):
                continue
            horiz = m["c"][0].isdigit()
            if ln.isdigit() and not (horiz and m["c"][:-1] == ln):
                continue
            if ln.isalpha() and not ((not horiz) and m["c"][0] == ln):
                continue
        if a.get("covers"):
            want = {s.upper() for s in a["covers"]}
            norm = {("%s%s" % (s[-1], s[:-1])) if s[0].isdigit() else s for s in want}  # accept "15O" or "O15"
            if not m.get("c") or not (squares(m) & norm):
                continue
        if a.get("keep"):
            lv = collections.Counter(m["lv"])
            if any(lv[ch] < n for ch, n in collections.Counter(a["keep"].upper().replace("BLANK", "?")).items()):
                continue
        if a.get("word_contains") and a["word_contains"].upper() not in (m.get("w") or "").upper():
            continue
        if a.get("min_tiles") is not None and m["t"] < int(a["min_tiles"]):
            continue
        if a.get("max_tiles") is not None and m["t"] > int(a["max_tiles"]):
            continue
        out.append(m)
    if a.get("sort") == "score":
        out.sort(key=lambda m: -m["s"])
    lim = max(1, min(int(a.get("limit", 25)), 60))
    head = "%d of %d legal moves match (showing %d, best first by %s):" % (len(out), len(ms), min(lim, len(out)), a.get("sort", "equity"))
    return head + "\n" + "\n".join(fmt(m) for m in out[:lim])


def check_move(a):
    r = E(op="find", cgp=CGP, move=a["move"])
    if r.get("err"):
        return "Not legal: " + r["err"]
    rank = next((k + 1 for k, m in enumerate(all_moves()) if m["p"] == r["p"]), None)
    return "Legal: score %d, keeps %s, static equity %.1f (rank %s of %d by static equity)" % (
        r["s"], r.get("lv") or "-", r["eq"], rank, len(all_moves()))


def simulate(a):
    if state["sims"] >= BUDGET:
        return "Simulation budget used up (%d calls). Decide with what you have." % BUDGET
    plays = a["moves"][:8]
    it = max(200, min(int(a.get("iterations", 1500)), 3000))
    kept = [k.upper().replace("BLANK", "?") for k in (a.get("opponent_kept") or [])]
    state["sims"] += 1
    t0 = time.time()
    r = E(op="evalsim", cgp=CGP, plays=plays, iters=it, kept=kept)
    if r.get("err"):
        state["sims"] -= 1
        return "Error: " + r["err"]
    byp = {m["p"]: m for m in all_moves()}
    lines = ["%d iterations per move, %s lookahead, opponent rack: %s (%.0f s; %d of %d simulate calls used)" % (
        it, "to the end of the game" if r["plies"] >= 99 else "%d-move" % r["plies"],
        "kept tiles drawn from %s + a refill" % kept if kept else "uniform from the unseen tiles", time.time() - t0, state["sims"], BUDGET)]
    for q, e in zip(plays, r["evals"]):
        se = 100 * (max(e["w"] * (1 - e["w"]), 1e-4) / max(1, e["n"])) ** 0.5
        name = lr.notation(byp[e["p"]]) if e["p"] in byp else q
        lines.append("  %-20s win %5.1f %% (+-%.1f)  equity %6.1f  score %3d  keep %s" % (name, 100 * e["w"], se, e["e"], e["s"], e["lv"] or "-"))
    lines.append("(moves in one call meet the same opponent racks and bags, so their differences are more precise than the +- shown)")
    return "\n".join(lines)


def opponent_replies(a):
    n = max(5, min(int(a.get("samples", 20)), 40))
    kept = [k.upper().replace("BLANK", "?") for k in (a.get("opponent_kept") or [])]
    r = E(op="replies", cgp=CGP, move=a["move"], n=n, kept=kept)
    if r.get("err"):
        return "Error: " + r["err"]
    reps = r["replies"]
    c = collections.Counter((x["p"], x.get("w"), x.get("c"), x["s"]) for x in reps)
    sc = [x["s"] for x in reps]
    lines = ["After %s, the opponent's reply (it plays its highest-equity move) over %d sampled racks%s:" % (
        a["move"], n, " with kept tiles from %s" % kept if kept else ""),
             "  mean score %.1f, max %d, bingos %d of %d" % (sum(sc) / len(sc), max(sc), sum(1 for x in reps if x.get("t") == 7), n)]
    for (p, w, co, s), k in c.most_common(10):
        lines.append("  %2d x  %s  (%d points)" % (k, "%s %s" % (co, w) if co else p, s))
    return "\n".join(lines)


def inference(a):
    return lr.kept_summary(scen["okeep_exact"], None)


TOOLS = [
    ("legal_moves", legal_moves, "List legal moves in this position, best first by static equity (or by score), with optional "
     "filters: line (a row number like '15' or a column letter like 'O': plays lying along it), covers (squares like 'O15': plays "
     "placing a tile on any of them, e.g. to block a hot spot), keep (letters the leave must contain, '?' = blank), word_contains, "
     "min_tiles / max_tiles, exchanges_only, sort ('equity' or 'score'), limit (default 25, max 60).",
     {"line": {"type": "string"}, "covers": {"type": "array", "items": {"type": "string"}}, "keep": {"type": "string"},
      "word_contains": {"type": "string"}, "min_tiles": {"type": "integer"}, "max_tiles": {"type": "integer"},
      "exchanges_only": {"type": "boolean"}, "sort": {"type": "string", "enum": ["equity", "score"]}, "limit": {"type": "integer"}}, []),
    ("check_move", check_move, "Check that a move is legal; gives its score, leave, static equity and rank.",
     {"move": {"type": "string"}}, ["move"]),
    ("simulate", simulate, "The engine's Monte Carlo simulation over exactly the moves you give (up to 8; its usual lookahead: 2 "
     "moves, or to about the end of the game in the pre-endgame), the same opponent racks and bags for every move. Optional "
     "opponent_kept: a list of kept-tile strings (e.g. ['S?', 'ER']) the opponent's kept tiles are drawn from on each iteration "
     "(repeat one to weight it), + a random refill; without it the opponent's rack is uniform. iterations 200-3000 (default 1500). "
     "Always include the move you are comparing against in the same call. Limited number of calls.",
     {"moves": {"type": "array", "items": {"type": "string"}}, "opponent_kept": {"type": "array", "items": {"type": "string"}},
      "iterations": {"type": "integer"}}, ["moves"]),
    ("opponent_replies", opponent_replies, "Play a move of yours and show what the opponent replies (its highest-equity move) "
     "over sampled racks: mean / max score, bingos, the most common replies. Optional opponent_kept as in simulate; samples 5-40.",
     {"move": {"type": "string"}, "opponent_kept": {"type": "array", "items": {"type": "string"}}, "samples": {"type": "integer"}}, ["move"]),
    ("opponent_inference", inference, "What the opponent's last play reveals about the tiles it kept (exact inference assuming it "
     "played its highest-equity move).", {}, []),
]


def log(rec):
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")


def reply(i, result=None, error=None):
    msg = {"jsonrpc": "2.0", "id": i}
    if error:
        msg["error"] = error
    else:
        msg["result"] = result
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def main():
    by = {t[0]: t for t in TOOLS}
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        mid, meth = msg.get("id"), msg.get("method")
        if meth == "initialize":
            reply(mid, {"protocolVersion": msg.get("params", {}).get("protocolVersion", "2025-06-18"),
                        "capabilities": {"tools": {}}, "serverInfo": {"name": "scrabble", "version": "1"}})
        elif meth == "tools/list":
            reply(mid, {"tools": [{"name": n, "description": d, "inputSchema": {"type": "object", "properties": p, "required": r}}
                                  for n, f, d, p, r in TOOLS]})
        elif meth == "tools/call":
            name, args = msg["params"]["name"], msg["params"].get("arguments") or {}
            t0 = time.time()
            try:
                text, err = by[name][1](args), False
            except Exception as e:  # a bad argument must come back to the model, not kill the server
                text, err = "Error: %s: %s" % (type(e).__name__, e), True
            log({"t": round(time.time() - t0, 1), "tool": name, "args": args, "result": text[:4000]})
            reply(mid, {"content": [{"type": "text", "text": text}], "isError": err})
        elif meth == "ping":
            reply(mid, {})
        elif mid is not None and not (meth or "").startswith("notifications/"):
            reply(mid, error={"code": -32601, "message": "unknown method %s" % meth})


if __name__ == "__main__":
    main()
