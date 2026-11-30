"""Claude Opus as an investigating agent: the engine-arm prompt of eval/llm_reason.py, plus tools to test its own ideas with the
engine (tools/scrabble_mcp.py through Claude Code's MCP support: legal moves with filters, move check, simulation of any moves
with optional assumed opponent tiles, the opponent's replies after a move, the inference). Same positions, same judge
(eval/llm_reason.py judge picks up data/llm/out_agent_<effort>/ as the arm "agent_<effort>").
  jobs [EFFORT]   -> data/llm/jobs_agent_<EFFORT>.jsonl; env IDX (positions by index in scen.jsonl, comma separated) or
                   SCEN (scenario names, comma separated; default pre-endgame,tiles-matter,close-call)
  run [EFFORT]    tools/claude_calls.py on them (env WORKERS, default 2; CALL_TIMEOUT default 1800)
  tools           how the agents used the tools (data/llm/agent_logs/)
Env: SIM_BUDGET (simulate calls per decision, default 12), MAXTURNS (default 40)."""
import collections, json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_reason as lr

D = lr.D
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AGENT = ("\nYou can investigate before you answer. Tools (the scrabble server): legal_moves (with filters: a line, squares to "
         "cover, letters to keep, ...), check_move, simulate (the engine's simulation over any moves you choose, optionally with "
         "assumed opponent kept tiles), opponent_replies (what the opponent plays after a move of yours), opponent_inference. "
         "Use them to test what the engine may miss: moves outside its list (blocks of a hot spot or bingo line, set-ups, keeping "
         "key tiles, exchanges, going out, playing to empty or not empty the bag), what the opponent can do after the leading "
         "moves, and how the opponent's likely kept tiles change the comparison (pass them to simulate as opponent_kept). "
         "simulate decides: compare your idea with the engine's best move IN THE SAME CALL, with enough iterations for the "
         "difference you care about. You have at most %d simulate calls; most positions need only a few, and when the "
         "engine's best is clearly right, say so and stop.\n"
         "Finally give, for each move you considered seriously, the probability that it is the best move (sum at most 1), the "
         "moves outside the engine's list that you tested (proposals), your choice and a short reason (at most 80 words).")


def write_jobs(effort):
    budget = int(os.environ.get("SIM_BUDGET", 12))
    allp = lr.load_jsonl(D + "scen.jsonl")
    if os.environ.get("IDX"):
        sc = [allp[int(k)] for k in os.environ["IDX"].split(",")]
    else:
        want = os.environ.get("SCEN", "pre-endgame,tiles-matter,close-call").split(",")
        sc = [s for s in allp if s["scen"] in want]
    E = {o["id"]: o for o in lr.load_jsonl(D + "engine.jsonl")}
    sysf = D + "system_agent.txt"
    open(sysf, "w").write(lr.SYSTEM + AGENT % budget)
    schf = D + "schema_engine.json"
    json.dump(lr.SCHEMA_ENGINE, open(schf, "w"))
    path = D + "jobs_agent_%s.jsonl" % effort
    k = 0
    with open(path, "w") as f:
        for s in sc:
            e = E.get(s["id"])
            if not e or e["sim"].get("solver") or not e["sim"].get("cands"):
                continue
            sim = e["sim"]
            byp = {m["p"]: m for m in e["moves"]}
            p = lr.position_text(s)
            p += "\n\nEngine analysis (%d iterations, %d-move lookahead), best first by win %%:\n" % (sim["iters"], sim["plies"])
            for c in sim["cands"]:
                m = byp.get(c["p"])
                p += "  %-22s score %3d  keep %-7s win %5.1f %%  equity %6.1f  (%d iterations%s)\n" % (
                    lr.notation(m) if m else c["p"], c["s"], c["lv"] or "-", 100 * c["w"], c["e"], c["n"], ", pruned early" if c.get("ig") else "")
            p += "\nWhat the opponent's last play reveals:\n" + lr.kept_summary(s["okeep_exact"], None)
            tag = "agent_%s" % effort
            mcp = {"mcpServers": {"scrabble": {"command": sys.executable, "args": [os.path.join(ROOT, "tools/scrabble_mcp.py")],
                                               "env": {"SCRABBLE_POS": str(s["id"]), "SCRABBLE_RUN": tag, "SCRABBLE_ROOT": ROOT,
                                                       "SIM_BUDGET": str(budget)}}}}
            extra = ["--mcp-config", json.dumps(mcp), "--allowedTools", "mcp__scrabble__*",
                     "--max-turns", os.environ.get("MAXTURNS", "40")]
            f.write(json.dumps(dict(job_id="%s_%d" % (tag, s["id"]), system_file=sysf, schema_file=schf, prompt=p, extra_args=extra)) + "\n")
            k += 1
    print("%d jobs -> %s" % (k, path))


def run(effort):
    env = dict(os.environ)
    env.setdefault("CALL_TIMEOUT", "1800")
    sys.exit(subprocess.call([sys.executable, "-I", "tools/claude_calls.py", D + "jobs_agent_%s.jsonl" % effort, D + "out_agent_%s" % effort,
                              "--model", lr.MODEL, "--effort", effort, "--workers", os.environ.get("WORKERS", "2"),
                              "--start-cap", "0.80", "--cap", "0.94"], env=env))


def tools_summary():
    calls, per = collections.Counter(), []
    for fn in sorted(os.listdir(D + "agent_logs")):
        if not fn.startswith("agent_"):
            continue
        L = lr.load_jsonl(D + "agent_logs/" + fn)
        c = collections.Counter(x["tool"] for x in L)
        calls.update(c)
        per.append((fn, dict(c), round(sum(x["t"] for x in L))))
    print("tool calls in total:", dict(calls))
    for fn, c, t in per:
        print("  %-28s %s  (%d s in tools)" % (fn, c, t))


if __name__ == "__main__":
    a = sys.argv[1:]
    eff = a[1] if len(a) > 1 else "high"
    {"jobs": lambda: write_jobs(eff), "run": lambda: run(eff), "tools": tools_summary}[a[0]]()
