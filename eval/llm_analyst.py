"""Claude Opus as an offline analyst: what do the engine's misses have in common? (Mac; one model call per run.)
Input: the candidate-coverage positions (data/llm/cover_out.jsonl of lumi/cand_cover.sh) where a play outside the teacher's top
100 by static equity came out clearly better (stage-3 win-% gain >= MINGAIN), and the pre-endgame positions where the teacher's
10 s choice lost most against the best play of the top 100; all values are from the simulation that knows the opponent's kept
tiles. The model explains each case, groups them into named concepts, and proposes for every concept a cheap rule that would
generate such candidate moves (rules are tested separately, not taken on trust).
  prompt   -> data/llm/analyst_jobs.jsonl (+ system / schema files)
  run      tools/claude_calls.py -> data/llm/out_analyst/results.jsonl
  show     prints the answer
Env: MINGAIN (default 1.0), NOUT (positions of the first kind, default 14), NLATE (of the second kind, default 8), CHUNK (cases
per call, default 8), EFFORT (default high; one call of 22 cases at max effort ran 35 min, 216k output tokens, then was flagged
by the model's safeguards)."""
import json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_reason as lr

D = lr.D
SYSTEM = """You are a world-class Scrabble expert and a careful analyst of engine play. Lexicon NWL23, standard board and tiles.
You are shown positions where a strong simulation engine (Macondo; it simulates the top 100 moves by static equity = score plus
the value of the tiles kept, two moves ahead, assuming a uniform random opponent rack) chose a move that a stronger judge rates
clearly worse than another move. The judge is the same simulation run much longer AND told which tiles the opponent kept after its
last play; win % values are the judge's. The opponent is a static program that always plays its highest-equity move.
Your job: explain each case concretely (what the better move achieves that the engine's move does not: lanes, hooks, bingo lines,
power tiles, the bag, going out, the opponent's likely tiles), then group the cases into a few named strategic concepts, and for
each concept propose a cheap, checkable rule that would add such moves to an engine's candidate list or change its choice. Be
specific and honest: say when a case looks like noise or depends only on knowing the opponent's tiles."""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["cases", "concepts", "summary"],
          "properties": {
              "cases": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["id", "why", "concept"],
                                                   "properties": {"id": {"type": "integer"}, "why": {"type": "string"},
                                                                  "concept": {"type": "string"}}}},
              "concepts": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                                      "required": ["name", "description", "ids", "rule", "needs_opponent_tiles"],
                                                      "properties": {"name": {"type": "string"}, "description": {"type": "string"},
                                                                     "ids": {"type": "array", "items": {"type": "integer"}},
                                                                     "rule": {"type": "string"},
                                                                     "needs_opponent_tiles": {"type": "boolean"}}}},
              "summary": {"type": "string"}}}


def cases():
    mingain = float(os.environ.get("MINGAIN", 1.0))
    inp = {o["id"]: o for o in lr.load_jsonl(D + "cover_in.jsonl")}
    prev = {o["i"]: o for o in lr.load_jsonl(D + "inferpos_test.jsonl")}
    out, late = [], []
    for o in lr.load_jsonl(D + "cover_out.jsonl"):
        if o.get("err") or not o.get("cover"):
            continue
        c = {x["p"]: x for x in o["cover"]}
        pin = next(x for x in o["cover"] if "in" in x.get("k", ""))
        pall = next(x for x in o["cover"] if "all" in x.get("k", ""))
        t = c.get(inp[o["id"]]["plays"][0])
        w3 = lambda x: 100 * x.get("w3", 0.0)
        if pall["r"] > 100 and w3(pall) - w3(pin) >= mingain:
            out.append((w3(pall) - w3(pin), o["id"], pin, pall, "outside"))
        bag = sum(lr.unseen_of(*lr.parse_cgp(inp[o["id"]]["cgp"])[:2]).values()) - 7
        if t and bag <= 7 and w3(pin) - w3(t) >= 5:
            late.append((w3(pin) - w3(t), o["id"], t, pin, "late"))
    out = sorted(out, key=lambda r: -r[0])[:int(os.environ.get("NOUT", 14))]
    late = sorted(late, key=lambda r: -r[0])[:int(os.environ.get("NLATE", 8))]
    return [(g, i, a, b, kind, inp[i], prev.get(i)) for g, i, a, b, kind in out + late]


def prompt():
    eng = lr.Engine(2)
    parts = []
    for g, i, worse, better, kind, x, pv in cases():
        mv = {m["p"]: m for m in eng(op="moves", cgp=x["cgp"], n=0)["moves"]}
        name = lambda p: lr.notation(mv[p]) if p in mv else p
        s = dict(cgp=x["cgp"], last=lr.last_play(pv, x["cgp"]) if pv else "unknown")
        parts.append("=== Case %d (%s)\n%s\nThe opponent actually kept: %s (the judge knew this)\n%s: %s (score %d, judge win %.1f %%)\n"
                     "Better move: %s (score %d, judge win %.1f %%; static-equity rank %d)\n"
                     % (i, "the better move is outside the engine's top 100 candidates" if kind == "outside" else "pre-endgame",
                        lr.position_text(s), " ".join(x["okeep"]) or "(nothing)",
                        "Best move among the engine's 100 candidates" if kind == "outside" else "Engine's choice (10 s)", name(worse["p"]), worse["s"], 100 * worse.get("w3", 0.0),
                        name(better["p"]), better["s"], 100 * better.get("w3", 0.0), better["r"]))
    open(D + "system_analyst.txt", "w").write(SYSTEM)
    json.dump(SCHEMA, open(D + "schema_analyst.json", "w"))
    ch = int(os.environ.get("CHUNK", 8))  # cases per call (one call with all 22 at max effort: 216k output tokens, then flagged)
    with open(D + "analyst_jobs.jsonl", "w") as f:
        for k in range(0, len(parts), ch):
            f.write(json.dumps(dict(job_id="analyst_p%d" % (k // ch), system_file=D + "system_analyst.txt",
                                    schema_file=D + "schema_analyst.json", prompt="\n".join(parts[k:k + ch]))) + "\n")
    print("%d cases in calls of %d -> %sanalyst_jobs.jsonl (%d characters)" % (len(parts), ch, D, sum(map(len, parts))))


def run():
    sys.exit(subprocess.call([sys.executable, "-I", "tools/claude_calls.py", D + "analyst_jobs.jsonl", D + "out_analyst",
                              "--model", lr.MODEL, "--effort", os.environ.get("EFFORT", "high"), "--workers", "3",
                              "--start-cap", "0.80", "--cap", "0.94"]))


def show():
    for o in lr.load_jsonl(D + "out_analyst/results.jsonl"):
        if not o.get("ok"):
            continue
        a = o["output"]
        print("== %s: cost $%.2f list, %s output tokens\n" % (o["job_id"], o.get("cost_usd_list") or 0, (o.get("usage") or {}).get("output_tokens")))
        for c in a["cases"]:
            print("%6d  [%s] %s" % (c["id"], c["concept"], c["why"]))
        print()
        for c in a["concepts"]:
            print("* %s (%d cases%s): %s\n  rule: %s" % (c["name"], len(c["ids"]), ", needs the opponent's tiles" if c["needs_opponent_tiles"] else "",
                                                         c["description"], c["rule"]))
        print("\n" + a["summary"])


if __name__ == "__main__":
    {"prompt": prompt, "run": run, "show": show}[sys.argv[1]]()
