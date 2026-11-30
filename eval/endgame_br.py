"""Best response to the opponent's known policy in the endgame (go/lexmem_br; lumi/endgame_br.sh), CPU only.
Positions: the first position with an empty bag (unseen <= 7), or with exactly 8 unseen tiles (one in the bag), of
HastyBot-vs-HastyBot games, from the side of the player on turn. Baseline: Macondo's solver (SIMMING_BOT: minimax endgame
search / pre-endgame solver, which assume a perfect opponent) for every move of ours; best response: the first move with the
best result when the rest of the game is played out with the solver for us and HastyBot for the opponent (deterministic;
with 8 unseen averaged over the 8 possible bag tiles, equal weights). Both play the rest of the game the same way, so the
difference is what modelling the opponent is worth at this one decision (a lower bound for modelling it at every decision).
analyze FILE...  e.g. data/br7_out.jsonl data/br8_out.jsonl. Stdlib only."""
import json, math, sys


def ms(v):
    n = len(v)
    m = sum(v) / n
    return m, (math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1) / n) if n > 1 else float("nan"))


def won(sp):
    return 1.0 if sp > 0 else 0.5 if sp == 0 else 0.0


def analyze(path):
    rows = [json.loads(l) for l in open(path) if l.startswith("{")]  # Macondo's pre-endgame solver can print a board to stdout
    ok = [o for o in rows if not o.get("err") and o.get("cands")]
    print("\n%s: %d positions (%d errors)" % (path, len(ok), len(rows) - len(ok)))
    dw = [100 * (o["cands"][0]["win"] - o["basew"]) for o in ok]
    ds = [o["cands"][0]["sp"] - o["base"] for o in ok]
    same = sum(1 for o in ok if o["cands"][0]["win"] == o["basew"] and o["cands"][0]["sp"] == o["base"])
    m, se = ms(dw)
    print("  win-%% (expected over the bag splits): solver %.1f %%, best response %.1f %%: %+.2f +- %.2f per position"
          % (100 * sum(o["basew"] for o in ok) / len(ok), 100 * sum(o["cands"][0]["win"] for o in ok) / len(ok), m, se))
    m, se = ms(ds)
    print("  final spread: %+.2f +- %.2f points; best response no better than the solver in %d of %d positions" % (m, se, same, len(ok)))
    tw = [100 * (won(o["truer"]) - won(o["trueb"])) for o in ok]
    m, se = ms(tw)
    print("  on the true bag split: win-%% %+.2f +- %.2f, spread %+.2f" % (m, se, sum(o["truer"] - o["trueb"] for o in ok) / len(ok)))
    print("  true split: loss/tie -> win %d, win -> loss/tie %d"
          % (sum(1 for o in ok if o["truer"] > 0 >= o["trueb"]), sum(1 for o in ok if o["trueb"] > 0 >= o["truer"])))
    close = [o for o in ok if abs(o["base"]) <= 30]
    if close:
        m, se = ms([100 * (o["cands"][0]["win"] - o["basew"]) for o in close])
        print("  close (solver's final spread within 30): n=%d, win-%% %+.2f +- %.2f" % (len(close), m, se))


if __name__ == "__main__":
    for p in sys.argv[2:]:
        analyze(p)
