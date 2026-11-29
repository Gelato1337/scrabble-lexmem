"""Candidate coverage: are better plays hiding outside the teacher's candidate list? (CPU only; lumi/cand_cover.sh)
The teacher (Macondo's SIMMING_BOT) simulates the top 100 plays by static equity and prunes them as it goes (Stop99).
Here every legal play (up to COVER_MAX by static equity) is simulated with the opponent's TRUE kept tiles + a refill from
the bag (go/lexmem_simrack MODE=cover; positions = the rack-inference held-out positions, data/planinf_true.jsonl), in three
fresh stages: all plays briefly, the best ~30 longer, then the best play among the top 100 ("in"), the best of all ("all")
and the teacher's 10 s choice ("teacher", data/simrack_uni10.jsonl) again from scratch. The last stage is independent of the
selection, so w3(all) - w3(in) is an unbiased measure of what widening the list is worth under this judge.
prep      -> data/<PREFIX>_in.jsonl (env NPOS: first n positions)
analyze   <- data/<PREFIX>_out.jsonl
Env PREFIX (default cover). Stdlib only (runs with /usr/bin/python3). Zero values are left out of lexmem_simrack's JSON
(omitempty), so a missing w3 / e3 / we is 0."""
import os, sys, json, math
D = "data/"; PRE = os.environ.get("PREFIX", "cover")


def ms(v):  # mean, standard error
    n = len(v)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(v) / n
    return m, (math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1) / n) if n > 1 else float("nan"))


def bag_of(cgp):  # tiles in the bag, seen from the mover: 100 - board - own rack - 7 on the opponent's rack
    board, rack = cgp.split()[0], cgp.split()[1].split("/")[0]
    on = sum(1 for ch in board if ch.isalpha())
    return 100 - on - len(rack) - 7


def prep():
    best = {o["id"]: o.get("best") for o in map(json.loads, open(D + "simrack_uni10.jsonl"))}
    n, N = 0, int(os.environ.get("NPOS", 1 << 30))
    with open("%s%s_in.jsonl" % (D, PRE), "w") as f:
        for t in map(json.loads, open(D + "planinf_true.jsonl")):
            if n >= N:
                break
            b = best.get(t["id"])
            if not b:  # solver stage (<= 8 unseen) or error: the teacher did not simulate
                continue
            f.write(json.dumps(dict(id=t["id"], cgp=t["cgp"], okeep=t["okeep"], plays=[b])) + "\n")
            n += 1
    print("%d positions -> %s%s_in.jsonl" % (n, D, PRE), flush=True)


def analyze():
    inp = {o["id"]: o for o in map(json.loads, open("%s%s_in.jsonl" % (D, PRE)))}
    rows = [o for o in map(json.loads, open("%s%s_out.jsonl" % (D, PRE))) if o.get("cover") and not o.get("err")]
    nerr = sum(1 for o in map(json.loads, open("%s%s_out.jsonl" % (D, PRE))) if o.get("err"))
    print("%d positions analysed (%d errors); legal plays simulated per position: mean %.0f, max %d"
          % (len(rows), nerr, sum(o["nall"] for o in rows) / max(1, len(rows)), max(o["nall"] for o in rows)))
    have_end = any(c.get("we") for o in rows for c in o["cover"])
    G, GE, T, TE, EG, out_rows = [], [], [], [], [], []
    by_bag = {}
    for o in rows:
        c = {x["p"]: x for x in o["cover"]}
        pin = next(x for x in o["cover"] if "in" in x.get("k", ""))
        pall = next(x for x in o["cover"] if "all" in x.get("k", ""))
        teach = c.get(inp[o["id"]]["plays"][0])
        g = pall.get("w3", 0.0) - pin.get("w3", 0.0)
        G.append(100 * g)
        EG.append(pall.get("e3", 0.0) - pin.get("e3", 0.0))
        if have_end:
            GE.append(100 * (pall.get("we", 0.0) - pin.get("we", 0.0)))
        if teach:  # the teacher's play is always in stage 3 when it was found
            T.append(100 * (pin.get("w3", 0.0) - teach.get("w3", 0.0)))
            if have_end:
                TE.append(100 * (pin.get("we", 0.0) - teach.get("we", 0.0)))
        bag = bag_of(o.get("cgp") or inp[o["id"]]["cgp"])
        bk = "bag <= 7" if bag <= 7 else "bag 8-30" if bag <= 30 else "bag 31-60" if bag <= 60 else "bag > 60"
        by_bag.setdefault(bk, []).append(100 * g)
        if pall["r"] > 100:
            out_rows.append((g, o["id"], pin, pall, bag))
    n = len(rows)
    m, se = ms(G)
    print("\nWin-% per decision, stage 3 (fresh iterations, true kept tiles):")
    print("  best of ALL legal plays - best of the top 100:  %+.3f +- %.3f  (best play outside the top 100 in %d of %d positions, %.1f %%)"
          % (m, se, len(out_rows), n, 100.0 * len(out_rows) / n))
    m, se = ms(EG)
    print("     the same in equity (points):  %+.2f +- %.2f" % (m, se))
    if out_rows:
        gm, gse = ms([100 * r[0] for r in out_rows])
        print("     where the best play is outside the top 100:  %+.3f +- %.3f" % (gm, gse))
    if have_end:
        m, se = ms(GE)
        print("  same, judged by rollouts to the end of the game:  %+.3f +- %.3f" % (m, se))
    if T:
        m, se = ms(T)
        print("  best of the top 100 (true tiles, long sim) - teacher's 10 s choice:  %+.3f +- %.3f  (n=%d; reference)" % (m, se, len(T)))
    if TE:
        m, se = ms(TE)
        print("     same, judged by rollouts to the end:  %+.3f +- %.3f" % (m, se))
    print("\nBy tiles in the bag (best of all - best of top 100, win-%):")
    for k in ["bag > 60", "bag 31-60", "bag 8-30", "bag <= 7"]:
        if k in by_bag:
            m, se = ms(by_bag[k])
            print("  %-10s n=%4d  %+.3f +- %.3f" % (k, len(by_bag[k]), m, se))
    if out_rows:
        print("\nPlays outside the top 100 that came out best (n=%d):" % len(out_rows))
        kinds = {}
        for g, i, pin, pall, bag in out_rows:
            k = "exchange" if pall.get("x") else "pass" if pall["p"].startswith("(Pass") else "%d tiles" % pall["t"]
            kinds.setdefault(k, []).append(100 * g)
        for k, v in sorted(kinds.items(), key=lambda kv: -len(kv[1])):
            m, se = ms(v)
            print("  %-10s n=%4d  gain %+.3f +- %.3f" % (k, len(v), m, se))
        rk = [r[3]["r"] for r in out_rows]
        for lo, hi in [(101, 200), (201, 500), (501, 10 ** 9)]:
            v = [100 * r[0] for r in out_rows if lo <= r[3]["r"] <= hi]
            if v:
                m, se = ms(v)
                print("  static rank %s: n=%4d  gain %+.3f +- %.3f" % ("%d-%s" % (lo, hi if hi < 10 ** 9 else "") , len(v), m, se))
        print("\nLargest gains (id, bag, best of top 100 -> best of all, stage-3 win-%):")
        for g, i, pin, pall, bag in sorted(out_rows, key=lambda r: -r[0])[:15]:
            print("  %6d bag %2d  %-18s r%-3d s%-3d %.1f  ->  %-18s r%-4d s%-3d %.1f   (+%.1f)"
                  % (i, bag, pin["p"], pin["r"], pin["s"], 100 * pin.get("w3", 0.0), pall["p"], pall["r"], pall["s"], 100 * pall.get("w3", 0.0), 100 * g))


if __name__ == "__main__":
    {"prep": prep, "analyze": analyze}[sys.argv[1]]()
