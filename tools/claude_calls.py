#!/usr/bin/env python3
"""Run model calls through the Claude Code CLI (subscription), with a usage guard.
(Copy of harness-anatomy scripts/run_calls.py; shares its usage-state file.)

Usage: python3 -I run_calls.py JOBS_JSONL OUT_DIR [--model haiku] [--effort medium] [--workers 4]

JOBS_JSONL lines: {"job_id", "system_file", "schema_file", "prompt", "extra_args"?} (extra_args: more CLI flags, e.g. an
MCP server: ["--mcp-config", JSON, "--allowedTools", "mcp__name__*", "--max-turns", "40"]).
OUT_DIR/results.jsonl gets one line per finished call (jobs already ok there are skipped);
OUT_DIR/raw/<job>.jsonl keeps the full event stream.
Guard: every call reports the subscription windows. Readings are shared between all runs on this
machine through a state file, because several runs draw on the same windows. No new call starts at
>= --start-cap (lower for expensive models: calls already running keep spending after the last
reading), and at >= --cap running calls are stopped too (they rerun from scratch later). A run with
no fresh reading starts one call alone and waits for its reading before starting the rest.
"""
import concurrent.futures as cf
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time

CAP = START_CAP = 0.94
FRESH = 600  # seconds a shared reading stays usable
CALL_TIMEOUT = int(os.environ.get("CALL_TIMEOUT", 1200))  # seconds; the call is stopped and counts as failed (rerun later)
# one state file for every run on this machine (harness-anatomy's runner writes the same file), so all guards see one reading
STATE = os.environ.get("CLAUDE_USAGE_STATE", os.path.expanduser("~/coding/harness-anatomy/.usage_windows.json"))
stop = threading.Event()
have_reading = threading.Event()
first = threading.Lock()
procs = set()
lock = threading.Lock()
windows = {"five_hour": None, "seven_day": None}


def shared():
    """The latest reading any run on this machine wrote, if fresh."""
    try:
        st = json.load(open(STATE))
        return st if time.time() - st["t"] < FRESH else None
    except (OSError, ValueError, KeyError):
        return None


def publish():
    # one temp file per thread: workers publish at the same time; a lost write only delays a reading
    tmp = STATE + f".{os.getpid()}.{threading.get_ident()}"
    try:
        with open(tmp, "w") as fo:
            json.dump(dict(windows, t=time.time()), fo)
        os.replace(tmp, STATE)
    except OSError:
        pass


def level():
    """Highest window utilisation known now: own readings, or a fresher shared one."""
    st = shared()
    vals = [v for v in windows.values() if v is not None]
    if st:
        vals = [v for k in windows if (v := st.get(k)) is not None] or vals
    return max(vals) if vals else None


def watch():
    while not stop.is_set():
        lv = level()
        if lv is not None:
            have_reading.set()
            if lv >= CAP:
                halt(f"usage cap reached (shared reading): {lv}")
        time.sleep(10)


def claude_bin():
    found = sorted(glob.glob(os.path.expanduser(
        "~/.vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude")),
        key=lambda p: [int(x) for x in re.findall(r"code-(\d+)\.(\d+)\.(\d+)", p)[0]])
    return found[-1]


def probe():
    """A one-word Haiku call, only to get a fresh reading of the usage windows before real calls start."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE_CODE", "CLAUDECODE", "VSCODE"))}
    cmd = [claude_bin(), "-p", "--model", "haiku", "--tools", "", "--strict-mcp-config", "--setting-sources", "",
           "--no-session-persistence", "--output-format", "stream-json", "--verbose", "--system-prompt", "Reply with: ok"]
    try:
        with tempfile.TemporaryDirectory() as d:
            out = subprocess.run(cmd, input="ok", capture_output=True, text=True, cwd=d, env=env, timeout=120).stdout
    except (subprocess.TimeoutExpired, OSError):
        return
    for line in out.split("\n"):
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if m.get("type") == "rate_limit_event":
            w = m["rate_limit_info"].get("unifiedWindows", {})
            for k in windows:
                if k in w:
                    windows[k] = w[k]["utilization"]
            publish()


def run_one(job, out_dir, model, effort):
    if not first.acquire(blocking=False):  # every call but the first waits for a reading
        have_reading.wait(timeout=180)
    lv = level()
    if lv is not None and lv >= START_CAP and not stop.is_set():
        print(f"!! no new calls: usage {lv} >= start cap {START_CAP}", flush=True)
        stop.set()  # running calls finish unless the hard cap is reached
    if stop.is_set():
        return None
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE_CODE", "CLAUDECODE", "VSCODE"))}
    cmd = [claude_bin(), "-p", "--model", model, "--effort", effort, "--tools", "", "--strict-mcp-config",
           "--setting-sources", "", "--no-session-persistence", "--output-format", "stream-json", "--verbose",
           "--system-prompt", open(job["system_file"]).read(),
           "--json-schema", json.dumps(json.load(open(job["schema_file"])))] + job.get("extra_args", [])
    raw_path = raw_file(out_dir, job["job_id"])
    t0 = time.time()
    rec = {"job_id": job["job_id"], "ok": False}
    with tempfile.TemporaryDirectory() as d, open(raw_path, "w") as raw:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, cwd=d, env=env)
        with lock:
            procs.add(p)
        timed_out = threading.Event()
        def kill():  # a stalled call (seen: hours with no output after a dropped connection) must not hold a worker forever
            timed_out.set()
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()  # the CLI can ignore SIGTERM while its connection hangs
        timer = threading.Timer(CALL_TIMEOUT, kill)
        timer.start()
        p.stdin.write(job["prompt"])
        p.stdin.close()
        for line in p.stdout:
            raw.write(line)
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if m.get("type") == "rate_limit_event":
                w = m["rate_limit_info"].get("unifiedWindows", {})
                for k in windows:
                    if k in w:
                        windows[k] = w[k]["utilization"]
                        rec[k] = w[k]["utilization"]
                publish()
                have_reading.set()
                if any(v is not None and v >= CAP for v in windows.values()):
                    halt(f"usage cap reached: {windows}")
            elif m.get("type") == "result":
                rec["ok"] = (not m.get("is_error")) and m.get("structured_output") is not None
                rec["output"] = m.get("structured_output")
                rec["usage"] = {k: m.get("usage", {}).get(k) for k in
                                ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")}
                rec["thinking_tokens"] = (m.get("usage", {}).get("output_tokens_details") or {}).get("thinking_tokens")
                rec["cost_usd_list"] = m.get("total_cost_usd")
                rec["model"] = list((m.get("modelUsage") or {}).keys())
                if not rec["ok"]:
                    rec["error"] = str(m.get("result"))[:500]
        p.wait()
        timer.cancel()
        if timed_out.is_set():
            rec["ok"], rec["error"] = False, "timeout after %d s" % CALL_TIMEOUT
        with lock:
            procs.discard(p)
        if p.returncode and not rec.get("error"):
            rec["error"] = f"rc={p.returncode} " + p.stderr.read()[-500:]
    rec["seconds"] = round(time.time() - t0, 1)
    have_reading.set()  # a first call that ended without a reading must not block the rest
    if stop.is_set() and not rec["ok"]:
        rec["error"] = "stopped by usage guard"
    return rec


def raw_file(out_dir, job_id):
    return os.path.join(out_dir, "raw", job_id.replace("/", "__") + ".jsonl")


def recover(jobs_path, out_dir):
    """Append to results.jsonl the finished calls that exist only as raw output (the run that made
    them died before recording). Only raw files written after the jobs file are taken."""
    res_path = os.path.join(out_dir, "results.jsonl")
    done = set()
    if os.path.exists(res_path):
        done = {json.loads(l)["job_id"] for l in open(res_path) if json.loads(l).get("ok")}
    since, n = os.path.getmtime(jobs_path), 0
    with open(res_path, "a") as fo:
        for job in map(json.loads, open(jobs_path)):
            p = raw_file(out_dir, job["job_id"])
            if job["job_id"] in done or not os.path.exists(p) or os.path.getmtime(p) < since:
                continue
            rec = {"job_id": job["job_id"], "ok": False}
            for line in open(p):
                try:
                    m = json.loads(line)
                except ValueError:
                    continue
                if m.get("type") == "rate_limit_event":
                    w = m["rate_limit_info"].get("unifiedWindows", {})
                    rec.update({k: w[k]["utilization"] for k in windows if k in w})
                elif m.get("type") == "result" and not m.get("is_error") and m.get("structured_output") is not None:
                    u = m.get("usage", {})
                    rec.update(ok=True, output=m["structured_output"], usage={k: u.get(k) for k in (
                        "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")},
                        thinking_tokens=(u.get("output_tokens_details") or {}).get("thinking_tokens"),
                        cost_usd_list=m.get("total_cost_usd"), model=list((m.get("modelUsage") or {}).keys()),
                        seconds=round((m.get("duration_ms") or 0) / 1000, 1), recovered=True)
            if rec["ok"]:
                fo.write(json.dumps(rec) + "\n")
                n += 1
    return n


def halt(msg):
    if not stop.is_set():
        print("!!", msg, flush=True)
        stop.set()
        with lock:
            for p in procs:
                p.kill()  # SIGKILL: the CLI can ignore SIGTERM, and a call left running kept spending to 101 % (Nov 30)


def main():
    jobs_path, out_dir = sys.argv[1:3]
    arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    model, effort, workers = arg("--model", "haiku"), arg("--effort", "medium"), int(arg("--workers", "4"))
    global CAP, START_CAP
    CAP = float(arg("--cap", CAP))
    START_CAP = min(CAP, float(arg("--start-cap", CAP)))
    threading.Thread(target=watch, daemon=True).start()
    os.makedirs(os.path.join(out_dir, "raw"), exist_ok=True)
    res_path = os.path.join(out_dir, "results.jsonl")
    n_rec = recover(jobs_path, out_dir)
    if n_rec:
        print(f"recovered {n_rec} finished calls from raw output", flush=True)
    done = set()
    if os.path.exists(res_path):
        done = {json.loads(l)["job_id"] for l in open(res_path) if json.loads(l).get("ok")}
    jobs = [j for j in map(json.loads, open(jobs_path)) if j["job_id"] not in done]
    print(f"{len(jobs)} jobs to run ({len(done)} already done), model={model} effort={effort} workers={workers}", flush=True)
    if jobs and level() is None:
        probe()
    lv = level()
    if jobs and lv is not None and lv >= START_CAP:
        print(f"!! not starting: usage {lv} >= start cap {START_CAP} for {model}", flush=True)
        sys.exit(3)
    n_ok = n_fail = 0
    with cf.ThreadPoolExecutor(workers) as ex, open(res_path, "a") as fo:
        futs = [ex.submit(run_one, j, out_dir, model, effort) for j in jobs]
        for f in cf.as_completed(futs):
            try:
                rec = f.result()
            except Exception as e:  # one broken call must not stop the recording of the others
                print(f"ERR worker raised {type(e).__name__}: {e}", flush=True)
                n_fail += 1
                continue
            if rec is None:
                continue
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            n_ok += rec["ok"]
            n_fail += not rec["ok"]
            u = rec.get("usage") or {}
            print(f"{'ok ' if rec['ok'] else 'ERR'} {rec['job_id']}  {rec['seconds']}s  out={u.get('output_tokens')} "
                  f"5h={rec.get('five_hour')} 7d={rec.get('seven_day')} {rec.get('error', '')[:120]}", flush=True)
    print(f"finished: {n_ok} ok, {n_fail} failed, windows={windows}", flush=True)
    sys.exit(3 if stop.is_set() else 0)


if __name__ == "__main__":
    main()
