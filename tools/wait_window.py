#!/usr/bin/env python3
"""Wait until the subscription's 5-hour window is below a level (default 0.5), then exit 0.
Reads the shared usage state of tools/claude_calls.py; when it is stale, a one-word Haiku call (its probe) refreshes it.
Also waits while another call runner on the same jobs is alive (PATTERN: a substring of its command line).
Usage: python3 -I tools/wait_window.py [LEVEL] [PATTERN]   Env: EVERY (seconds between checks, default 900)."""
import os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import claude_calls as cc

level = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
pattern = sys.argv[2] if len(sys.argv) > 2 else None
every = int(os.environ.get("EVERY", 900))
while True:
    busy = pattern and subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0
    st = cc.shared()  # only a fresh shared reading counts; when stale, probe (never trust an old value)
    if st is None:
        cc.probe()
        st = cc.shared()
    lv = max(v for k, v in st.items() if k in cc.windows and v is not None) if st else None
    print(time.strftime("%H:%M:%S"), "5h window", lv, "| other runner alive" if busy else "", flush=True)
    if not busy and lv is not None and lv < level:
        sys.exit(0)
    time.sleep(every)
