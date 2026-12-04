#!/bin/bash
# Restart the Yo-gurt app safely (see the memory note "restart only at rest"):
#   - only if the robot is in IDLE, SAFE_STOP or KILLED with the arm at home (or the app is not running);
#   - never starts a second copy: the old process must be gone first (SIGINT, then SIGTERM after 20 s).
# Usage: ~/yo-gurt/restart_app.sh [config overlay, default config/act_v2.yaml]
set -u
cd ~/yo-gurt || exit 1
CONFIG=${1:-config/act_v2.yaml}
LOG=runs/2026-12-03_act_v2/yogurt_ui.log
app_pid() { pgrep -f "^/home/gurt/yo-gurt/.venv/bin/python .venv/bin/yogurt pi"; }

pid=$(app_pid)
if [ -n "$pid" ]; then
    status=$(curl -s -m 4 -u gurt:gurt http://127.0.0.1:8080/api/status)
    if [ -n "$status" ]; then
        verdict=$(printf '%s' "$status" | .venv/bin/python -c '
import json, sys
s = json.load(sys.stdin); a = s["arm"]
home = (not a["connected"]) or a["pos"]["shoulder_lift"] < -80
ok = s["state"] in ("IDLE", "SAFE_STOP", "KILLED") and home
print("ok" if ok else "refuse: state %s, shoulder_lift %s" % (s["state"], a["pos"]["shoulder_lift"]))')
        if [ "$verdict" != ok ]; then echo "$verdict - not restarting"; exit 2; fi
    fi
    echo "stopping app pid $pid"
    kill -INT "$pid"
    for i in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    if kill -0 "$pid" 2>/dev/null; then echo "no exit after SIGINT - SIGTERM"; kill -TERM "$pid"; sleep 10; fi
    if kill -0 "$pid" 2>/dev/null; then echo "app pid $pid still alive - not starting another"; exit 1; fi
fi
if [ -n "$(app_pid)" ]; then echo "another app process is running - not starting"; exit 1; fi
(setsid nohup .venv/bin/yogurt pi --config "$CONFIG" >> "$LOG" 2>&1 < /dev/null &)
for i in $(seq 1 60); do
    curl -s -m 2 -o /dev/null -u gurt:gurt http://127.0.0.1:8080/api/status && { echo "app started with $CONFIG (pid $(app_pid))"; exit 0; }
    sleep 2
done
echo "app did not come up in 120 s - see $LOG"; exit 3
