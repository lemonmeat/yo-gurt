"""Unattended grasp run with a watchdog: start Check, follow the state machine through the web API, and send the
arm home (Return) after max_attempts failed grasps, on Safe Stop, on a hot servo, or when time runs out.
Writes a timeline of states, details and arm poses.   python3 watch_run.py LOGFILE [max_attempts] [timeout_s]"""
import base64, json, sys, time, urllib.request

URL, AUTH = "http://127.0.0.1:8080", "Basic " + base64.b64encode(b"gurt:gurt").decode()
out = open(sys.argv[1], "a", buffering=1)
max_attempts = int(sys.argv[2]) if len(sys.argv) > 2 else 3
timeout_s = float(sys.argv[3]) if len(sys.argv) > 3 else 480
HOT_C = 55
HOT_FOR_S = 3      # a servo must read hot this long: single bad reads (e.g. 102 C for one read) happen

def api(path, body=None):
    req = urllib.request.Request(URL + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": AUTH, "Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=10))

def note(msg):
    out.write(f"{time.strftime('%H:%M:%S')} {msg}\n")

def home(why):
    note(f"WATCHDOG: {why} -> Return (send the arm home)")
    api("/api/state", {"state": "RETURN"})

started, last_state, last_detail, sent_home, hot_since = time.monotonic(), None, None, False, None
note(f"start: Check, at most {max_attempts} grasp attempts, {timeout_s:.0f} s")
api("/api/state", {"state": "CHECK"})
time.sleep(1)
while True:
    try:
        d = api("/api/status")
    except Exception as e:
        note(f"status failed: {e}"); time.sleep(1); continue
    state, detail, attempts = d["state"], d["detail"], d["request"]["attempts"]
    pos = {j: round(v, 1) for j, v in d["arm"]["pos"].items()}
    hot = max(h["temp_c"] for h in d["arm"]["health"].values()) if d["arm"].get("health") else 0
    hot_since = (hot_since or time.monotonic()) if hot >= HOT_C else None
    if state != last_state:
        note(f"== {state} (attempt {attempts}) pos {pos} max temp {hot} C")
        last_state = state
    if detail != last_detail and not detail.startswith("ACT policy is grasping"):
        note(f"   {detail}")
    elif detail != last_detail and int(time.monotonic()) % 2 == 0:
        note(f"   {detail} | pos {pos}")
    last_detail = detail
    if state == "KILLED":
        note("arm KILLED (disconnected/fault): stopping, nothing more sent"); break
    if not sent_home:
        if state == "SAFE_STOP":
            sent_home = True; home("entered Safe Stop")
        elif state == "CHECK" and attempts >= max_attempts:
            sent_home = True; home(f"{attempts} grasp attempts failed")
        elif hot >= HOT_C and time.monotonic() - hot_since >= HOT_FOR_S:
            sent_home = True; home(f"servo at {hot} C for {HOT_FOR_S} s")
        elif hot >= HOT_C:
            note(f"   a servo reads {hot} C (waiting {HOT_FOR_S} s before acting: may be a bad read)")
        elif time.monotonic() - started > timeout_s:
            sent_home = True; home("time is up")
    if state == "IDLE":
        note(f"done: back in Idle after {time.monotonic() - started:.0f} s, {attempts} grasp attempt(s)"); break
    time.sleep(0.25)
