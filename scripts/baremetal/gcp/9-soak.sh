#!/bin/sh
# 9-soak.sh [N] -- N requests (default 300), each on a connection of its own,
# against the running instance: /healthz, /v1/models without and with the
# token, a short chat completion, in turn. Every request has 15 s; a lost
# one is reported with its number and kind, and whether the time went into
# the handshake or into the answer. At the end the image's own
# counters (the "nic" member of /v1/internal/boot: frames, drops by reason,
# what the card driver saw) are printed and kept in out/soak-boot.json.
# Direct to an external address, or through an IAP tunnel, which adds its
# own delays and failures: for a verdict on the card run it with
# TIE_EXTERNAL_IP=1 at 3-launch.sh if the project allows, and in both queue
# formats.
. "$(dirname "$0")/config.sh"
need instance 3-launch.sh
N=${1:-300}
tunnel_open
trap tunnel_close EXIT
console_pin || exit 1
URL="$URL" PIN="$PIN" TUNNEL="$TUNNEL" TOKEN_FILE="$TOKEN_FILE" RIGS="$RIGS" N="$N" OUT="$OUT" python3 - <<'PY'
import json, os, sys, time, urllib.error
sys.path.insert(0, os.environ["RIGS"])
import rig
url, n = os.environ["URL"], int(os.environ["N"])
with open(os.environ["TOKEN_FILE"]) as f:
    token = f.read().strip()
body = json.dumps({"messages": [{"role": "user", "content": "soak"}], "max_tokens": 4})
kinds = [("healthz", "/healthz", "", None, 200),
         ("models without the token", "/v1/models", "", None, 401 if token else 200),
         ("models", "/v1/models", token, None, 200),
         ("chat", "/v1/chat/completions", token, body, 200)]


def request(path, tok, data, times=None):
    return rig.request(url + path, tok, data, 15, os.environ["PIN"], os.environ["TUNNEL"], times)


lost, slow, t_all = [], 0, time.time()
for i in range(n):
    name, path, tok, data, want = kinds[i % len(kinds)]
    # where the time went: until the connection stood (the handshake), then
    # until the answer was read; and the local port, to find it in a capture
    t = {}
    try:
        code = request(path, tok, data, t)[0]
    except urllib.error.HTTPError as e:
        code = e.code
    except OSError as e:
        code = str(e)
    dt, t_conn, port = t["total"], t["connect"], t["port"]
    where = "no connection" if t_conn is None else "connected in %.1f s from port %d" % (t_conn, port)
    if code != want:
        lost.append((i, name, code, dt))
        print("LOST request %d (%s): %s after %.1f s (%s)" % (i, name, code, dt, where), flush=True)
    elif dt > 2:
        slow += 1
        print("slow request %d (%s): %.1f s (%s)" % (i, name, dt, where), flush=True)
print("%d requests in %.0f s: %d lost, %d slower than 2 s" % (n, time.time() - t_all, len(lost), slow))
try:
    boot = json.loads(request("/v1/internal/boot", token, None)[1])
    json.dump(boot, open(os.environ["OUT"] + "/soak-boot.json", "w"), indent=1)
    print("the image's counters: %s" % json.dumps(boot.get("nic", "(none in this image)")))
except urllib.error.HTTPError as e:
    print("no /v1/internal/boot: %s" % e)
except (OSError, ValueError, rig.Refused) as e:
    lost.append((n, "boot", str(e), 0))
    print("no answer from /v1/internal/boot: %s" % e)
sys.exit(1 if lost else 0)
PY
