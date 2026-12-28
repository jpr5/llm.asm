#!/bin/sh
# test_get.sh -- get.sh against a server on this machine that answers 503 first, breaks off, has other bytes, or has nothing
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
t=$(mktemp -d)
bad=0
die() { echo "$*" >&2; exit 1; }
cat > "$t/server.py" <<'E'
import http.server, io, sys, tarfile
GOOD, seen = b"the right bytes\n" * 100, {}
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        n = seen[self.path] = seen.get(self.path, 0) + 1
        kind, body, code = self.path.split("/")[1], GOOD, 200
        if kind == "busy" and n < 3 or kind == "down": body, code = b"busy", 503
        if kind == "none": body, code = b"no", 404
        if kind == "other": body = b"other bytes"
        if kind == "archive":
            f = io.BytesIO()
            with tarfile.open(fileobj=f, mode="w:gz") as a:
                i = tarfile.TarInfo("top/a/file"); i.size = len(GOOD); a.addfile(i, io.BytesIO(GOOD))
            body = f.getvalue()
        if kind == "count": body = str(seen.get(self.path[6:], 0)).encode()
        self.send_response(code); self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body[:10] if kind == "cut" and n < 2 else body)
        self.close_connection = True
    def log_message(self, *a): pass
s = http.server.HTTPServer(("127.0.0.1", 0), H)
open(sys.argv[1] + "/port.new", "w").write(str(s.server_port)); import os; os.rename(sys.argv[1] + "/port.new", sys.argv[1] + "/port")
s.serve_forever()
E
python3 "$t/server.py" "$t" &
server=$!
trap 'kill $server; rm -rf "$t"' EXIT
n=0; while [ ! -f "$t/port" ] && [ $n -lt 50 ]; do sleep 0.2; n=$((n + 1)); done
u=http://127.0.0.1:$(cat "$t/port")
unset TLS_CACHE http_proxy HTTP_PROXY all_proxy ALL_PROXY
export TLS_FETCH_PAUSE=1 TLS_FETCH_SECONDS=20 TLS_ARCHIVES="$t/archives"
. "$here/get.sh"
python3 -c 'import sys; sys.stdout.write("the right bytes\n" * 100)' > "$t/right"
S=$(sha "$t/right")
fetch() { rm -f "$t/f"; (get "$S" "$t/f" "$@") > "$t/out" 2>&1; rc=$?; }
ok() { if "$@"; then echo "ok   $name"; else echo "FAIL $name"; sed 's/^/     /' "$t/out"; bad=1; fi; }
has() { [ $rc = 0 ] && cmp -s "$t/f" "$t/right"; }
hasnt() { [ $rc != 0 ] && [ ! -e "$t/f" ] && grep -qF "$1" "$t/out"; }
asked() { [ "$(curl -s "$u/count/$1")" = "$2" ]; }

name="503 twice, and then the file"; fetch "$u/busy/1"; ok has
name="one address is down: the other one has it"; fetch "$u/down/1" "$u/good/1"; ok has
name="a download that breaks off is tried again"; fetch "$u/cut/1"; ok has
name="other bytes from the first address aren't taken"; fetch "$u/other/1" "$u/good/2"; ok has
name="other bytes alone: an error, at once"; TLS_FETCH_SECONDS=600; fetch "$u/other/2"; ok hasnt "$u/other/2: not the file that is pinned"
name="and that address isn't asked twice"; ok asked other/2 1
name="nowhere: an error, at once"; fetch "$u/none/1"; ok hasnt "$u/none/1: the answer is 404"
name="a file in an archive"; fetch "$u/none/2" "$u/archive/1#top/a/file"; ok has
name="down for good: it gives up, and names the address and the answer"; TLS_FETCH_SECONDS=3; fetch "$u/down/2"; ok hasnt "$u/down/2: the answer is 503"
name="the caller's variables stay"; TLS_FETCH_SECONDS=20; rc=0; n=mine p=mine k=mine; rm -f "$t/f"; get "$S" "$t/f" "$u/busy/2" 2> "$t/out"; ok [ "$n$p$k" = mineminemine ]
TLS_FETCH_SECONDS=3
name="nobody answers at all"; fetch "http://127.0.0.1:1/x"; ok hasnt "http://127.0.0.1:1/x: curl: (7)"
TLS_CACHE=$t/cache
fetch "$u/good/3"
name="from the cache, without the server"; fetch "$u/none/3"; ok has
name="which it didn't ask"; ok asked none/3 0
echo changed > "$t/cache/$S"
name="a changed file in the cache isn't taken"; fetch "$u/good/4"; ok has
name="and is replaced"; ok cmp -s "$t/cache/$S" "$t/right"
exit $bad
