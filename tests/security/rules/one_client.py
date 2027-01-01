"""two parts read the same thing in two ways: who a request is from.  server/client.go says it, for the kept prompts, the queue, the places, the memory
for answers and the log.  Whoever reads the connection's address or the load balancer's header by himself can take somebody for another client"""
import re

from base import planted, rule


@rule("two-readers", "who a request is from says clientOf (server/client.go), which knows what a header may say", r"^server/(?!client\.go$)\w+\.go$")
def one_client(path, text):
    if path.endswith("_test.go"):
        return
    for number, line in enumerate(text.split("\n"), 1):
        if re.search(r"\.RemoteAddr\b|\"(?i:x-forwarded-for|x-real-ip|forwarded)\"", line.split("//")[0]):
            yield number, line


planted("one-client", "server/x.go", ["\tfrom := r.RemoteAddr\n", '\tfrom := r.Header.Get("X-Forwarded-For")\n', '\tfrom := r.Header.Get("X-Real-IP")\n'], "\t// r.RemoteAddr is the proxy's\n")
