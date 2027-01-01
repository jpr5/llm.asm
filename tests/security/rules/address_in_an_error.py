"""An error of net/http has the whole address in its text: the one that was asked for, or the one that a server led on to.  A signed one opens the
file for whoever reads the log.  So what a request, or the making of one, failed with goes through internal/shown before anybody gets it."""
import re

from base import balanced, number_of, planted, rule

ASKS = re.compile(r"^[ \t]*(?:\w+, )?(\w+) :?= [^\n]*(?:\.Do\((?!func)|\.RoundTrip\(|\bhttp\.(?:NewRequest(?:WithContext)?|Get|Head|Post|PostForm)\()[^\n]*\n([^\n]*)", re.M)


@rule("secret-exposed", "what a request failed with is said by shown.Error (server/internal/shown): net/http's own error has the address with its signature", r"^server/.*\.go$")
def address_in_an_error(path, text):
    for m in ASKS.finditer(text):
        err, after = m[1], m[2]
        if err == "_" or re.search(r"\bif %s = shown\.Error\(%s\);" % (err, err), after):
            continue
        block = balanced(text, m.start(2) + after.index("{")) if re.search(r"\bif [^\n]*\b%s [!=]= nil[^\n]*\{$" % err, after) else ""
        if not block or re.search(r"\b%s\b" % err, re.sub(r"shown\.Error\(%s\)|errors\.(?:Is|As)\(%s, [^\n]*?\)|\bctx\.Err\(\)" % (err, err), "", block)):
            yield number_of(text, m.start()) + (m[0].startswith("\n")), m[0].split("\n")[0].strip()


planted("address-in-an-error", "server/x.go", ["	resp, err := c.Do(req)\n	if err != nil {\n		return nil, err\n	}\n", "	req, err := http.NewRequest(\"GET\", u, nil)\n	if err != nil {\n		return fmt.Errorf(\"%s: %w\", x, err)\n	}\n",
        "	r, err := http.Get(u)\n	if r != nil {\n		r.Body.Close()\n	}\n	return err\n"],
        "	resp, err := c.Do(req)\n	if err != nil {\n		return nil, shown.Error(err)\n	}\n	resp, err = c.Do(req)\n	if err = shown.Error(err); err != nil {\n		return err\n	}\n	r, err := c.Do(req)\n	if err != nil {\n		return \"\", nil\n	}\n"
        "	once.Do(func() {})\n	req, _ := http.NewRequest(\"GET\", own, nil)\n")
