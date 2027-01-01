#!/bin/sh
# test_make_names.sh -- a name that is given to make runs nothing: every character that make or the shell could read as more than a name, in
# each variable of mk/names.mk, from the command line and from the environment.  And a usual name goes through as it is.  Some seconds
set -eu
cd "$(dirname "$0")/.."
T=$(mktemp -d); trap 'rm -rf "${T:?}"' EXIT
unset MAKEFLAGS MAKELEVEL MFLAGS
M=${MAKE:-make} bad=0 n=0
# a target of its own, behind the whole Makefile: what the recipes do with a name, unquoted
printf 'include Makefile\n.PHONY: tries\ntries:\n\t@printf "%%s" $(MODEL) > %s/said\n' "$T" > "$T/Makefile"
refused() { # WHAT NAME=VALUE: from the command line, and from the environment
	n=$((n + 1)); rm -f "$T/ran"
	for how in given env; do
		if [ $how = given ]; then "$M" -s -n -f "$T/Makefile" tries "$2" > "$T/out" 2>&1 && rc=0 || rc=$?
		else env "$2" "$M" -s -n -f "$T/Makefile" tries > "$T/out" 2>&1 && rc=0 || rc=$?; fi
		[ $rc != 0 ] && grep -q "has a character in it that make or the shell would run" "$T/out" || { echo "FAIL: $1, $how: taken"; bad=1; }
		[ ! -e "$T/ran" ] || { echo "FAIL: $1, $how: it ran"; bad=1; rm -f "$T/ran"; }
	done
}
NL='
'
for c in '$' '`' '"' "'" '\' ';' '&' '|' '<' '>' '(' ')' '{' '}' '!' '#' "$NL"; do refused "MODEL with $c" "MODEL=models/a${c}b.gguf"; done
refused "a command for make" "MODEL=a\$(shell touch $T/ran).gguf"
refused "a command for the shell" "MODEL=a;touch $T/ran;.gguf"
for v in $(sed -n '/^NAMES_GIVEN/,/[^\\]$/p' mk/names.mk | sed 's/^NAMES_GIVEN := //; s/\\$//'); do refused "$v" "$v=a\$(shell touch $T/ran)"; done
for good in models/Qwen3-0.6B_Q4.K@x+y=z,1:2%~.gguf '/a b/c.gguf'; do
	n=$((n + 1)); "$M" -s -f "$T/Makefile" tries "MODEL=$good" > "$T/out" 2>&1 || { echo "FAIL: $good is refused: $(tail -1 "$T/out")"; bad=1; }
	[ "$(cat "$T/said")" = "$(printf %s $good)" ] || { echo "FAIL: $good became $(cat "$T/said")"; bad=1; }
done
[ $bad = 0 ] && echo "test_make_names: ok, $n names"
exit $bad
