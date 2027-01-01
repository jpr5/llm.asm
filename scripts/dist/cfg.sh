# cfg.sh -- LLM.CFG as the no-OS images read it (platform/cfg.s and cfg.asm). Sourced by whatever writes one;
# die() is the caller's. A line ends at LF or at CR, a key begins its line, and the last line of a key counts.

# bytes_of FILE: its size, asked for and not counted. (Ubuntu 26.04's wc -c reads the whole file: two minutes for an image of 32 GB)
bytes_of() { stat -Lc %s "$1" 2>/dev/null || stat -Lf %z "$1"; }

# cfg_value WHAT VALUE: stops unless VALUE stays in its line, and in the quotes of the image's .json
cfg_value() {
	case $2 in *[[:cntrl:]]*|*'"'*|*'\'*) die "$1 has a control character, a quote or a backslash in it: LLM.CFG can't hold that" ;; esac
}

# cfg_token FILE: the line api_key= from the file's first line
cfg_token() {
	[ -s "$1" ] || die "TOKEN_FILE=$1 is empty or missing"
	_t=$(head -n 1 "$1" | tr -d '\r\n')
	[ -n "$_t" ] || die "TOKEN_FILE=$1: its first line is empty"
	case $_t in *[[:cntrl:]]*) die "TOKEN_FILE=$1: a control character in its first line" ;; esac
	printf 'api_key=%s\n' "$_t"
}

# cfg_known < LLM.CFG: stops at a key that no image knows. They are the settings' names (settings.tsv, "cfg") in small letters without TIE_
cfg_known() {
	_odd=$(tr '\r' '\n' | awk 'NR == FNR { split($0, f, "\t"); if (("," f[2] ",") ~ /,cfg,/) k[tolower(substr(f[1], 5))] = 1; next }
		/^#/ || !/=/ { next } { sub(/=.*/, ""); if (!($0 in k)) { print; exit } }' "${DIST:-$top/scripts/dist}/../../server/internal/settings/settings.tsv" -) || die "the settings' table can't be read"
	[ -z "$_odd" ] || die "no image knows this key of LLM.CFG: $_odd"
}

# cfg_check FILE yes|no: the finished file, read as the image does: with yes it has exactly one token and
# that is not empty, with no it has none. Whatever went into it before, this is what counts
cfg_check() {
	[ "$(LC_ALL=C tr -d '\n\040-\176\200-\377' < "$1" | wc -c | tr -d ' ')" = 0 ] || die "a control character in LLM.CFG: a value that is not one line"
	cfg_known < "$1"
	_n=$(grep -c '^api_key=' "$1" || :)
	case $2:$_n in
	yes:1) if grep -q '^api_key=$' "$1"; then die "the token in LLM.CFG is empty"; fi ;;
	no:0) ;;
	yes:*) die "LLM.CFG has $_n lines with api_key=, not one: no image was made" ;;
	*) die "LLM.CFG has api_key=, which goes in with BAKE_TOKEN=yes TOKEN_FILE=file alone" ;;
	esac
}
