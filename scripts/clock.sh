# clock.sh -- a wait that ends when it says so (sourced, POSIX sh):
#	within 3600; until LOOK; do again 15 || die "not there after an hour"; done
# LOOK may take its own time or hang: that counts.  One wait at a time in a shell.
within() { _left=$1 _until=$(($(date +%s) + $1)); }     # within SECONDS: from now on
# again PAUSE: pauses, or fails when the time is over: by the clock, and by the pauses alone, for a clock that was set back
again() {
	_left=$((_left - $1))
	[ "$_left" -ge 0 ] && [ "$(date +%s)" -lt "$_until" ] || return 1
	sleep "$1"
}
