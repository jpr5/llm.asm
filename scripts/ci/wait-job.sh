#!/bin/sh
# wait-job.sh JOB [SECONDS] -- waits until the job JOB (its name on the Actions page) of this very run has ended well: for a
# job that needs one row of a matrix, where `needs` would wait for all of them.  An error at once when JOB ended in
# another way: "Re-run failed jobs" then runs both again.  Also an error after SECONDS (3600).
# Needs gh with GH_TOKEN (actions: read), GH_REPO and GITHUB_RUN_ID.  WAIT_PAUSE: seconds between two looks (20: each is
# two or three of the thousand requests that a repository's workflows have an hour).
set -eu
[ $# -ge 1 ] && [ $# -le 2 ] || { echo "usage: wait-job.sh JOB [SECONDS]" >&2; exit 2; }
end=$(($(date +%s) + ${2:-3600})) was=
while :; do
	# (every attempt's: a job that this attempt doesn't run again was green in an earlier one.  No answer is no answer: asked again)
	now=$(JOB=$1 gh api --paginate "repos/$GH_REPO/actions/runs/$GITHUB_RUN_ID/jobs?filter=all&per_page=100" \
		--jq '.jobs[] | select(.name == env.JOB) | [.run_attempt, .status, .conclusion // "-"] | join(" ")') || now=
	now=$(printf '%s\n' "$now" | sort -n | tail -n 1)
	[ "$now" = "$was" ] || { echo "wait-job.sh: $1: ${now#* }"; was=$now; }
	case ${now#* } in
	"completed success") exit 0 ;;
	completed*) echo "::error::the job '$1' ended without success (${now##* }), and this one needs it: run the failed jobs again" >&2; exit 1 ;;
	esac
	[ "$(date +%s)" -lt "$end" ] || { echo "::error::the job '$1' is not done after ${2:-3600} s (${now#* })" >&2; exit 1; }
	sleep "${WAIT_PAUSE:-20}"
done
