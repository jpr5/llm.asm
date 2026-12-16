#!/bin/sh
# apt-update.sh -- `apt-get update` for a hosted runner, run as root
# (sudo sh scripts/ci/apt-update.sh).
#
# Some GitHub runners come up with no Ubuntu archive in their apt sources,
# only packages.microsoft.com; the next `apt-get install` then fails with
# "Unable to locate package python3-numpy" (or nasm, mtools ...). After the
# update this checks that an Ubuntu archive is among the package sources;
# if none is, it adds Ubuntu's own archive for the runner's release and
# architecture (signed by the ubuntu-keyring the image already has) and
# updates again. Each update is tried three times.
#
# packages.microsoft.com sometimes answers 403 or serves an unsigned
# InRelease for the runner's release, and apt-get update then fails as a
# whole. Nothing here installs from it, so when an update fails and that
# repository is among the errors, its source files are set aside and the
# update runs again without it.
set -eu

ms_off() {
	found=
	for f in /etc/apt/sources.list.d/*; do
		[ -f "$f" ] && grep -q 'packages\.microsoft\.com' "$f" || continue
		mv "$f" "$f.disabled"
		found=1
	done
	[ -n "$found" ] && echo "apt-update: packages.microsoft.com failed; its sources set aside" >&2
	[ -n "$found" ]
}

update() {
	for i in 1 2 3; do
		apt-get update -q 2> /tmp/apt-update.err && return 0
		cat /tmp/apt-update.err >&2
		if grep -q 'packages\.microsoft\.com' /tmp/apt-update.err && ms_off; then
			apt-get update -q && return 0
		fi
		echo "apt-update: apt-get update failed (try $i of 3)" >&2
		sleep $((i * 10))
	done
	return 1
}

has_ubuntu() {
	apt-cache policy | grep -qE '(archive|ports|security)\.ubuntu\.com'
}

update
has_ubuntu && exit 0

. /etc/os-release
KEY=/usr/share/keyrings/ubuntu-archive-keyring.gpg
[ -f "$KEY" ] || { echo "apt-update: no Ubuntu archive in the sources and no $KEY" >&2; exit 1; }
case $(dpkg --print-architecture) in
amd64 | i386) MAIN=http://archive.ubuntu.com/ubuntu SEC=http://security.ubuntu.com/ubuntu ;;
*) MAIN=http://ports.ubuntu.com/ubuntu-ports SEC=$MAIN ;;
esac
echo "apt-update: no Ubuntu archive in the sources; adding $MAIN for $VERSION_CODENAME" >&2
cat > /etc/apt/sources.list.d/ubuntu-restored.sources <<EOF
Types: deb
URIs: $MAIN
Suites: $VERSION_CODENAME $VERSION_CODENAME-updates $VERSION_CODENAME-backports
Components: main restricted universe multiverse
Signed-By: $KEY

Types: deb
URIs: $SEC
Suites: $VERSION_CODENAME-security
Components: main restricted universe multiverse
Signed-By: $KEY
EOF
update
has_ubuntu || { echo "apt-update: still no Ubuntu archive after adding it" >&2; exit 1; }
