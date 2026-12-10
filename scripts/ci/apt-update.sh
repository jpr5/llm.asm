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
set -eu

update() {
	for i in 1 2 3; do
		apt-get update -q && return 0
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
