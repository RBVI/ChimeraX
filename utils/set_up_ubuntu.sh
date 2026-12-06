#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname -- "$0")/.." && pwd)
UBUNTU_VER=$(. /etc/os-release && echo "$VERSION_ID")

case $UBUNTU_VER in
'18.04')
	PREREQ_FILE="${ROOT}/utils/ubuntu/1804.txt"
	;;
'20.04')
	PREREQ_FILE="${ROOT}/utils/ubuntu/2004.txt"
	;;
'22.04')
	PREREQ_FILE="${ROOT}/utils/ubuntu/2204.txt"
	;;
'24.04')
	PREREQ_FILE="${ROOT}/utils/ubuntu/2404.txt"
	;;
'26.04')
	PREREQ_FILE="${ROOT}/utils/ubuntu/2604.txt"
	;;
*)
	echo "Unsupported Ubuntu version: ${UBUNTU_VER}" >&2
	exit 1
	;;
esac

if [ "$(id -u)" -eq 0 ]; then
	SUDO=()
else
	SUDO=(sudo)
fi

mapfile -t packages <"$PREREQ_FILE"
"${SUDO[@]}" env DEBIAN_FRONTEND=noninteractive apt-get update
"${SUDO[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${packages[@]}"
if command -v locale-gen >/dev/null 2>&1; then
	"${SUDO[@]}" locale-gen en_US.UTF-8
fi
