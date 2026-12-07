#!/usr/bin/env bash
# Build and install flatpak-builder >= 1.4.3 on Rocky Linux 9.
# Rocky 9 packages flatpak-builder 1.2.3, which invokes appstream-compose inside
# the SDK sandbox; Freedesktop 24.08+ (including 26.08) dropped appstream-compose
# in favor of host appstreamcli compose.
set -euo pipefail

VERSION="1.4.12"
SHA256="8d5b791f7a8449d6a8ebcff0c8d6abd5335113f56703bf5777ee4c7db4bda378"
TARBALL="flatpak-builder-${VERSION}.tar.xz"
URL="https://github.com/flatpak/flatpak-builder/releases/download/${VERSION}/${TARBALL}"

dnf --setopt=exclude='*.i?86' install -y --allowerasing \
  appstream \
  appstream-compose \
  debugedit \
  elfutils-libelf-devel \
  gcc \
  glib2-devel \
  json-glib-devel \
  libcurl-devel \
  libxml2-devel \
  libyaml-devel \
  meson \
  ninja-build \
  ostree-devel \
  pkgconf-pkg-config
dnf clean all

workdir=$(mktemp -d)
trap 'rm -rf "$workdir"' EXIT

curl -fsSL --retry 5 --retry-delay 2 --retry-connrefused -o "${workdir}/${TARBALL}" "${URL}"
echo "${SHA256}  ${workdir}/${TARBALL}" | sha256sum -c -
tar -xf "${workdir}/${TARBALL}" -C "${workdir}"

meson setup "${workdir}/build" "${workdir}/flatpak-builder-${VERSION}" \
  --prefix=/usr \
  -Ddocs=disabled \
  -Dtests=false \
  -Dinstalled_tests=false
ninja -C "${workdir}/build"
ninja -C "${workdir}/build" install

flatpak-builder --version
flatpak-builder --version | grep -q "flatpak-builder-${VERSION}"
appstreamcli compose --help >/dev/null
