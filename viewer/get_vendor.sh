#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# Fetch the third-party code the viewer needs into viewer/vendor/.
#
#   sh viewer/get_vendor.sh          # what the page needs
#   sh viewer/get_vendor.sh --dev    # also the headset emulator used only by the test
#
# Nothing here is part of the repository: vendor/ is git-ignored. Each package is a
# pinned version from the npm registry, checked against the SHA-512 the registry
# publishes for it, so a changed or damaged download is refused.
#
# Needs: curl or wget, tar, and openssl or python3 (for the hash).
#
#   three  0.188.0  MIT  the 3D engine (WebGL, WebXR)
#   iwer   2.10.0   MIT  --dev only: pretends to be a headset inside a desktop browser
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
VENDOR="$HERE/vendor"

THREE_VERSION=0.188.0
THREE_SHA512="GaivmqgAanchd5Jcw3qV2BY6HwWjkJsYDIuG7MHFNAiVFqrJJjgUtZR+wfCNNIfoWb7pFGcI5nywzfeyvCamYg=="
IWER_VERSION=2.10.0
IWER_SHA512="PPra8HpXayKegQtOF/FonGl+/k7R85Qllh+XzVmtx8PCcpdbgKiOaCegS0ZaCGFD0d4+5pJp4m6ZoTV0JxClmA=="

DEV=0
for a in "$@"; do
  case "$a" in
    --dev) DEV=1 ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

download() {  # download URL FILE
  if command -v curl >/dev/null 2>&1; then
    curl -sSfL --retry 3 -o "$2" "$1"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -O "$2" "$1"
  else
    echo "get_vendor.sh: need curl or wget" >&2; exit 1
  fi
}

sha512_b64() {  # sha512_b64 FILE  -> base64 of the SHA-512
  if command -v openssl >/dev/null 2>&1; then
    openssl dgst -sha512 -binary "$1" | openssl base64 -A
  elif command -v python3 >/dev/null 2>&1; then
    python3 -c 'import base64,hashlib,sys; print(base64.b64encode(hashlib.sha512(open(sys.argv[1],"rb").read()).digest()).decode())' "$1"
  else
    echo "get_vendor.sh: need openssl or python3 to check the download" >&2; exit 1
  fi
}

fetch_package() {  # fetch_package NAME VERSION SHA512 -> path of the checked tarball in $TGZ
  name=$1; version=$2; want=$3
  TGZ="$TMP/$name-$version.tgz"
  echo "fetching $name $version"
  download "https://registry.npmjs.org/$name/-/$name-$version.tgz" "$TGZ"
  got=$(sha512_b64 "$TGZ")
  if [ "$got" != "$want" ]; then
    echo "get_vendor.sh: $name $version does not match its pinned hash; not installed" >&2
    echo "  wanted $want" >&2
    echo "  got    $got" >&2
    exit 1
  fi
}

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$VENDOR"

if [ ! -f "$VENDOR/three/VERSION" ] || [ "$(cat "$VENDOR/three/VERSION")" != "$THREE_VERSION" ]; then
  fetch_package three "$THREE_VERSION" "$THREE_SHA512"
  mkdir -p "$TMP/three"
  tar -xzf "$TGZ" -C "$TMP/three" package/build/three.module.js package/build/three.core.js package/LICENSE
  rm -rf "$VENDOR/three"; mkdir -p "$VENDOR/three"
  cp "$TMP/three/package/build/three.module.js" "$TMP/three/package/build/three.core.js" \
     "$TMP/three/package/LICENSE" "$VENDOR/three/"
  echo "$THREE_VERSION" > "$VENDOR/three/VERSION"
fi
echo "three $THREE_VERSION (MIT) in $VENDOR/three"

if [ "$DEV" = 1 ]; then
  if [ ! -f "$VENDOR/iwer/VERSION" ] || [ "$(cat "$VENDOR/iwer/VERSION")" != "$IWER_VERSION" ]; then
    fetch_package iwer "$IWER_VERSION" "$IWER_SHA512"
    mkdir -p "$TMP/iwer"
    tar -xzf "$TGZ" -C "$TMP/iwer" package/build/iwer.min.js package/LICENSE
    rm -rf "$VENDOR/iwer"; mkdir -p "$VENDOR/iwer"
    cp "$TMP/iwer/package/build/iwer.min.js" "$TMP/iwer/package/LICENSE" "$VENDOR/iwer/"
    echo "$IWER_VERSION" > "$VENDOR/iwer/VERSION"
  fi
  echo "iwer $IWER_VERSION (MIT) in $VENDOR/iwer (test only)"
fi
