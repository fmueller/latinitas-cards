#!/bin/sh
# Usage: run.sh <3.13|3.14>  (from .amp/in/orb-backup/t262). Loopback-only user+net+mount namespace.
set -eu
V=$1; T=$(pwd); REPO=$(cd ../../../.. && pwd)
OUT=$T/out$V; rm -rf "$OUT" "$T/home$V"; mkdir -p "$T/home$V"
exec unshare -rnm sh -c "mount --bind '$T/hosts' /etc/hosts && ip link set lo up && \
  env -i PATH=/usr/bin:/bin HOME='$T/home$V' SSL_CERT_FILE='$T/certs/ca.pem' \
  '$T/venv$V/bin/python' -I '$T/proto/proto.py' '$REPO/src' '$OUT' '$T/certs'"
