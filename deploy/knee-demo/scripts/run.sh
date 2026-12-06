#!/usr/bin/env sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
case "${1:-status}" in
  start) docker compose up -d --force-recreate ;;
  stop) docker compose stop ;;
  status) docker compose ps ;;
  test)
    docker build --target test -t knee-demo:test .
    docker run --rm --network none --read-only --tmpfs /tmp:mode=1777 knee-demo:test
    ;;
  *) echo "Use start, stop, status or test" >&2; exit 1 ;;
esac

