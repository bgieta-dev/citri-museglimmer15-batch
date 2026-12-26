#!/usr/bin/env bash
set -euo pipefail
lock=$HOME/glimmer/gpu.lock
was=$(systemctl is-active glimmer || true)
if [ "$was" != active ] && ! flock -n "$lock" true; then
  echo "gpu.lock is held by something other than glimmer.service; not touching it" >&2
  exit 75
fi
restore() {
  [ "$was" = active ] || return 0
  sudo systemctl start glimmer
  for _ in $(seq 120); do curl -sf http://127.0.0.1:8080/health >/dev/null && return 0; sleep 1; done
  echo "glimmer did not come back" >&2
  return 1
}
trap restore EXIT
[ "$was" != active ] || sudo systemctl stop glimmer
for _ in $(seq 60); do
  used=$(sort -n /sys/class/drm/card*/device/mem_info_vram_used | tail -1)
  [ "$used" -lt 1500000000 ] && break
  sleep 1
done
. ~/glimmer/env.sh
export RUBYLIB=${CITRI_CORE:-$HOME/glimmer/batch/core}/lib
flock -n "$lock" "$@"
