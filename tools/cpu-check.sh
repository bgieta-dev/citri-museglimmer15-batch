#!/usr/bin/env bash
set -euo pipefail
host=${CITRI_HOST:?set CITRI_HOST to user@gpu-host}
engine=$(cd "$(dirname "$0")/.." && pwd)
core=$(cd "$engine/../citri" && pwd)
exec 9>/tmp/citri-cpu-check.lock
flock 9
ssh -o BatchMode=yes "$host" 'mkdir -p ~/glimmer/batch/core ~/glimmer/batch/engine'
rsync -a --delete --exclude .git --exclude /build --exclude /deps "$core/" "$host:glimmer/batch/core/"
rsync -a --delete --exclude .git --exclude /build --exclude /deps "$engine/" "$host:glimmer/batch/engine/"
ssh -o BatchMode=yes "$host" bash -s -- "$@" <<'REMOTE'
set -euo pipefail
. ~/glimmer/env.sh
export VK_DRIVER_FILES=/nonexistent RUBYLIB=$HOME/glimmer/batch/core/lib
cd ~/glimmer/batch/engine
[ -e deps ] || cp -a ~/glimmer/serve-new/engine/deps deps
nice rake native >build-native.log 2>&1 || { tail -40 build-native.log; exit 1; }
nice rake shaders >build-shaders.log 2>&1 || { tail -40 build-shaders.log; exit 1; }
for t in "$@"; do nice ruby -Ilib "$t"; done
REMOTE
