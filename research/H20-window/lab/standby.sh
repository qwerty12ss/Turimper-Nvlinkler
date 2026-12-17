#!/bin/bash
# A transient per-user recovery process. Never take a position in the GPU queue
# unless the original waiter disappeared before it acquired the lock.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
exec >>standby.log 2>&1
echo "watching original queue holder $(date -Is)"
exec 5<queue.lock
flock 5
test ! -e ABORT && test -e READY || exit 0
if grep -q '^acquired ' queue-a.log || test -e RESULTS.md || test -e queue-resume.log; then
 echo "original holder acquired the pair, no duplicate $(date -Is)"
 exit 0
fi
echo "original waiter exited before acquiring the pair, rejoin queue $(date -Is)"
flock -u 5
exec /bin/bash queue.sh a >queue-resume.log 2>&1
