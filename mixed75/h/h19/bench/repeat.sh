set -eu
cd "$F"
# Held out cohort first, reverse the second pass and repeat the reference.
for suffix in "$@"; do
    bash client.sh replay18 code1 c2 "$suffix"
    bash client.sh replay18 real1 r2 "$suffix"
done
