set -euo pipefail
cd "$F"
for suffix in "$@"; do
  for cohort in real1 code1; do
     stem=r
     test "$cohort" = real1 || stem=c
     bash client.sh replay18 "$cohort" "$stem" "$suffix"
  done
  echo "complete $suffix $(date)"
done
