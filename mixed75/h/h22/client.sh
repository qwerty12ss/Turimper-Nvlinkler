set -eu
export E="$Y" eng="$Y" Z="$Y" X18="$F" FAST_PLAN=1 GDN14=packed Q14=01 HC14=2 DUO14=1
cd "$Y"
test ! -e STOP
exec bash lab.sh -B "$F/$1.py" "${@:2}"
