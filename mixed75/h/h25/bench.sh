set -eu
export T="$F" H19_MASK=11
until grep -aq 'Application startup complete.' "$Y/engine.log";do test ! -f "$Y/STOP";sleep 2;done
bash "$F/client.sh" six
