#!/bin/bash
set -euo pipefail
cd "$W"
stage(){
    local run=$1 status tick
    until bash "$run.sh";do
        echo "H22 stage failure $run $(date -Is)"
        [[ ! -e "$E/STOP" && -e lab/attended ]] || return 1
        status=
        for ((tick=0;tick<45;tick++));do
            [[ ! -e cancel && ! -e "$E/STOP" && -e lab/attended ]] || return 1
            if [[ -f "lab/retry-$run" ]];then
                unlink "lab/retry-$run"
                status=ready
                break
            fi
            sleep 4
        done
        [[ "$status" = ready ]] || return 1
    done
}
if [[ ! -e lab/b-finished ]];then
    stage bonly
    touch lab/b-finished
fi
if [[ -f lab/c-ready && ! -f lab/c-finished ]];then
    stage third
    touch lab/c-finished
fi
if [[ -f lab/c-finished && -f lab/six-ready && ! -f finished-six ]];then
    echo "full acceptance $(date -Is)"
    stage long
fi
