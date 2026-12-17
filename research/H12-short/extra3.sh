one(){
    log=$1;shift
    echo "BEGIN $* $(date -Is)"
    bash micro.sh "$@" > "$log" 2>&1 || { tail -4 "$log" |cut -c1-143;return 1; }
    echo "END $* $(date -Is)"
}
one draftmath/tuned/stress.log raw draftmath/tuned/stress.py
if grep -E 'stress-bitdiff.*[1-9][0-9]*, [1-9]' draftmath/tuned/stress.log;then exit 2;fi
if one coop/main/bench.log coop/main/bench.py && grep -q '[0-9]' coop/main/keep.json && one coop/main/confirm.log coop/main/bench.py --confirm;then
    python3 coop/main/both.py "$er3" || echo 'Use 576 only'
fi
one draftmath/p13/bench.log raw draftmath/p13/bench13.py || true
if [[ -f policy/witness/ready ]];then
    if one policy/witness/bench.log raw policy/benchw.py && [[ -e addw.sh ]];then source addw.sh;fi
fi
one draftmath/splitproof.log raw draftmath/splitproof.py --gpu || true
one "$h12/merge.log" raw kernels/stage3.py merge || true
