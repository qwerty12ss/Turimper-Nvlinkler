one draftmath/static15/bench.log raw draftmath/static15/benchstatic.py || true
one "$h12/gate16.log" raw kernels/gatepass.py || true
one draftmath/fc16/bench.log raw draftmath/fc16/benchfc.py || true
one draftmath/scale16/bench.log raw draftmath/scale16/benchscale.py || true
one hc/pair/bench.log raw hc/pair/bench.py pair || true
one policy/final/bench.log raw policy/final/bench21.py || true
if one "$h12/active13.log" raw kernels/stage6.py;then
    one "$h12/bank2.log" raw kernels/stage7.py || true
fi
