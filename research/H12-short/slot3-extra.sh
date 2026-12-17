one draftmath/p13/flow.log raw draftmath/p13/benchflow.py || true
one draftmath/compact/bench.log raw draftmath/compact/benchtransport.py || true
one "$h12/recheck.log" raw kernels/stage3.py recheck || true
one "$h12/combine.log" raw kernels/stage3.py combine || true
one "$h12/shape.log" raw kernels/stage3.py shape || true
one draftmath/split/bench.log raw draftmath/split/benchsplit.py || true
if grep -q '^POLICY17 PASS' policy/witness/shift/bench.log;then one policy/witness/recent/bench.log raw policy/benchr.py || true;fi
