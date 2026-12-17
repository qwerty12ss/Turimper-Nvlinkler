if one hc/next/first.log hc/next/bench.py first && grep -q '[0-9]' hc/next/selection.json;then
   one hc/next/verify.log hc/next/bench.py verify || true
fi
one draftmath/head14/bench.log raw draftmath/head14/benchhead.py || true
one draftmath/lane14/bench.log raw draftmath/lane14/benchlane.py || true
one draftmath/alias14/bench.log raw draftmath/alias14/benchalias.py || true
if one policy/witness/next/bench.log raw policy/benchp.py && grep -q '^POLICY19 PASS' policy/witness/next/bench.log;then
   one policy/witness/span/bench.log raw policy/benchx.py || true
fi
one "$h12/keep8.log" raw kernels/stage4.py keep8 || true
one draftmath/scale15/bench.log raw draftmath/scale15/benchscale.py || true
