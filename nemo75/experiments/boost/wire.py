"""Generate a CUDA transport ablation. The branch decisions are frozen at graph capture."""
from pathlib import Path
import shutil,os
root=Path(__file__).resolve().parents[2]
src=Path(os.environ.get('TURIMPER_STATE',Path.home()/'.local/state/nemo75'))/'sprint/next'
for path in ('decode','batch'):shutil.copytree(root/path,src/path,dirs_exist_ok=True)
shutil.copy(root/'sm75.cu',src)
def change(name,*pairs):
    p=src/name
    s=p.read_text()
    for a,b in pairs:
        assert s.count(a)==1,(a,s.count(a))
        s=s.replace(a,b)
    p.write_text(s)
change('sm75.cu',('const float *coeff, const float *norm, float *out) {','const float *coeff, const float *norm, float *out, float *peer=nullptr) {'),('out[i] = z[j] * inv * norm[i];','''out[i] = z[j] * inv * norm[i];
        if(peer)peer[blockIdx.x*D+i]=out[i];'''),
('gate_norm(float *out, const float *gate, const float *norm) {','gate_norm(float *out, const float *gate, const float *norm, float *peer=nullptr) {'),
('out[i] = x * rsqrtf(reduce(x * x) / 64.f + 1e-5f) * norm[i];','''out[i] = x * rsqrtf(reduce(x * x) / 64.f + 1e-5f) * norm[i];
    if(peer)peer[blockIdx.y*1536+i]=out[i];'''))
change('batch/decode.cuh',('void unpack(const half *x, float *y) {','void unpack(const half *x, float *y,float *peer=nullptr) {'),('    y[i] = __half2float(x[i]);','    y[i] = __half2float(x[i]);\n    if(peer)peer[i]=y[i];'))
change('decode/packed_gemv.cuh',('static unsigned wide_flags = 3;', 'static unsigned wide_flags = 3;\nstatic unsigned wires = 0;'))
change('decode/window.cuh',
('w->wide, a.ar, a.an, w->x);','w->wide, a.ar, a.an, w->x, (compact75::wires&1)&&z.qkv?other->hidden:nullptr);'),
('w->y, w->mix + 16896, a.on);','w->y, w->mix + 16896, a.on, (compact75::wires&1)&&z.o?other->hidden:nullptr);'),
('w->wide, a.fr, a.fn, w->x);','w->wide, a.fr, a.fn, w->x,(compact75::wires&1)&&striped?other->x:nullptr);'),
('buf[1]->wide, final_r, final_n, aux);','buf[1]->wide, final_r, final_n, aux,(compact75::wires&1)?buf[0]->x:nullptr);'),
('    send_words<<<12 * W, 256, 0, side_s[0]>>>','    if(!(compact75::wires&1))send_words<<<12 * W, 256, 0, side_s[0]>>>'),
('extern "C" const char *expert_panels', '''extern "C" const char *set_transport(int mask) {
    try {
        clear_windows();
        compact75::wires=mask;
    } GUARD;
}
extern "C" const char *expert_panels'''))
change('decode/multi.cuh',('(u->context, p->y);','(u->context, p->y, (compact75::wires&1)?buf[1-d]->hidden:nullptr);'))
change('decode/dual.cuh',
('    send_words<<<W * K / 256, 256, 0, p>>>','    if(!(compact75::wires&1) || (N!=18528 && N!=4608 && K==D) || activate)send_words<<<W * K / 256, 256, 0, p>>>'),
('    if (compact75::flags & (K == D ? 1 : 2))\n        compact75::run<W, K, activate>(N / 2, p, peer, buf[r]->hidden, buf[r]->mix, N / 2);','''    bool direct=(compact75::wires & (K==D ? 8:2)) && (compact75::flags & (K==D?1:2));
    if (compact75::flags & (K == D ? 1 : 2))
        compact75::run<W, K, activate>(N/2,p,peer,buf[r]->hidden,direct?y+N/2:buf[r]->mix,direct?N:N/2);'''),
('    join_rows<<<','    if(!direct)join_rows<<<'))
change('decode/ff.cuh',
('    send_words<<<W * D / 256, 256, 0, p>>>(peer->x','    if(!(compact75::wires&1))send_words<<<W * D / 256, 256, 0, p>>>(peer->x'),
('    if (compact75::flags & 8)\n        compact75::run<W, N / 2, false, 16>(D, p, z.w2, peer->hidden, peer->b, D);','''    bool direct=(compact75::wires&4)&&(compact75::flags&8);
    if (compact75::flags & 8)
        compact75::run<W,N/2,false,16>(D,p,z.w2,peer->hidden,direct?w->a:peer->b,D);'''),
('    send_words<<<W * D / 256, 256, 0, p>>>(w->a','    if(!direct)send_words<<<W * D / 256, 256, 0, p>>>(w->a'))
# The single-row path and unstriped fallbacks do not publish their x buffer.
change('decode/ff.cuh',('if(!(compact75::wires&1))send_words','if(W==1||!(compact75::wires&1))send_words'),('bool direct=(compact75::wires&4)', 'bool direct=W>1&&(compact75::wires&4)'))
change('decode/dual.cuh',('const float *x, float *y) {','const float *x, float *y,bool published=false) {'),('if(!(compact75::wires&1) || (N!=18528 && N!=4608 && K==D) || activate)','if(!published||!(compact75::wires&1))'))
p=src/'decode/window.cuh'
w=p.read_text()
assert w.count('z.o, w->y, w->a);')==2 and w.count('z.qkv, w->x, w->mix);')==2
p.write_text(w.replace('z.o, w->y, w->a);','z.o, w->y, w->a,true);').replace('z.qkv, w->x, w->mix);','z.qkv, w->x, w->mix,true);'))
