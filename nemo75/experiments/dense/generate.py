"""Build the A/B variant in an isolated source tree."""
from pathlib import Path
import sys
scratch=Path(sys.argv[1])
p=scratch/'sm75.cu'
s=p.read_text().replace('#include "decode/single.cuh"','#include "decode/coded.cuh"\n#include "decode/single.cuh"')
p.write_text(s)
for tag in ('single','dual','ff'):
    p=scratch/f'decode/{tag}.cuh'
    s=p.read_text()
    if tag=='ff':
        for name,st,buf,proj in [('a','s','w','a.w1'),('z','p','peer','z.w1')]:
            src=f'verify75::matw<W,D,true><<<N/8,128,0,{st}>>>({name}.w1,{buf}->x,{buf}->hidden,N/2);'
            assert src in s
            s=s.replace(src,f'if(compact75::flags&4)compact75::run<W,D,true>(N/2,{st},{name}.w1,{buf}->x,{buf}->hidden,N/2);\n    else '+src)
            src=f'project16<W,N/2><<<D/8,128,0,{st}>>>({name}.w2,{buf}->hidden,{buf}->b);'
            assert src in s
            s=s.replace(src,f'if(compact75::flags&8)compact75::run<W,N/2,false,16>(D,{st},{name}.w2,{buf}->hidden,{buf}->b,D);\n    else '+src)
    else:
        for st,t,x,y,ys in [('s','w','x','y','N'),('p','peer',('work' if tag=='single' else 'buf')+'[r]->hidden',('work' if tag=='single' else 'buf')+'[r]->mix','N/2')]:
            op='mat<K,activate>' if tag=='single' else 'matw<W,K,activate>'
            width='1' if tag=='single' else 'W'
            tail='' if tag=='single' else ','+ys
            src=f'{op}<<<N/8,128,0,{st}>>>({t},{x},{y}{tail});'
            assert src in s,src
            s=s.replace(src,f'if(compact75::flags&(K==D?1:2))compact75::run<{width},K,activate>(N/2,{st},{t},{x},{y},{ys});\n    else '+src)
    p.write_text(s)
p=scratch/'decode/window.cuh'
p.write_text(p.read_text().replace('expert_mode=mode;', 'expert_mode=mode;compact75::variant=mode;'))
p=scratch/'sm75.cu'
p.write_text(p.read_text()+"""
extern "C" int load_core(int i,const Dual* w){
    if(i<0||i>=int(layers.size()))return 1;
    auto& l=layers[i].layer;
    l.qkv=w->qkv;l.o=w->o;l.w1=w->w1;l.w2=w->w2;
    return 0;
}
""")
