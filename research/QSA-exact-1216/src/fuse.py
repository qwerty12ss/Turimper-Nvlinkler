from pathlib import Path
src=Path('../H19-window/src/qsa.cu').read_text().split('extern "C" int run12')[0]
src=src.replace('int rank,int order){','int rank,int order,qsel::Work* work){')
src=src.replace('if(!h && active && idx<stride)out[row*stride+idx]=reduce11(dots,order);','''if(!h && active && idx<stride){
            float value=reduce11(dots,order);
            out[row*stride+idx]=value;
            atomicAdd(work->hist[row].h+qsel::bin(value),1);
        }''')
src=src.replace('if(first+row<past)out[(col*2+(lane%4)/2)*stride+i0+row]=sum;', '''if(first+row<past){
                const unsigned line=col*2+(lane%4)/2;
                out[line*stride+i0+row]=sum;
                atomicAdd(work->hist[line].h+qsel::bin(sum),1);
            }''')
assert src.count('work->hist')==2
Path('src/fused.cuh').write_text(src)
