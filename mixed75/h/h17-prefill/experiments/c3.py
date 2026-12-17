from pathlib import Path
src=Path('tile.cuh').read_text().replace('tmp[W][8][32]','tmp[W][8][40]').replace('bool SWAP>','bool SWAP,bool SAMPLE=false>')
src=src.replace('if(x>=vis[min(y+M,rows)-1])return;','''if constexpr(SAMPLE){
    int tiles=min(vis[y],width)/64;
    if(tiles<64)return;
    x=((2*(int)blockIdx.x+1)*tiles/128)*64;
  } else if(x>=vis[min(y+M,rows)-1])return;''').replace('(FILTER?','((FILTER||SAMPLE)?')
src=src.replace('if constexpr(!FILTER){','''if constexpr(SAMPLE){
      work[r*width+blockIdx.x*64+col+l]=z;
    }else if constexpr(!FILTER){''')
Path('c3.cuh').write_text(src)
s=Path('index.cu').read_text().replace('"tile.cuh"','"c3.cuh"')
s=s.replace('        filter_wmma<1,2,0>', '''        if(method==4){
            order_q<<<(rows+31)/32,128,0,st>>>(q,buf,width,rows,4096);
            scores<16,false,false,true><<<sample,128,0,st>>>(k,table,vis,buf,rows,width,kb,page,stats,nullptr);
        }else filter_wmma<1,2,0>''').replace('    order_q<<<(rows+31)/32,128,0,st>>>(q,buf,audit?', '    if(audit||method!=4)order_q<<<(rows+31)/32,128,0,st>>>(q,buf,audit?').replace('method==3)','method==3||method==4)')
Path('c3.cu').write_text(s)
