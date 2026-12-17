"""Specialise the followup kernels to pairmix's pack1_skip1_u8_cache2 layout."""
from pathlib import Path
import hashlib
from gen_words import once,convert,variants
def packed(source):
    return once(source,' act[row*256+col]=exact_activation<M>(gate,up,table);',r'''
 const int dst=(col&~15)+((col>>1)&3)*4+((col>>3)&1)*2+(col&1);
 act[row*256+dst]=exact_activation<M>(gate,up,table);''')
def gen():
    w=Path('words.cu').read_text()
    h=packed(w[:w.index('namespace w2{')])
    for key,c,d in variants(13):h=once(h,'PICK('+str(key)+',','PICK('+str(key+20000)+',')
    p=Path('pairmix.cu').read_text()
    q=convert(p[p.index('namespace h2 {'):p.index('extern "C" int paired2')])
    q=once(q,'int Unroll,int Mode,int Pack,int Skip>','int Unroll,int Mode,int Pack,int Skip,int Config>')
    q=once(q,'template<int Pack,int Skip,int Depth,int Mode>','template<int Pack,int Skip,int Depth,int Mode,int Config>')
    q=once(q,'false,F,0,Depth,Mode,Pack,Skip>(', 'false,F,0,Depth,Mode,Pack,Skip,Config>(',2)
    q=once(q,'          bs.y=0;','          bs.y=0;\n          if constexpr(Config&16)bs.x=mulh(bs.x,0x5c005c00u);')
    q=once(q,'U sc=mulh(i==0?bs.x:bs.y,','U sc=(Config&16)?bs.x:mulh(i==0?bs.x:bs.y,')
    q+=r'''
extern "C" int word2_call(const Task*tasks,const int*count,const int*mapped,int off,
 const U*X,const U*W8,const unsigned short*s8,const U*W4,const unsigned short*s4,const float*glob,
 const float*prob,half*output,half*audit,int key,cudaStream_t stream){
#define PICK(k,c,d) case k:grouped2<1,1,d,2,c><<<128,512,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,glob,prob,output,audit);break
 switch(key){
'''
    q+=''.join(f'  PICK({k+20000},{c},{d});\n' for k,c,d in variants(2))
    q+=r''' default:return cudaErrorInvalidValue;}
#undef PICK
 return cudaPeekAtLastError();
}
}
'''
    stripes=packed(Path('stripes.cu').read_text())
    # Only one representation is loaded per process. Codes are shifted to bind the installer.
    from gen_stripes import variants as stripe_variants
    for key,*_ in stripe_variants():stripes=once(stripes,'PICK('+str(key)+',','PICK('+str(key+50000)+',')
    return h+q,stripes
if __name__=='__main__':
    a,b=gen()
    for name,text in (('words_p',a),('stripes_p',b)):
        Path(name+'.cu').write_text(text)
        print(name,hashlib.sha256(text.encode()).hexdigest())
