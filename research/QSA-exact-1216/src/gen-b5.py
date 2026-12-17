from pathlib import Path
src=Path(__file__).parent
a=(src/'select.cu').read_text().split('extern "C" int select_exact')[0]
a=a.replace(' L pairs[R][CAP];',' L pairs[R][CAP];\n uint2 local[R][16][256];')
a=a.replace('namespace qsel {','namespace qsa5 {')
a=a.replace('U a=h[t],b=h[t+T];if(a)atomicAdd(w->hist[r].h+t,a);if(b)atomicAdd(w->hist[r].h+t+T,b);','''w->local[r][blockIdx.x][t]=make_uint2(h[2*t],h[2*t+1]);
 if(!blockIdx.x&&!t){
  w->hist[r].at=0;w->hist[r].high=0;w->hist[r].done=0;
 }''')
a=a.replace('U a=row->h[idx+1],b=row->h[idx],p=prefix<T>(a+b,off);','''U a=0,b=0;
 #pragma unroll
 for(int i=0;i<16;i++){
   auto pair=w->local[r][i][idx/2];
   a+=pair.y;b+=pair.x;
 }
 U p=prefix<T>(a+b,off);''')
assert a.count('w->local')==2
a+='''
extern "C" int select5(const float*z,const int*vis,void*out,void*space,int width,int rank,int mode,cudaStream_t st){
 using namespace qsa5;
 if(!z||!vis||!out||!space||width<=0||width>MAXW||width%4||rank < -1||rank>1||mode!=12)return -1;
 Work*w=(Work*)space;
 histogram<16><<<dim3(16,8),T,0,st>>>(z,vis,w,width,rank);
 cudaError_t e=cudaPeekAtLastError();if(e)return int(e);
 compact<16,true,4><<<dim3(16,8),T,0,st>>>(z,vis,out,w,width,rank);
 return cudaPeekAtLastError();
}
'''
(src/'b5.cu').write_text(a)
s=(src/'bench.cpp').read_text().replace('int limit=12;','int limit=13;')
s=s.replace('Pick select_new;', 'Pick select_new,select5;').replace(' init_offsets(path);',' init_offsets(path);select5=(Pick)sym("build/b5.so","select5");')
s=s.replace('  if(mode==11||mode==8){','''  if(mode==12){
   C(news(dq,K,table,m+8,z,dt,m,m+16,width,512,128,KB,576,rank,0,2,st));
   C(select5(z,m+8,out,scratch,width,rank,12,st));return;
  }
  if(mode==11||mode==8){''')
s=s.replace('mode!=8&&mode!=11','mode!=12&&mode!=11').replace('mode==8||mode==11','mode==12||mode==11').replace('{-1,8,11}','{-1,12,11}').replace('{0,8,11}','{0,12,11}').replace('   C(select_new(z,v,out','   C((m==12?select5:select_new)(z,v,out')
(src/'bench5.cpp').write_text(s)
