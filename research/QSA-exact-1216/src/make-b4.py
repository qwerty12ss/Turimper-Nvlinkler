from pathlib import Path
src=Path(__file__).parent
a=(src/'offsets-h6.cu').read_text().replace('three','three_exact').replace('prepare24','prepare_exact').replace('unsigned t=threadIdx.x;','unsigned t=blockIdx.x*blockDim.x+threadIdx.x;').replace('if(counters)counters[t]=0;','if(t<4120)counters[t]=0;').replace('if(!a.page','if(!counters||!a.page').replace('<<<1,32,0,st>>>','<<<17,256,0,st>>>')
s=(src/'select-b3.cu').read_text()
s=s.replace('static_assert(sizeof(Work)<=524416);','static_assert(sizeof(Work)<=524416);\nstatic_assert(sizeof(Work::hist)==4120*4);').replace(' case 8: compact',' case 11:\n case 8: compact')
s=s.replace('auto e=cudaMemsetAsync(w,0,sizeof(w->hist),st);if(e)return e;', 'if(mode!=11){auto e=cudaMemsetAsync(w,0,sizeof(w->hist),st);if(e)return e;}')
s+='\n// Based on H6 offsets.cu, same signed 64-bit addressing.\n'+a
s+='''
// Graph-capture API. Call prepare_exact once on the same live workspace and stream when precleared is true.
extern "C" int run_exact(const half*q,const half*k,const int*t,const int*v,float*z,const half*keys,const int*pos,const int*tree,
                    int width,int qr,int qh,int kb,int page,int rank,int precleared,void*out,void*space,cudaStream_t st){
 if(!q||!k||!t||!v||!z||!keys||!pos||!tree||!out||!space)return -1;
 if(precleared!=0&&precleared!=1)return -1;
 int mode=precleared?11:8;
 int e=fused(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,0,mode,st,space);
 return e?e:select_exact(z,v,out,space,width,rank,mode,st);
}
'''
(src/'select.cu').write_text(s)
s=(src/'bench-b3.cpp').read_text().replace('int limit=11;','int limit=12;')
s=s.replace('int page(int p)', '''struct D{const int64_t*in;int64_t*out;int64_t s0,s1;unsigned page;};
using Prep=int(*)(D,D,D,U*,S);
using Final=int(*)(const H*,const H*,const int*,const int*,float*,const H*,const int*,const int*,int,int,int,int,int,int,int,void*,void*,S);
Prep prepare_base,prepare_exact;
Final final_call;
D d[3];
void init_offsets(string path){
 prepare_base=(Prep)sym(path+"offsets.so","prepare24");
 prepare_exact=(Prep)sym("build/exact.so","prepare_exact");
 final_call=(Final)sym("build/exact.so","run_exact");
 int64_t ids[8]={-1,0,1,575,576,577,4294967295ll,4294967296ll};
 for(int i=0;i<3;i++){
  auto x=alloc<int64_t>(8);
  up(x,ids,8);d[i]={x,alloc<int64_t>(8),KB,128,i==0?64u:i==1?576u:2304u};
 }
 for(auto f:{prepare_base,prepare_exact}){
  C(cudaMemset(scratch,0x75,WB));
  C(f(d[0],d[1],d[2],scratch,st));C(cudaStreamSynchronize(st));
  auto a=get(scratch,4121);
  for(unsigned j=0;j<a.size();j++)assert(a[j]==(j<(f==prepare_base?32u:4120u)?0u:0x75757575u));
  for(auto&v:d){auto b=get(v.out,8);for(int j=0;j<8;j++){
    int64_t x=ids[j];assert(b[j]==(x<0?-1:(x/v.page)*v.s0+(x%v.page)*v.s1));
  }}
 }
}
int page(int p)''')
s=s.replace('  bool h12=', '''  C((mode==11?prepare_exact:prepare_base)(d[0],d[1],d[2],scratch,st));
  if(mode==11||mode==8){
   C(final_call(dq,K,table,m+8,z,dt,m,m+16,width,512,128,KB,576,rank,mode==11,out,scratch,st));
   return;
  }
  bool h12=''').replace('   C(cudaMemsetAsync(scratch,0,128,st));','')
s=s.replace(' if((sweep&&mode!=-1&&mode!=6)||(!sweep&&mode>=0&&mode<6))continue;', ' if(mode!=-1&&mode!=8&&mode!=11)continue;')
s=s.replace('if((!sweep&&mode>=8)||mode==-4||mode==-1||mode==6)','if(mode==-4||mode==-1||mode==8||mode==11)')
s=s.replace('for(int mode:{-1,3,6,8,9,10})','for(int mode:{-1,8,11})')
s=s.replace(' ofstream check(string(argv[1])',' init_offsets(path);\n ofstream check(string(argv[1])')
s=s.replace('  for(int m=0;m<min(limit,6);m++){','''  for(int m:{0,8,11}){
   if(m>=8){
    vector<U> hist(4120);
    for(int row=0;row<8;row++){
     int u=vis[row],n=r<0?u:u/1152*576+min(576,max(0,u%1152-r*576));
     for(int i=0;i<n;i++)hist[row*515+min(511,int(a[row*width+i]*4))]++;
    }
    up(scratch,hist.data(),hist.size());
   }''')
(src/'bench.cpp').write_text(s)
