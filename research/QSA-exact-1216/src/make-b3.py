from pathlib import Path
src=Path(__file__).parent
s=(src/'select-b2.cu').read_text().replace(' U flags[R][WORDS];',' U flags[R][WORDS];\n L pairs[R][CAP];')
s=s.replace('template<int P,bool EMIT>','template<int P,bool EMIT,int CH=1>')
insert=''' float tile[CH];
 // First score loads are independent of prefix reduction.
 const int begin_tile=blockIdx.x*T+t;
 if constexpr(CH>1){
  #pragma unroll
  for(int j=0;j<CH;j++){int i=begin_tile+j*P*T;tile[j]=i<n?z[i]:0.f;}
 }
'''
s=s.replace(' // Each thread covers',insert+' // Each thread covers')
s=s.replace(' for(int base=blockIdx.x*T;base<n;base+=P*T){\n   int i=base+t;U q=i<n?bin(z[i]):0;',''' for(int offset=blockIdx.x*T;offset<n;offset+=P*T*CH){
  if(CH==1||offset!=blockIdx.x*T){
   #pragma unroll
   for(int j=0;j<CH;j++){int i=offset+t+j*P*T;tile[j]=i<n?z[i]:0.f;}
  }
  #pragma unroll
  for(int j=0;j<CH;j++){
   int base=offset+j*P*T;
   if(base>=n)break;
   int i=base+t; U q=bin(tile[j]);''')
s=s.replace('i,key(z[i]));\n    }','i,key(CH==1?z[i]:tile[j]));\n    }')
s=s.replace('if((eq>>l)&1)w->ids[r][start+__popc(eq&((1u<<l)-1))]=i;','''if((eq>>l)&1){
      U at=start+__popc(eq&((1u<<l)-1));
      if constexpr(CH==1)w->ids[r][at]=i;
      else w->pairs[r][at]=(L(key(tile[j]))<<32)|U(i);
     }
   }''')
s=s.replace('if(t<count){unsigned x=w->ids[r][t];indices[t]=x;values[t]=key(z[x]);}', '''if(t<count){
  if constexpr(CH==1){unsigned x=w->ids[r][t];indices[t]=x;values[t]=key(z[x]);}
  else {L pair=w->pairs[r][t];indices[t]=U(pair);values[t]=U(pair>>32);}
 }''')
s=s.replace(' default:return -1;', ''.join(' case %d: compact<16,true,%d><<<dim3(16,8),T,0,st>>>(z,vis,out,w,width,rank);break;\n'%(8+i,2**(i+2)) for i in range(3))+' default:return -1;')
(src/'select.cu').write_text(s)
s=(src/'bench-b2.cpp').read_text().replace('int limit=8;', 'int limit=11;').replace('for(int mode:{-1,3,6})','for(int mode:{-1,3,6,8,9,10})')
s=s.replace('if(sweep&&mode!=-1&&mode!=6)continue;', 'if((sweep&&mode!=-1&&mode!=6)||(!sweep&&mode>=0&&mode<6))continue;')
s=s.replace('if(!sweep||mode==-4||mode==-1||mode==6)', 'if((!sweep&&mode>=8)||mode==-4||mode==-1||mode==6)')
s=s.replace('mode==6){auto cur=', 'mode>=6){auto cur=')
(src/'bench.cpp').write_text(s)
