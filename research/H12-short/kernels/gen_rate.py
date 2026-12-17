from pathlib import Path
import hashlib,gen_mem
here=Path(__file__).parent.resolve()
r=here.parents[2]/'qwen4-fp8-sm75-tp2'/'mixed75/kernels'
m=(r/'mix13.cu').read_text()
a=gen_mem.body(m[:m.index('extern "C" int prepare13')],True)
ref=a[a.index(' if constexpr(S>1)'):]
a=a[:a.index(' if constexpr(S>1)')]
one=gen_mem.once
a=one(a,'template<int S,int Mode>','template<int S,int Mode,int Act,int Split>')
a=one(a,'template<bool FP4,int S,int Mode>','template<bool FP4,int S,int Mode,int Act>')
a=one(a,'const U* __restrict__ X,float (&c)[4][4])','const U* __restrict__ X,float (&c)[4][4],int row,bool live)')
a=one(a,'U x0=load_input<Mode>(X+g*1024+j*8+pair),x1=load_input<Mode>(X+g*1024+j*8+pair+4);',
'''U x0=0,x1=0;
   if(Act!=2 || live){
     x0=load_input<Mode>(X+row*1024+j*8+pair);
     x1=load_input<Mode>(X+row*1024+j*8+pair+4);
   }''')
a=one(a,' Task task=tasks[idx];',''' Task task=tasks[idx];
 int row=lane>>2;
 bool live=((row<4?task.lo:task.hi)>>(8*(row&3)))&255;
 if constexpr (Act==1)row=live?row:task.first>>3;''')
a=a.replace(',S,Mode>(', ',S,Mode,Act>(').replace(',X,c);',',X,c,row,live);')
ref=one(ref,'if(part)return;','''if(part)return;
   if constexpr(Split==4 || Split==5)if(!visible)return;''')
ref=one(ref,'if(part){','if(part && (Split!=5 || visible)){')
ref=one(ref,'U bits=((lane&3)<2?task.lo:task.hi)>>(16*(lane&1));','')
assert ref.endswith('}\n')
a+=r'''
 U bits=((lane&3)<2?task.lo:task.hi)>>(16*(lane&1));
 bool visible=bits&65535;
 if constexpr(Split==0 || Split==4 || Split==5){
'''+ref[:-2]+r'''
 }else{
    constexpr bool skip=Split==2;
    __shared__ float4 buf[skip?3:4][4][64];
    float4 own=make_float4(0.f,0.f,0.f,0.f);
    #pragma unroll
    for(int q=0;q<4;q++){
      float4 value=make_float4(c[q][0],c[q][1],c[q][2],c[q][3]);
      if(skip && q==part)own=value;
      else if(Split!=6 || visible)buf[part-(skip && part>q)][q][tid]=value;
    }
    __syncthreads();
    if constexpr(Split==3||Split==6)if(!visible)return;
    float4 res=make_float4(0.f,0.f,0.f,0.f);
    #pragma unroll
    for(int q=0;q<4;q++){
      float4 f;
      if(skip && q==part)f=own;
      else f=buf[q-(skip && q>part)][part][tid];
      if(q==0)res=f;
      else{
       res.x=__fadd_rn(res.x,f.x);res.y=__fadd_rn(res.y,f.y);
       res.z=__fadd_rn(res.z,f.z);res.w=__fadd_rn(res.w,f.w);
      }
    }
    #pragma unroll
    for(int z=0;z<2;z++){
      U used=(bits>>(z*8))&255;
      while(used){
        int r=((lane&3)*2+z)*8+__ffs(used)-1;
        int idx=r*512+n64*64+lane/4+part*16;
        y8[idx]=__float2half_rn((z?res.y:res.x)*alpha);
        y8[idx+8]=__float2half_rn((z?res.w:res.z)*alpha);
        used&=used-1;
      }
    }
 }
}
'''
sig=m[m.index('extern "C" int w13'):m.index(' #define RUN')].replace('w13(','w13rate(')
a+=sig+' switch(split){\n'
for action in range(3):
    for mode in range(7):
        a+=f' case {100+action*10+mode}:mix13<4,2,{action},{mode}><<<256,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,y8,y4); break;\n'
a+='default:return cudaErrorInvalidValue;\n }\n return cudaPeekAtLastError();\n}\n'
print('mix13.cu',hashlib.sha256(m.encode()).hexdigest())
(here/'rate.cu').write_text(gen_mem.header+a)
source=(here/'rate.cu').read_text()
i=source.index('template<int S,int Mode,int Act,int Split>')
j=source.index('extern "C" int w13rate')
bounded=source[i:j].replace('void mix13(', 'void __launch_bounds__(256,4) bounded13(')
all_runs=source[j:]
extra=[s.replace('mix13<','bounded13<').replace('case 1','case 2') for s in all_runs.splitlines() if 'case 1' in s and int(s.split('case ')[1].split(':')[0])%10 in (1,3,6)]
assert len(extra)==9
(here/'rate.cu').write_text(source[:j]+bounded+all_runs.replace('default:return','\n'.join(extra)+'\ndefault:return'))
