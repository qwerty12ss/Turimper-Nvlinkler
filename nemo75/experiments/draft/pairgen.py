"""Generate experimental A/B variants from the current kernel in a scratch copy."""
from pathlib import Path
import sys
scratch=Path(sys.argv[1])
p=scratch/'decode/retain.cuh'
s=p.read_text().replace('__global__ void replace(Bank bank,Policy policy,const Route* routes,int cells){','template<bool twin=false>\n__global__ void replace(Bank bank,Policy policy,const Route* routes,int cells){')
s=s.replace('    int h=freq[e];','''    if constexpr(twin){
        if(e<cells){
            int id=which[e],j=e,count=0;
            if(freq[id]>1){
                for(int k=0;k<e;k++)count+=which[k]==id;
                if(count&1)j=-1;
                else for(int k=e+1;k<cells;k++)if(which[k]==id){j=k;break;}
            }
            policy.plan->twin[e]=j;
        }
    }
    int h=freq[e];''')
p.write_text(s)
p=scratch/'decode/expert.cuh'
s=p.read_text().replace('    int jobs,slot','    int twin[T*WMAX];\n    int jobs,slot')
s=s.replace('__device__ __forceinline__ void unpack4','template<bool fold>\n__device__ __forceinline__ void unpack4')
s=s.replace('=pair.x*16384.f','=fold?pair.x:pair.x*16384.f').replace('=pair.y*16384.f','=fold?pair.y:pair.y*16384.f')
s=s.replace('template<bool down,bool staged,bool pairs>','template<bool down,bool staged,bool pairs,bool fold=false,bool twin=false>')
s=s.replace('    const Route* rt=routes+j/T;', '''    int q=twin?plan->twin[j]:j;
    if(q<0)return;
    const Route* rt=routes+j/T;''')
s=s.replace('    float acc=0;', '''    const float* other=down?tmp+q*H:routes[q/T].x;
    float acc=0,second=0;''')
s=s.replace('        float v=0;','''        if(fold)f*=16384.f;
        float v=0,u2=0;''')
s=s.replace('unpack4(u>>','unpack4<fold>(u>>')
s=s.replace('v=fmaf(c,x[(y*8+k)*(K/32)+g],v);','''v=fmaf(c,x[(y*8+k)*(K/32)+g],v);
                if(twin&&q!=j)u2=fmaf(c,other[(y*8+k)*(K/32)+g],u2);''')
s=s.replace('        acc+=v*f;','        acc+=v*f;second+=u2*f;')
s=s.replace('    acc=sum(acc);','''    if(twin&&q!=j){
        second=sum(second);
        if(!lane)out[q*N+(down?row:(row%32)*(N/32)+row/32)]=down?second*routes[q/T].weights[q%T]:act(second);
    }
    acc=sum(acc);''')
s=s.replace('    replace<<<1,E,0,s>>>(b,policy,in,width*T);','''    if(expert_mode==21||expert_mode==22)replace<true><<<1,E,0,s>>>(b,policy,in,width*T);
    else replace<false><<<1,E,0,s>>>(b,policy,in,width*T);''')
s=s.replace('    fast<false,true,true><<<dim3(H/4,T*width)', '''    if(expert_mode==20){
        fast<false,true,true,true><<<dim3(H/4,T*width),128,0,s>>>(b,in,nullptr,tmp,a,scratch);
        fast<true,true,true,true><<<dim3(L/4,T*width),128,0,s>>>(b,in,tmp,partial,a,scratch);
        return;
    }
    if(expert_mode==21){
        fast<false,true,true,true,true><<<dim3(H/4,T*width),128,0,s>>>(b,in,nullptr,tmp,a,scratch);
        fast<true,true,true,true,true><<<dim3(L/4,T*width),128,0,s>>>(b,in,tmp,partial,a,scratch);
        return;
    }
    if(expert_mode==22){
        fast<false,true,true,false,true><<<dim3(H/4,T*width),128,0,s>>>(b,in,nullptr,tmp,a,scratch);
        fast<true,true,true,false,true><<<dim3(L/4,T*width),128,0,s>>>(b,in,tmp,partial,a,scratch);
        return;
    }
    fast<false,true,true><<<dim3(H/4,T*width)''')
p.write_text(s)
