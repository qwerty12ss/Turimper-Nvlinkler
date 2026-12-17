from pathlib import Path
import hashlib,os
root=Path(__file__).resolve().parents[1]
s=(Path(os.environ['h'])/'h12/cuda/kernels/keep8.cu').read_text()
assert hashlib.sha256(s.encode()).hexdigest()=='c267638966d4b1039029150bf15267c95ed163d6678431d1e52ded35f79858a3'
def sub(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a))
 s=s.replace(a,b)
sub('int Batch,bool Single>\n__global__','int Batch,bool Single,int Opt>\n__global__')
sub('  const int sid=tab.expert_slot[t];','''  __shared__ int format[(Opt&1)?256:1];
  if constexpr(Opt&1)format[t]=fmt[t];
  const int sid=tab.expert_slot[t];''')
sub('const int f=fmt[t];','const int f=(Opt&1)?format[t]:fmt[t];')
sub('valid && fmt[e]>=0','valid && ((Opt&1)?format[e]:fmt[e])>=0')
sub('atomicAdd(stats,__popc(fp8));','if constexpr(!(Opt&2))atomicAdd(stats,__popc(fp8));')
sub('if(active!=fp8)atomicAdd','if constexpr(!(Opt&2))if(active!=fp8)atomicAdd')
sub('if(none)atomicAdd(stats+2,1);','''if constexpr(Opt&2){
       unsigned nf=(total>>8)&255, nq=(total&255)-nf;
       if(nf)atomicAdd(stats,nf);
       if(nq)atomicAdd(stats+1,nq);
     }
     if(none)atomicAdd(stats+2,1);''')
sub('keep8_kernel<8,3,true,8,b,s>', 'keep8_kernel<8,3,true,8,b,s,k>')
s=s[:s.index('   PICK(1,0,false)')]+'''   PICK(1,4,true);PICK(2,4,true);PICK(3,4,true);
'''+s[s.index('   default:return cudaErrorInvalidValue;'):]
(root/'src/route.cu').write_text(s)
