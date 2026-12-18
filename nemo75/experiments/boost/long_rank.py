from pathlib import Path
src=Path(__file__).with_name('compact_rank.cu')
s=src.read_text()
t=(src.parents[2]/'batch/radix.cuh').read_text()
a=t[t.index('template <int Shift'):t.index('template <int V>')]
a=a.replace('bool Group','int GROUP,int SAMPLE').replace('void step(', 'void sampled(')
a=a.replace('for (int i = t; i < n; i += T) {', '''const int groups=SAMPLE/GROUP;
    int offset=(blockIdx.x*23u)%max(1u,unsigned(n/SAMPLE));
    for (int j=t;j<SAMPLE;j+=T) {
        unsigned tile=j/GROUP;
        int i=min(n-1,int((tile*unsigned(n/GROUP))/groups)*GROUP+j%GROUP+offset);''')
a=a.replace('if constexpr (Group)','if constexpr (false)')
s=s.replace('constexpr int CAP=3968, SAMPLE=7680;',a+'constexpr int CAP=3968;').replace('int GROUP,bool check_zero','int GROUP,int SAMPLE')
s=s.replace('size,gtzero,eqzero','size').replace('size=gtzero=eqzero=0','size=0')
s=s[:s.index('    const int pitch=')]+'''    __syncthreads();
    sampled<20,12,GROUP,SAMPLE>(scores,n,w);
    sampled<10,10,GROUP,SAMPLE>(scores,n,w);
'''+s[s.index('    unsigned limit='):]
s=s.replace('RUN(V,G) wide_radix::compact<V,G,false>','RUN(V,G,S) wide_radix::compact<V,G,S>')
s=s.replace('RUN(4,4)','RUN(8,4,16384)').replace('RUN(8,4)','RUN(8,4,32768)').replace('RUN(8,2)','RUN(8,8,32768)').replace('RUN(16,4)','RUN(16,8,32768)')
src.with_name('long_rank.cu').write_text(s)
