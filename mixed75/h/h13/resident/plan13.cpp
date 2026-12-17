// CPU only. Exact chain order of H12 warm.paths, independent of hash ordering.
// Sources are live decode slots, destinations follow immutable prefill layout.
#include <cstdint>
#include <algorithm>
namespace {
constexpr int N=6912, E=256, L=40, Max=3*N+4*E+1;
static_assert(sizeof(int)==4);
}
extern "C" int plan13(const int* meta, const int* nc, const int* pre,
                      const int* nh, int* words, int* info) {
    // All buffers supplied by the CPU wrapper, prevalidated extents.
    int src[N], owners[N]={}, starts[N], nodes[2*N];
    std::fill_n(src,N,-1);
    int base=0, out=0, pos=0, holes=0, missing=0;
    for(int l=0;l<L;l++) {
        const int* tab=meta+l*512;
        int n=nc[l], m=nh[l];
        if(n<1||n>E||m<n||m>E||base+n>N||out+(l?m:0)>N||(!l&&m!=E))return -1;
        // Exact inverse check rejects stale extra entries, duplicate IDs and
        // live slots pointing at rows outside the FP8 hot set.
        int hot[E]={};
        for(int i=0;i<m;i++) {
            int e=pre[l*E+i];
            if(unsigned(e)>=E||hot[e]++||(!l&&e!=i))return -2;
        }
        for(int i=0;i<n;i++) {
            int e=tab[E+i];
            if(unsigned(e)>=E||tab[e]!=i||!hot[e])return 0;
            if(!l){words[pos++]=e;words[pos++]=i;}
        }
        for(int i=0;i<E;i++) {
            int s=tab[i];
            if(s!=-1&&(unsigned(s)>=unsigned(n)||tab[E+s]!=i))return 0;
        }
        int begin=pos;
        for(int i=0;i<m;i++) {
            int e=pre[l*E+i], s=tab[e];
            if(s<0) {
                if(++missing>E)return -3;
                words[pos++]=i;words[pos++]=e;
            } else if(l&&base+s!=out+i) {
                src[out+i]=base+s;
                if(owners[base+s]++)return -4;
            }
        }
        if(pos!=begin) {
            int* h=info+3+3*holes++;
            h[0]=l;h[1]=begin;h[2]=(pos-begin)/2;
        }
        base+=n;
        if(l)out+=m;
    }
    if(base!=N||out!=N||missing!=E)return -5;
    int paths=0, end=0;
    // Open chains start at a slot with no incoming edge. Remaining cycles
    // use the lowest unvisited destination index, exactly as warm.paths.
    for(int pass=0;pass<2;pass++) {
        for(int i=0;i<N;i++) {
            if(src[i]<0||(!pass&&owners[i]))continue;
            starts[paths++]=end;
            int k=i;
            nodes[end++]=k;
            while(src[k]>=0) {
                int next=src[k];src[k]=-1;
                nodes[end++]=next;k=next;
            }
        }
    }
    if(pos+paths+1+end>Max)return -6;
    info[0]=paths;info[1]=pos;info[2]=holes;
    for(int i=0;i<paths;i++)words[pos++]=starts[i]+paths+1;
    words[pos++]=end+paths+1;
    std::copy_n(nodes,end,words+pos);
    return pos+end;
}
