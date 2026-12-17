// Independent deterministic SM75 validation with the H14 layer capacities.
#include "../src/scale15.cu"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr,"%s\n",cudaGetErrorString(status));
        exit(1);
    }
}
int main(int argc, char **argv) {
    if (argc != 2 || (strcmp(argv[1],"0") && strcmp(argv[1],"1"))) return 2;
    int rank = argv[1][0]-'0', idx;
    check(cudaDeviceGetByPCIBusId(&idx,rank?"0000:84:00.0":"0000:83:00.0"));
    check(cudaSetDevice(idx));
    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop,idx));
    assert(prop.pciBusID==131+rank && prop.major==7 && prop.minor==5);
    constexpr int stride = 1792;
    constexpr int bytes = 6 << 20;
    constexpr int total = bytes*40;
    uint8_t *src,*dst;
    check(cudaMallocHost(&src,total));
    check(cudaMalloc(&dst,total));
    check(cudaMemset(dst,0x55,total));
    for (int i=0;i<total;++i) src[i]=uint8_t(i*17u+(i>>13)*31u+rank*251u+(i>>20)*3u);
    std::vector<uint8_t> expected(total,0x55), actual(total);
    std::vector<int> mapping(40*stride,-1);
    Plan plan{};
    for (int l=0;l<40;++l) {
        int base=l*bytes, w2=base+(4<<20);
        int start=l==39?28:0, n=l==0?248:l==39?228:l<25?169:170;
        plan.layers[l]={reinterpret_cast<uint4*>(src+base),reinterpret_cast<uint4*>(src+w2),
                        reinterpret_cast<uint4*>(dst+base),reinterpret_cast<uint4*>(dst+w2),start,n};
        for (int i=0;i<256;++i) {
            int e=(i*41+73*l+rank)&255;
            mapping[l*stride+i]=e;
            if (i>=start && i<start+n) continue;
            memcpy(expected.data()+base+i*16384,src+base+e*16384,16384);
            memcpy(expected.data()+w2+i*8192,src+w2+e*8192,8192);
        }
    }
    int *order;
    check(cudaMalloc(&order,mapping.size()*sizeof(int)));
    check(cudaMemcpy(order,mapping.data(),mapping.size()*sizeof(int),cudaMemcpyHostToDevice));
    auto bad=plan;
    bad.layers[0].count--;
    assert(prepare15(&bad)==-3);
    bad=plan;
    bad.layers[39].offset++;
    assert(prepare15(&bad)==-1);
    bad=plan;
    bad.layers[39].host13=bad.layers[39].device13;
    assert(prepare15(&bad)==-2);
    assert(prepare15(&plan)==0);
    for (int t=0;t<5;++t) {
        if (repair15(&plan,order,nullptr)) return 3;
        check(cudaDeviceSynchronize());
    }
    check(cudaMemcpy(actual.data(),dst,total,cudaMemcpyDeviceToHost));
    assert(expected==actual);
    fprintf(stderr,"GPU %d checked %d bytes\n",rank+3,total);
    check(cudaFree(order));
    check(cudaFree(dst));
    check(cudaFreeHost(src));
}
