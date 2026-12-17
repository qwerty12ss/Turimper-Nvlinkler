#include <cstdio>
#include <cstdlib>
#include <cstring>
#define CK(call) do{auto e=(call);if(e){fprintf(stderr,"%d %s\n",__LINE__,cudaGetErrorString(e));exit(2);}}while(0)
extern "C" void run(int rows,int pages,int ps,int T,half*q,unsigned char*k,unsigned char*v,int*i,int*b,int*r,half*y,half*g,half*l,float*part,float*lse,int splits,cudaStream_t stream){
 KERNEL<<<dim3(rows,1,splits),128,0,stream>>>(q,k,v,i,b,r,part,lse,y,g,l,.0625f*256.f,256.f,2048,256,ps*256,256,256,ps*256,256,256,T+1,pages,2048,256,2048,256,rows,pages,1,T,ps,pages,8,8,splits,(T+31)/32);
}
template<class T> T* alloc(int n){T* p;CK(cudaMallocManaged(&p,n*sizeof(T)));return p;}
int main(int argc,char** argv){
 int n; CK(cudaGetDeviceCount(&n));cudaDeviceProp p{}; CK(cudaGetDeviceProperties(&p,0));if(n!=1||!strstr(p.name,"CMP 50HX"))return 3;
 CK(cudaSetDevice(atoi(argv[1])));
 int rows=4608,ps=2304,pages=1+524288/ps,T=2051;
 auto q=alloc<half>(rows*2048),g=alloc<half>(rows*2048),y=alloc<half>(rows*2048),l=alloc<half>(256);
 auto k=alloc<unsigned char>(pages*ps*256),v=alloc<unsigned char>(pages*ps*256);
 auto i=alloc<int>(rows*(T+1)),b=alloc<int>(pages),r=alloc<int>(rows);
 for(int j=0;j<256;j++)((unsigned short*)l)[j]=((j&128)<<8)|((j&127)<<7);
 unsigned seed=42;
 for(int j=0;j<pages*ps*256;j++){seed=seed*1664525u+1013904223u;k[j]=(seed>>24)&191;v[j]=(seed>>16)&191;}
 for(int j=0;j<rows*2048;j++)q[j]=g[j]=__float2half((j%13-6)*.125f);
 for(int j=0;j<pages;j++)b[j]=(j*797+7)%pages;
 for(int j=0;j<rows;j++){r[j]=0;for(int u=0;u<T;u++){if(u%4==0)seed=seed*1664525u+1013904223u;i[j*(T+1)+u]=((seed>>13)&524284)+(u&3);}i[j*(T+1)+T]=T;}
 for(int repeat=0;repeat<3;repeat++){run(rows,pages,ps,T,q,k,v,i,b,r,y,g,l,nullptr,nullptr,1,0);CK(cudaDeviceSynchronize());}
}
