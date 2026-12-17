#include <cstdio>
#include <cstdlib>
#define CK(call) do{auto e=(call);if(e){fprintf(stderr,"%d %s\n",__LINE__,cudaGetErrorString(e));return 2;}}while(0)
template<class T> T* alloc(int n){T* p;if(cudaMallocManaged(&p,n*sizeof(T)))exit(4);return p;}
int main(int argc,char** argv){
 CK(cudaSetDevice(atoi(argv[1])));
 int rows=4608,ps=2304,pages=228,T=2051;
 auto q=alloc<half>(rows*2048),g=alloc<half>(rows*2048),y=alloc<half>(rows*2048),l=alloc<half>(256);
 auto k=alloc<unsigned char>(pages*ps*512),v=k+256;
 auto i=alloc<int>(rows*(T+1)),b=alloc<int>(pages),r=alloc<int>(rows);
 for(int j=0;j<256;j++)((unsigned short*)l)[j]=((j&128)<<8)|((j&127)<<7);
 unsigned seed=42;
 for(int j=0;j<pages*ps*512;j++){seed=seed*1664525u+1013904223u;k[j]=(seed>>24)&191;}
 for(int j=0;j<rows*2048;j++)q[j]=g[j]=__float2half((j%13-6)*.125f);
 for(int j=0;j<pages;j++)b[j]=(j*797+7)%pages;
 for(int j=0;j<rows;j++){r[j]=0;for(int u=0;u<T;u++){if(u%4==0)seed=seed*1664525u+1013904223u;i[j*(T+1)+u]=((seed>>13)&524284)+(u&3);}i[j*(T+1)+T]=T;}
 for(int repeat=0;repeat<3;repeat++){if(run(rows,pages,ps,T,q,k,v,i,b,r,y,g,l,nullptr,nullptr,1,0))return 3;CK(cudaDeviceSynchronize());}
}
