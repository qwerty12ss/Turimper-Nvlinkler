// Standalone Vulkan diagnostic. No external data or inference-engine dependencies.
#include <vulkan/vulkan.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>
#include <utility>
using namespace std;
using U=uint32_t;
using Clock=chrono::steady_clock;
constexpr U Q=131072;
constexpr U AS_INPUT=VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
constexpr U SSBO=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
constexpr U AS_BUILD=VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
constexpr U CS=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
#define VK(x) do{auto rc=(x);if(rc!=VK_SUCCESS){fprintf(stderr,"Vulkan %d line %d\n",int(rc),__LINE__);exit(2);}}while(0)
VkInstance inst;
VkPhysicalDevice gpu;
VkDevice dev;
VkQueue qu;
VkCommandPool pool;
VkCommandBuffer cmd;
VkQueryPool ts;
VkDescriptorPool dp;
VkDescriptorSetLayout ds;
VkDescriptorSet set0;
VkPipelineLayout layout;
VkPipeline pipes[10];
VkPhysicalDeviceMemoryProperties mem;
float period;
U alignment;
#define FUNCS(M) M(vkCreateAccelerationStructureKHR) M(vkDestroyAccelerationStructureKHR) M(vkGetAccelerationStructureBuildSizesKHR) M(vkCmdBuildAccelerationStructuresKHR) M(vkGetAccelerationStructureDeviceAddressKHR)
#define DECLARE(f) PFN_##f p##f;
FUNCS(DECLARE)
void init(){
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName="Static geometry research";
    app.apiVersion=VK_API_VERSION_1_2;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ci.pApplicationInfo=&app;
    VK(vkCreateInstance(&ci,nullptr,&inst));
    U n=0;VK(vkEnumeratePhysicalDevices(inst,&n,nullptr));
    vector<VkPhysicalDevice> list(n);VK(vkEnumeratePhysicalDevices(inst,&n,list.data()));
    const uint8_t want[]={0xe8,0xf7,0x5e,0xf9,0xa7,0xa5,0x85,0x7b,0x57,0xc9,0xb3,0x03,0xa0,0x4f,0x62,0x41};
    for(auto g:list){
        VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
        VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES,&pci};
        VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,&id};
        vkGetPhysicalDeviceProperties2(g,&p);
        if(pci.pciBus!=5 || pci.pciDomain || pci.pciDevice || pci.pciFunction)continue;
        assert(!memcmp(want,id.deviceUUID,16) && p.properties.vendorID==0x10de && p.properties.deviceID==0x1e07);
        gpu=g;period=p.properties.limits.timestampPeriod;
        fprintf(stderr,"%s 0000:05:00.0 UUID verified, timestamp %.3f ns\n",p.properties.deviceName,period);
    }
    assert(gpu);
    VkPhysicalDeviceSubgroupProperties sub{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceProperties2 details{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,&sub};
    vkGetPhysicalDeviceProperties2(gpu,&details);
    assert(sub.subgroupSize==32 && (sub.supportedOperations&VK_SUBGROUP_FEATURE_BALLOT_BIT));
    VkPhysicalDeviceAccelerationStructurePropertiesKHR asp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 prop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,&asp};
    vkGetPhysicalDeviceProperties2(gpu,&prop);
    alignment=asp.minAccelerationStructureScratchOffsetAlignment;
    vkGetPhysicalDeviceMemoryProperties(gpu,&mem);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu,&n,nullptr);
    vector<VkQueueFamilyProperties> pp(n);vkGetPhysicalDeviceQueueFamilyProperties(gpu,&n,pp.data());
    U f=0;while(f<n && (!(pp[f].queueFlags&VK_QUEUE_COMPUTE_BIT)||pp[f].timestampValidBits!=64))f++;
    assert(f<n);
    float priority=1;
    VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    q.queueFamilyIndex=f;q.queueCount=1;q.pQueuePriorities=&priority;
    const char* names[]={"VK_KHR_acceleration_structure","VK_KHR_ray_query","VK_KHR_deferred_host_operations"};
    VkPhysicalDeviceRayQueryFeaturesKHR rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR af{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,&rq};
    VkPhysicalDeviceBufferDeviceAddressFeatures addr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,&af};
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,&addr};
    vkGetPhysicalDeviceFeatures2(gpu,&features);
    fprintf(stderr,"AS=%d rayQuery=%d BDA=%d scratch alignment=%d\n",af.accelerationStructure,rq.rayQuery,addr.bufferDeviceAddress,alignment);
    assert(rq.rayQuery && af.accelerationStructure && addr.bufferDeviceAddress);
    addr.bufferDeviceAddressCaptureReplay=addr.bufferDeviceAddressMultiDevice=VK_FALSE;
    af.accelerationStructureCaptureReplay=af.accelerationStructureHostCommands=af.accelerationStructureIndirectBuild=af.descriptorBindingAccelerationStructureUpdateAfterBind=VK_FALSE;
    VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,&addr};
    dc.queueCreateInfoCount=1; dc.pQueueCreateInfos=&q;dc.enabledExtensionCount=3;dc.ppEnabledExtensionNames=names;
    VK(vkCreateDevice(gpu,&dc,nullptr,&dev));vkGetDeviceQueue(dev,f,0,&qu);
#define GET(f) p##f=(PFN_##f)vkGetDeviceProcAddr(dev,#f);assert(p##f);
    FUNCS(GET)
    VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pc.queueFamilyIndex=f;pc.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VK(vkCreateCommandPool(dev,&pc,nullptr,&pool));
    VkCommandBufferAllocateInfo ac{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ac.commandPool=pool;ac.commandBufferCount=1;VK(vkAllocateCommandBuffers(dev,&ac,&cmd));
    VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};qp.queryType=VK_QUERY_TYPE_TIMESTAMP;qp.queryCount=2;
    VK(vkCreateQueryPool(dev,&qp,nullptr,&ts));
    VkDescriptorSetLayoutBinding bindings[4]{};
    for(U i=0;i<4;i++)bindings[i]={i,i?VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
    VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dl.bindingCount=4;dl.pBindings=bindings;VK(vkCreateDescriptorSetLayout(dev,&dl,nullptr,&ds));
    VkDescriptorPoolSize sizes[]={{bindings[0].descriptorType,1},{bindings[1].descriptorType,3}};
    VkDescriptorPoolCreateInfo di{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    di.maxSets=1;di.poolSizeCount=2;di.pPoolSizes=sizes;VK(vkCreateDescriptorPool(dev,&di,nullptr,&dp));
    VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    da.descriptorPool=dp;da.descriptorSetCount=1;da.pSetLayouts=&ds;VK(vkAllocateDescriptorSets(dev,&da,&set0));
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,12};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount=1;pl.pSetLayouts=&ds;pl.pushConstantRangeCount=1;pl.pPushConstantRanges=&range;
    VK(vkCreatePipelineLayout(dev,&pl,nullptr,&layout));
    for(int i=0;i<10;i++){
        ifstream file("build/"+to_string(i)+".spv",ios::binary|ios::ate);assert(file);
        vector<U> spv(size_t(file.tellg())/4);file.seekg(0);file.read((char*)spv.data(),spv.size()*4);assert(file);
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize=spv.size()*4;sm.pCode=spv.data();
        VkShaderModule module;VK(vkCreateShaderModule(dev,&sm,nullptr,&module));
        VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cp.layout=layout;cp.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,nullptr,0,VK_SHADER_STAGE_COMPUTE_BIT,module,"main",nullptr};
        VK(vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&cp,nullptr,&pipes[i]));
        vkDestroyShaderModule(dev,module,nullptr);
    }
}
void begin(){
    VK(vkResetCommandBuffer(cmd,0));
    VkCommandBufferBeginInfo b{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};VK(vkBeginCommandBuffer(cmd,&b));
}
double submit(){
    VkSubmitInfo s{VK_STRUCTURE_TYPE_SUBMIT_INFO};s.commandBufferCount=1;s.pCommandBuffers=&cmd;
    auto t=Clock::now();VK(vkQueueSubmit(qu,1,&s,VK_NULL_HANDLE));VK(vkQueueWaitIdle(qu));
    return chrono::duration<double,micro>(Clock::now()-t).count();
}
void barrier(U from,U to,U src=VK_ACCESS_MEMORY_WRITE_BIT,U dst=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT){
    VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};m.srcAccessMask=src;m.dstAccessMask=dst;
    vkCmdPipelineBarrier(cmd,from,to,0,1,&m,0,nullptr,0,nullptr);
}
void start(){
    vkCmdResetQueryPool(cmd,ts,0,2);
    vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,ts,0);
}
void finish(){vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,ts,1);VK(vkEndCommandBuffer(cmd));}
double micros(){
    uint64_t ticks[2];VK(vkGetQueryPoolResults(dev,ts,0,2,sizeof(ticks),ticks,8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT));
    return double(ticks[1]-ticks[0])*period*0.001;
}
struct Buffer{
    VkBuffer b{};
    VkDeviceMemory m{};
    VkDeviceSize size=0;
    VkDeviceAddress addr=0;
    void* ptr=nullptr;
    Buffer()=default;
    Buffer(const Buffer&)=delete;
    Buffer(size_t bytes,U usage,bool host=false){allocate(bytes,usage,host);}
    void allocate(size_t bytes,U usage,bool host=false){
        assert(!b);size=bytes;
        VkBufferCreateInfo c{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        c.size=size;c.usage=usage|(host?0:VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        VK(vkCreateBuffer(dev,&c,nullptr,&b));
        VkMemoryRequirements r;vkGetBufferMemoryRequirements(dev,b,&r);
        U flags=host?VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT:VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        U i=0;
        for(;i<mem.memoryTypeCount;i++)if((r.memoryTypeBits&(1u<<i))&&(mem.memoryTypes[i].propertyFlags&flags)==flags)break;
        assert(i<mem.memoryTypeCount);
        VkMemoryAllocateFlagsInfo f{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};f.flags=VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo a{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,host?nullptr:&f,r.size,i};
        VK(vkAllocateMemory(dev,&a,nullptr,&m));VK(vkBindBufferMemory(dev,b,m,0));
        if(host)VK(vkMapMemory(dev,m,0,size,0,&ptr));
        else{
            VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,nullptr,b};
            addr=vkGetBufferDeviceAddress(dev,&ai);assert(addr);
        }
    }
    void upload(const void* data){
        Buffer stage(size,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,true);memcpy(stage.ptr,data,size);
        begin();VkBufferCopy c{0,0,size};vkCmdCopyBuffer(cmd,stage.b,b,1,&c);
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT,AS_BUILD|CS);VK(vkEndCommandBuffer(cmd));submit();
    }
    vector<U> read(){
        Buffer stage(size,VK_BUFFER_USAGE_TRANSFER_DST_BIT,true);
        begin();barrier(CS,VK_PIPELINE_STAGE_TRANSFER_BIT);VkBufferCopy c{0,0,size};vkCmdCopyBuffer(cmd,b,stage.b,1,&c);
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT);VK(vkEndCommandBuffer(cmd));submit();
        return vector<U>((U*)stage.ptr,(U*)stage.ptr+size/4);
    }
    ~Buffer(){if(ptr)vkUnmapMemory(dev,m);if(b)vkDestroyBuffer(dev,b,nullptr);if(m)vkFreeMemory(dev,m,nullptr);}
};
struct Accel{
    Buffer data;
    VkAccelerationStructureKHR h{};
    uint64_t scratch=0;
    double us=0;
    void build(const Buffer& inputs,U count,bool bottom){
        VkAccelerationStructureGeometryKHR g{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        if(bottom){
            g.geometryType=VK_GEOMETRY_TYPE_TRIANGLES_KHR;g.flags=VK_GEOMETRY_OPAQUE_BIT_KHR;
            auto& tri=g.geometry.triangles;
            tri={VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
            tri.vertexFormat=VK_FORMAT_R32G32B32_SFLOAT;tri.vertexData.deviceAddress=inputs.addr;
            tri.vertexStride=12;tri.maxVertex=3*count-1;tri.indexType=VK_INDEX_TYPE_NONE_KHR;
        }else{
            g.geometryType=VK_GEOMETRY_TYPE_INSTANCES_KHR;
            g.geometry.instances={VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
            g.geometry.instances.data.deviceAddress=inputs.addr;
        }
        VkAccelerationStructureBuildGeometryInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        info.type=bottom?VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR:VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        info.flags=VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        info.mode=VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;info.geometryCount=1;info.pGeometries=&g;
        VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        pvkGetAccelerationStructureBuildSizesKHR(dev,VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,&info,&count,&sizes);
        data.allocate(sizes.accelerationStructureSize,VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
        scratch=sizes.buildScratchSize;Buffer tmp(scratch+alignment,SSBO);
        VkAccelerationStructureCreateInfoKHR c{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        c.buffer=data.b;c.type=info.type;c.size=data.size;VK(pvkCreateAccelerationStructureKHR(dev,&c,nullptr,&h));
        info.dstAccelerationStructure=h;info.scratchData.deviceAddress=(tmp.addr+alignment-1)/alignment*alignment;
        VkAccelerationStructureBuildRangeInfoKHR range{count,0,0,0};const auto* p=&range;
        begin();start();pvkCmdBuildAccelerationStructuresKHR(cmd,1,&info,&p);
        barrier(AS_BUILD,CS|AS_BUILD);finish();
        submit();vector<double> samples;
        for(int i=0;i<5;i++){submit();samples.push_back(micros());}
        sort(samples.begin(),samples.end());us=samples[2];
    }
    ~Accel(){if(h)pvkDestroyAccelerationStructureKHR(dev,h,nullptr);}
};
struct Point {double x,y;};
struct V {float x,y,z;};
struct Pair {U x,y;};
struct Scene{
    string name;
    U side;
    vector<V> verts;
    vector<U> index;
    vector<Pair> qs;
    vector<U> truth;
    vector<Pair> centers;
    vector<int> modes;
    static U dist(Pair a,Pair b){
        int x=int(a.x)-int(b.x),y=int(a.y)-int(b.y);
        return x*x+y*y;
    }
    #include "panels.inc"
    void history(U n,U keys,int shift=0,bool common=false){
        name="prev"+to_string(n)+"x"+to_string(n/keys);side=keys;modes={0,3,6};
        float scale=ldexpf(1,-shift);
        memcpy(&side,&scale,4);
        if(shift)name+="_s"+to_string(shift);
        if(common)name+="_same8";
        mt19937 gen(781);
        index.resize(keys+1+n);
        vector<U> key(n);
        index[0]=keys+1;
        for(U t=0;t<n;t++){
            U k=key[t]=gen()%keys;
            ++index[k+1];
            float x=k%256,y=k/256,z=t*scale;
            verts.insert(verts.end(),{{x-.375f,y-.375f,z},{x+.375f,y-.375f,z},{x,y+.375f,z}});
        }
        for(U k=0;k<keys;k++)index[k+1]+=index[k];
        vector<U> pos(index.begin(),index.begin()+keys);
        for(U i=0;i<n;i++)index[pos[key[i]]++]=i;
        for(U i=0;i<Q;i++){
            U k=gen()%keys,t=gen()%(n+1);
            if(common && i%8) k=qs.back().x;
            if(i%4096==0)t=0;
            if(i%4096==1)t=n;
            qs.push_back({k,t});
            auto b=index.begin()+index[k];
            auto p=lower_bound(b,index.begin()+index[k+1],t);
            truth.push_back(p==b?~0u:p[-1]);
        }
    }
    void affine(U s,bool bake){
        side=s;name=string(bake?"cells":"planes")+to_string(s*s);
        modes=bake?vector<int>{2,4,5}:vector<int>{1};
        mt19937 gen(613);
        for(U y=0;y<s;y++)for(U x=0;x<s;x++)
            centers.push_back({U(x*256+80+gen()%97),U(y*256+80+gen()%97)});
        const double scale=double(s*256);
        for(U i=0;i<s*s;i++){
            auto c=centers[i];
            double a=c.x/scale,b=c.y/scale;
            if(!bake){
                for(auto p:{Point{-1,-1},Point{4,-1},Point{-1,4}})
                    verts.push_back({float(p.x),float(p.y),float(2*(a*p.x+b*p.y)-a*a-b*b)});
                index.push_back(i);continue;
            }
            vector<Point> poly={{-.001,-.001},{1.001,-.001},{1.001,1.001},{-.001,1.001}};
            for(U j=0;j<s*s;j++){
                if(i==j)continue;
                double u=centers[j].x/scale,v=centers[j].y/scale;
                auto val=[=](Point p){return 2*((a-u)*p.x+(b-v)*p.y)+u*u+v*v-a*a-b*b;};
                vector<Point> out;
                auto last=poly.back();
                for(auto p:poly){
                    double x=val(last),y=val(p);
                    if((x>=0)!=(y>=0)){
                        double r=x/(x-y);
                        out.push_back({last.x+r*(p.x-last.x),last.y+r*(p.y-last.y)});
                    }
                    if(y>=0)out.push_back(p);
                    last=p;
                }
                poly.swap(out);assert(poly.size()>=3);
            }
            for(size_t j=2;j<poly.size();j++){
                index.push_back(i);
                for(auto p:{poly[0],poly[j-1],poly[j]})verts.push_back({float(p.x),float(p.y),0});
            }
        }
        for(U i=0;i<Q;i++){
            Pair p={U(gen()%(s*256)),U(gen()%(s*256))};qs.push_back(p);
            U best=~0u,id=~0u;
            for(U j=0;j<s*s;j++){
                U r=dist(p,centers[j]);
                if(r<best){best=r;id=j;}
            }
            truth.push_back(id);
        }
    }
};
void bind(VkAccelerationStructureKHR h,Buffer& q,Buffer& data,Buffer& out){
    VkWriteDescriptorSetAccelerationStructureKHR a{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
    a.accelerationStructureCount=1;a.pAccelerationStructures=&h;
    VkDescriptorBufferInfo b[]={{q.b,0,q.size},{data.b,0,data.size},{out.b,0,out.size}};
    VkWriteDescriptorSet w[4]{};
    for(U i=0;i<4;i++){
        w[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;w[i].dstSet=set0;w[i].dstBinding=i;w[i].descriptorCount=1;
        w[i].descriptorType=i?VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        if(!i)w[i].pNext=&a;
        else w[i].pBufferInfo=&b[i-1];
    }
    vkUpdateDescriptorSets(dev,4,w,0,nullptr);
}
const char* labels[]={"ray_prev","ray_plane","ray_cell","directory","all_centers","grid9","xor","ray_panel","panel_loop","panel_warp"};
void record(int mode,U side,U n,U repeat,U seed){
    begin();start();
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&set0,0,nullptr);
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipes[mode]);
    for(U j=0;j<repeat;j++){
        U args[3]={n,side,seed+j*10976};
        vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(args),args);
        vkCmdDispatch(cmd,mode==9?(n+3)/4:(n+127)/128,1,1);
        barrier(CS,CS);
    }
    finish();
}
void run(Scene& s,FILE* raw,FILE* geom,FILE* audit,bool small=false){
    fprintf(stderr,"%s triangles=%zu\n",s.name.c_str(),s.verts.size()/3);
    Buffer v(s.verts.size()*sizeof(V),AS_INPUT);v.upload(s.verts.data());
    Accel blas;blas.build(v,s.verts.size()/3,true);
    VkAccelerationStructureInstanceKHR obj{};
    obj.transform.matrix[0][0]=obj.transform.matrix[1][1]=obj.transform.matrix[2][2]=1;
    obj.mask=255;obj.flags=VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    VkAccelerationStructureDeviceAddressInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,nullptr,blas.h};
    obj.accelerationStructureReference=pvkGetAccelerationStructureDeviceAddressKHR(dev,&info);
    Buffer instances(sizeof(obj),AS_INPUT);instances.upload(&obj);
    Accel tlas;tlas.build(instances,1,false);
    Buffer input(Q*8,SSBO),output(Q*4,SSBO),index(s.index.size()*4,SSBO);
    input.upload(s.qs.data());index.upload(s.index.data());
    vector<U> codes;for(auto p:s.centers)codes.push_back(p.x|(p.y<<16));
    Buffer cent(max(size_t(4),codes.size()*4),SSBO);if(codes.size())cent.upload(codes.data());
    fprintf(geom,"%s,%zu,%lu,%lu,%lu,%lu,%lu,%.4f,%.4f,%lu\n",s.name.c_str(),s.verts.size()/3,v.size,blas.data.size,tlas.data.size,
            blas.scratch,tlas.scratch,blas.us,tlas.us,index.size);
    fflush(geom);
    auto choose=[&](int m){bind(tlas.h,input,(m==4||m==5)?cent:index,output);};
    for(int m:s.modes){
        choose(m);record(m,s.side,Q,1,0);submit();auto a=output.read();
        // Overwrite contents before repeat to detect omitted stores.
        begin();vkCmdFillBuffer(cmd,output.b,0,output.size,0xace0babe);
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT,CS);VK(vkEndCommandBuffer(cmd));submit();
        record(m,s.side,Q,1,0);submit();auto b=output.read();
        U mismatch=0,ties=0,bad=0,repeat=0,miss=0,wantMiss=0,maxloss=0;
        for(U i=0;i<Q;i++){
            U gold=m==6?(s.qs[i].x^s.qs[i].y):s.truth[i];
            repeat+=a[i]!=b[i];miss+=a[i]==~0u;wantMiss+=gold==~0u;
            if(a[i]==gold)continue;
            ++mismatch;
            if(s.centers.size() && a[i]<s.centers.size()){
                U loss=Scene::dist(s.qs[i],s.centers[a[i]])-Scene::dist(s.qs[i],s.centers[gold]);
                if(loss==0){++ties;continue;}
                maxloss=max(maxloss,loss);
            }
            ++bad;
        }
        fprintf(audit,"%s,%s,%u,%u,%u,%u,%u,%u,%u,%u\n",s.name.c_str(),labels[m],Q,mismatch,ties,bad,repeat,miss,wantMiss,maxloss);
        fflush(audit);
    }
    mt19937 rng(251);
    for(U n:{8u,32u,4608u,Q}){
        if(small && n>32)break;
        U batch=n<=32?64:(n==Q?1:8);
        if(s.modes[0]==1 && s.side==32 && n>=4608)batch=1;
        for(int iter=-3;iter<21;iter++){
            shuffle(s.modes.begin(),s.modes.end(),rng);
            for(int m:s.modes){
                choose(m);
                U seed=(iter+3)*(s.name.find("_same8")==string::npos?5309:5312);
                record(m,s.side,n,batch,seed);
                double host=submit();double gpu_us=micros();
                if(iter>=0)fprintf(raw,"%s,%s,%u,%d,%u,%.6f,%.6f\n",s.name.c_str(),labels[m],n,iter,batch,gpu_us/batch,host/batch);
                if(batch>1){
                    record(m,s.side,n,1,seed);host=submit();gpu_us=micros();
                    if(iter>=0)fprintf(raw,"%s,%s,%u,%d,1,%.6f,%.6f\n",s.name.c_str(),labels[m],n,iter,gpu_us,host);
                }
            }
        }
        fflush(raw);
    }
}
int main(int argc,char** argv){
    bool first=argc==2 && string(argv[1])=="first";
    init();
    auto raw=fopen(first?"data/times.csv":"data/times2.csv","w"),geom=fopen(first?"data/geometry.csv":"data/geometry2.csv","w"),audit=fopen(first?"data/audit.csv":"data/audit2.csv","w");
    assert(raw && geom && audit);
    fprintf(raw,"scene,mode,n,rep,batch,gpu_us,submit_wait_us\n");
    fprintf(geom,"scene,triangles,vertex_B,blas_B,tlas_B,blas_scratch_B,tlas_scratch_B,blas_us,tlas_us,index_B\n");
    fprintf(audit,"scene,mode,n,wrong_id,ties,strict_error,repeat_diff,miss,expected_miss,max_sq_loss\n");
    if(!first){
        for(int shift:{0,11,19}){
            Scene s;s.history(524288,65536,shift);run(s,raw,geom,audit,shift==0);
        }
        for(U n:{131072u,262144u}){
            Scene s;s.history(n,n/8,19);run(s,raw,geom,audit);
        }
        for(bool common:{false,true}){
            Scene s;s.history(524288,common?65536:128,19,common);run(s,raw,geom,audit);
        }
        for(U w:{2u,8u}){
            Scene s;s.panels(w);run(s,raw,geom,audit);
        }
    }else{
    for(U n:{131072u,262144u,524288u,0u}){
        Scene s;
        if(n)s.history(n,n/8);
        else s.history(524288,128);
        run(s,raw,geom,audit);
    }
    for(U side:{8u,32u})for(bool baked:{false,true}){
        Scene s;s.affine(side,baked);run(s,raw,geom,audit);
    }
    }
    fclose(raw);fclose(geom);fclose(audit);
    for(auto pipe:pipes)vkDestroyPipeline(dev,pipe,nullptr);
    vkDestroyPipelineLayout(dev,layout,nullptr);vkDestroyDescriptorPool(dev,dp,nullptr);
    vkDestroyDescriptorSetLayout(dev,ds,nullptr);vkDestroyQueryPool(dev,ts,nullptr);vkDestroyCommandPool(dev,pool,nullptr);
    vkDestroyDevice(dev,nullptr);vkDestroyInstance(inst,nullptr);
    return 0;
}
