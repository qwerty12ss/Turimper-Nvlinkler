extern "C" void init_load(),launch_load(int),wait_load(),check_load(int),end_load();
void mixed(){
    init_load();
    Scene s;s.panels(8);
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
    bind(tlas.h,input,index,output);
    auto raw=fopen("data/mixed.csv","w");assert(raw);
    fprintf(raw,"load,rep,order,host_us,first_call_us,vk_us\n");
    mt19937 gen(408);
    for(int load:{0,1}){
        record(7,8,Q,128,0);submit();
        for(int rep=-3;rep<17;rep++){
            vector<string> order={"vk","cuda","vk_cuda","cuda_vk"};
            shuffle(order.begin(),order.end(),gen);
            for(auto& kind:order){
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&cmd;
                auto vk=[&](){VK(vkQueueSubmit(qu,1,&si,VK_NULL_HANDLE));};
                auto start=Clock::now();
                if(kind=="vk"||kind=="vk_cuda")vk();else launch_load(load);
                auto first=Clock::now();
                if(kind=="vk_cuda")launch_load(load);
                if(kind=="cuda_vk")vk();
                if(kind!="cuda") {VK(vkQueueWaitIdle(qu));}
                if(kind!="vk")wait_load();
                double wall=chrono::duration<double,micro>(Clock::now()-start).count();
                if(rep>=0)fprintf(raw,"%s,%d,%s,%.3f,%.3f,%.3f\n",load?"hmma":"sweep",rep,kind.c_str(),wall,
                    chrono::duration<double,micro>(first-start).count(),kind=="cuda"?0.:micros());
            }
        }
        check_load(load);fflush(raw);
        auto vals=output.read();
        for(U j=0;j<Q;j++)assert(vals[j]==s.truth[(j+127*10976)&(Q-1)]);
    }
    fprintf(stderr,"CUDA + Vulkan output check passed\n");fclose(raw);end_load();
}
