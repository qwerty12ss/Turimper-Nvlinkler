    void panels(U width){
        side=width;name="panels"+to_string(width);
        modes={7,8,9,6};
        mt19937 gen(731);
        for(U k=1;k<=256;k++)for(U j=0;j<256;j++){
            U y=(j%16)*32+gen()%(33-width),z=(j/16)*32+gen()%(33-width);
            index.push_back(y|(z<<9));
            float x=k,a=y,b=z,c=y+width,d=z+width;
            verts.insert(verts.end(),{{x,a,b},{x,c,b},{x,c,d},{x,c,d},{x,a,d},{x,a,b}});
        }
        uint64_t probes=0;
        for(U i=0;i<Q;i++){
            U a=gen()%512,b=gen()%512,c=gen()%512,d=gen()%512;
            qs.push_back({a|(b<<9),c|(d<<9)});
            U result=~0u;
            for(U k=1;k<=256;k++){
                ++probes;
                U y=(a*(256-k)+c*k)/256,z=(b*(256-k)+d*k)/256;
                U id=(k-1)*256+y/32+16*(z/32),code=index[id];
                if(y-(code&511u)<width && z-(code>>9)<width){result=id;break;}
            }
            truth.push_back(result);
        }
        fprintf(stderr,"%s mean CPU probes %.6f\n",name.c_str(),double(probes)/Q);
    }
