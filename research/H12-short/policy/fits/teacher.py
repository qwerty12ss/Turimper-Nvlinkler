from pathlib import Path
src=Path(__file__).parent.resolve()
orig=(src.parent/'replay.cc').read_text()
key='                r.prob[k]=std::exp(std::fma(b1,clamp(res,-2.f,2.f),y));'
assert orig.count(key)==1
orig=orig.replace(key,key+'''
                float *zrow=diagnostics+(7*t+u)*40;
                zrow[8+k]=norm;
                zrow[24+k]=clamp(res,-2.f,2.f);''')
orig=orig.replace('extern "C" int replay(','extern "C" int oracle(')
a=orig.index('            int q=-1,j=-1;')
b=orig.index('        if(!hist.seen){hist.learn(input[0]);')
orig=orig[:a]+'''
            int j=-1,top=0;
            for(int k=0;k<16;k++){
                if(r.id[k]==gold[t*7+d])j=k;
                if(r.prob[k]>r.prob[top])top=k;
            }
            float *row=diagnostics+(7*t+u)*40;
            row[0]=d*8+branch*4+r.bin;
            row[1]=j;
            row[2]=r.mass;
            row[3]=r.factor;
            row[4]=(j==top);
            row[5]=r.sub;
            row[6]=r.histmatch;
            row[7]=r.prob[top];
            if(j<0)break;
            Node& child=a[u+1];
            child.mass=r.value[j];child.parent=u;child.slot=j;
            child.token=r.id[j];child.ordinal=int(j!=top);
            child.side=r.side||child.ordinal>0;
            child.col=r.sub&&j==15?0:j;
            child.depth=d+1;
        }
''' + orig[b:]
orig=orig.replace('int mismatches=0;','')
orig=orig.replace("const int* actual=ids+2016,*input=ids+2152,", "const int* input=ids+2152,")
(src/'teacher.cc').write_text(orig)
