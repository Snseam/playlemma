#include "encode.hpp"
#include <cstdlib>

struct Row {
    H h,pool,cards;
    int enemy,kind,rank,n,k,lastkind,lastrank,lastn,lastk;
    Pass pass;
    float teacher;
};
static_assert(sizeof(Row)==96);
extern "C" {
int readgroups(const char *path,float *x,float *y,int *sizes,int cap){
    FILE* f=fopen(path,"rb"); if(!f)return -1;
    int offset=0,groups=0;
    unsigned short count;
    while(fread(&count,2,1,f)==1){
        if(count<2||count>32||offset+count>cap){fclose(f);return -2;}
        sizes[groups++]=count;
        for(int i=0;i<count;i++,offset++){
            Row r;if(fread(&r,sizeof(r),1,f)!=1){fclose(f);return -3;}
            Move m={r.cards,r.kind,r.rank,r.n,r.k};
            Move last={0,r.lastkind,r.lastrank,r.lastn,r.lastk};
            encode(x+D*offset,r.h,r.pool,r.enemy,last,r.pass,m);
            y[offset]=r.teacher;
        }
    }
    fclose(f);return groups;
}
}
