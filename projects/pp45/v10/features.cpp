#include "features.hpp"
extern "C" {
struct FeatureInput {H hand,unseen;int enemy;Move target;const int* pass16;const int* actors;const Move* history;int history_n,seat;const Move* actions;int action_n;};
struct FeatureOutput {float *ranks,*history_x,*global_x,*actions;};
int v10_encode(const FeatureInput* in,FeatureOutput* out){
    if(!in||!out||in->enemy<1||in->enemy>15||in->history_n<0||in->history_n>80||in->action_n<0||in->action_n>8192||
       in->seat<0||in->seat>1||!in->pass16||!out->ranks||!out->global_x||
       (in->history_n&&(!in->history||!in->actors||!out->history_x))||(in->action_n&&(!in->actions||!out->actions)))return -1;
    v10::encode(in->hand,in->unseen,in->enemy,in->target,in->pass16,in->actors,in->history,in->history_n,in->seat,in->actions,in->action_n,out->ranks,out->history_x,out->global_x,out->actions);return 0;
}
int v10_encode_batch(const FeatureInput* in,FeatureOutput* out,int count){
    if(count<0||count>100000||(!in&&count)||(!out&&count))return -1;
    for(int i=0;i<count;i++){if(v10_encode(in+i,out+i))return i+1;}return 0;
}
}
