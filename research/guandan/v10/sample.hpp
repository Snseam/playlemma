#pragma once
#include "../v9/records.hpp"
namespace ten {
using namespace student;
struct Label {
    byte regular=0,bomb=0,out=0,control=4;
    int8_t net=0;
    byte rank=0;
};
// Only the first three fields describe the observation. Targets are never
// passed to the encoder and no one else's hand is stored in the file.
struct Example {
    Public pub;
    Recent recent;
    byte hand[27]={};
    byte candidates[2]={};
    Label outcome[2];
    byte population=0;
};
static_assert(alignof(Example)==1);
}
