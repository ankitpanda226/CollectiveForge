#pragma once
#include "common.hpp"
using Ranks=std::vector<std::vector<float>>;
inline Ranks ring_allreduce(Ranks data){
    require(!data.empty(),"no ranks");int n=int(data.size());std::size_t count=data[0].size();
    for(const auto& rank:data)require(rank.size()==count,"rank count mismatch");
    std::size_t chunk=(count+n-1)/n,padded=chunk*n;
    for(auto& rank:data)rank.resize(padded,0);
    // Synchronous rounds model send/recv without overwriting in-flight data.
    for(int step=0;step<n-1;++step){auto previous=data;
        for(int rank=0;rank<n;++rank){int source=(rank+n-1)%n,recv=(rank-step-1+n)%n;
            for(std::size_t j=0;j<chunk;++j)data[rank][recv*chunk+j]+=previous[source][recv*chunk+j];}}
    for(int step=0;step<n-1;++step){auto previous=data;
        for(int rank=0;rank<n;++rank){int source=(rank+n-1)%n,recv=(rank-step+n)%n;
            for(std::size_t j=0;j<chunk;++j)data[rank][recv*chunk+j]=previous[source][recv*chunk+j];}}
    for(auto& rank:data)rank.resize(count);return data;
}
inline std::vector<float> sum_reference(const Ranks& data){
    require(!data.empty(),"no ranks");std::vector<float> out(data[0].size(),0);
    for(const auto& rank:data){require(rank.size()==out.size(),"rank count mismatch");for(std::size_t i=0;i<out.size();++i)out[i]+=rank[i];}return out;
}
