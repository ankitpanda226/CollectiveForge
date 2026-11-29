#include "gpu.cuh"
#include "reference.hpp"
#include <nccl.h>
#include <chrono>
inline void nccl_check(ncclResult_t status,const char* call,const char* file,int line){
    if(status!=ncclSuccess) throw std::runtime_error(std::string(file)+":"+std::to_string(line)+
        " "+call+": "+ncclGetErrorString(status));
}
#define NCCL(call) nccl_check((call),#call,__FILE__,__LINE__)
int main(int argc,char** argv){try{
    require(argc==1||argc==3,"usage: collectiveforge [GPUS ELEMENTS]");
    int ranks=argc==3?positive(argv[1],16):2,count=argc==3?positive(argv[2],16777216):262147,available=0;
    CUDA(cudaGetDeviceCount(&available));if(available<ranks){std::cerr<<"SKIP: need "<<ranks<<" visible GPUs; found "<<available<<"\n";return 77;}
    std::vector<int> devices(ranks);std::vector<ncclComm_t> comm(ranks);std::vector<cudaStream_t> streams(ranks);
    std::vector<float*> send(ranks,nullptr),recv(ranks,nullptr);Ranks input;
    for(int r=0;r<ranks;++r){devices[r]=r;CUDA(cudaSetDevice(r));print_device();
        input.push_back(random_values(count,200+r));
        CUDA(cudaMalloc(reinterpret_cast<void**>(&send[r]),std::size_t(count)*sizeof(float)));
        CUDA(cudaMalloc(reinterpret_cast<void**>(&recv[r]),std::size_t(count)*sizeof(float)));
        CUDA(cudaStreamCreate(&streams[r]));CUDA(cudaMemcpy(send[r],input[r].data(),std::size_t(count)*sizeof(float),cudaMemcpyHostToDevice));
        for(int other=0;other<ranks;++other){int access=0;CUDA(cudaDeviceCanAccessPeer(&access,r,other));std::cerr<<"peer,"<<r<<","<<other<<","<<access<<"\n";}
    }
    int nccl_version=0;NCCL(ncclGetVersion(&nccl_version));
    std::cerr<<"nccl_runtime_version="<<nccl_version<<" header_version="<<NCCL_VERSION_CODE<<"\n";
    std::cerr<<"initializing NCCL communicator for "<<ranks<<" visible devices\n";
    NCCL(ncclCommInitAll(comm.data(),ranks,devices.data()));
    auto sync=[&]{for(int r=0;r<ranks;++r){CUDA(cudaSetDevice(r));CUDA(cudaStreamSynchronize(streams[r]));}};
    auto collective=[&]{NCCL(ncclGroupStart());for(int r=0;r<ranks;++r){CUDA(cudaSetDevice(r));
        NCCL(ncclAllReduce(send[r],recv[r],count,ncclFloat,ncclSum,comm[r],streams[r]));}NCCL(ncclGroupEnd());};
    auto ref=sum_reference(input);std::vector<float> got(count);
    auto validate=[&]{float error=0;for(int r=0;r<ranks;++r){CUDA(cudaSetDevice(r));CUDA(cudaMemcpy(got.data(),recv[r],std::size_t(count)*sizeof(float),cudaMemcpyDeviceToHost));error=std::max(error,compare(got,ref));}return error;};
    for(int i=0;i<5;++i)collective();sync();float error=validate();
    auto start=std::chrono::steady_clock::now();for(int i=0;i<20;++i)collective();sync();
    double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/20;
    std::cout<<"backend,gpus,elements,host_wall_ms,algorithm_gbps,bus_gbps,max_abs_error\n";
    double bw=count*sizeof(float)/(ms*1e6);std::cout<<"nccl,"<<ranks<<","<<count<<","<<ms<<","<<bw<<","<<bw*2*(ranks-1)/ranks<<","<<error<<"\n";
    // Deliberately simple staging baseline: pageable D2H, CPU sum, H2D.
    // Wall-clock timing includes transfers, host arithmetic, and launch overhead.
    Ranks staging(ranks,std::vector<float>(count));std::vector<float> sum(count);
    auto staged=[&]{std::fill(sum.begin(),sum.end(),0);for(int r=0;r<ranks;++r){CUDA(cudaSetDevice(r));
        CUDA(cudaMemcpy(staging[r].data(),send[r],std::size_t(count)*sizeof(float),cudaMemcpyDeviceToHost));
        for(int i=0;i<count;++i)sum[i]+=staging[r][i];}
        for(int r=0;r<ranks;++r){CUDA(cudaSetDevice(r));CUDA(cudaMemcpy(recv[r],sum.data(),std::size_t(count)*sizeof(float),cudaMemcpyHostToDevice));}};
    staged();error=validate();start=std::chrono::steady_clock::now();for(int i=0;i<5;++i)staged();
    ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/5;
    std::cout<<"host_staged,"<<ranks<<","<<count<<","<<ms<<","<<count*sizeof(float)/(ms*1e6)<<",0,"<<error<<"\n";
    for(int r=0;r<ranks;++r){CUDA(cudaSetDevice(r));NCCL(ncclCommDestroy(comm[r]));CUDA(cudaStreamDestroy(streams[r]));CUDA(cudaFree(send[r]));CUDA(cudaFree(recv[r]));}
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
