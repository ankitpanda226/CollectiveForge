#include "gpu.cuh"
#include "reference.hpp"
#include <nccl.h>
#include <chrono>
#include <iomanip>
#include <cstdlib>
#include "benchmark_options.hpp"
inline void nccl_check(ncclResult_t status,const char* call,const char* file,int line){
    if(status!=ncclSuccess) throw std::runtime_error(std::string(file)+":"+std::to_string(line)+
        " "+call+": "+ncclGetErrorString(status));
}
#define NCCL(call) nccl_check((call),#call,__FILE__,__LINE__)
int main(int argc,char** argv){try{
    const auto options=parse_options(std::vector<std::string>(argv+1,argv+argc));
    int ranks=options.ranks,count=options.elements,available=0;
    std::cerr<<"seed="<<options.seed<<" iterations="<<options.iterations<<" warmups="<<options.warmups<<" order="<<options.order
             <<" timing=host_wall_sync_each_iteration NCCL_DEBUG="<<(std::getenv("NCCL_DEBUG")?std::getenv("NCCL_DEBUG"):"unset")<<"\n";
    CUDA(cudaGetDeviceCount(&available));if(available<ranks){std::cerr<<"SKIP: need "<<ranks<<" visible GPUs; found "<<available<<"\n";return 77;}
    std::vector<int> devices(ranks);std::vector<ncclComm_t> comm(ranks);std::vector<cudaStream_t> streams(ranks);
    std::vector<float*> send(ranks,nullptr),recv(ranks,nullptr);Ranks input;
    for(int r=0;r<ranks;++r){devices[r]=r;CUDA(cudaSetDevice(r));print_device();
        input.push_back(random_values(count,options.seed+r));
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
    // Deliberately simple staging baseline: pageable D2H, CPU sum, H2D.
    // Wall-clock timing includes transfers, host arithmetic, and launch overhead.
    Ranks staging(ranks,std::vector<float>(count));std::vector<float> sum(count);
    auto staged=[&]{std::fill(sum.begin(),sum.end(),0);for(int r=0;r<ranks;++r){CUDA(cudaSetDevice(r));
        CUDA(cudaMemcpy(staging[r].data(),send[r],std::size_t(count)*sizeof(float),cudaMemcpyDeviceToHost));
        for(int i=0;i<count;++i)sum[i]+=staging[r][i];}
        for(int r=0;r<ranks;++r){CUDA(cudaSetDevice(r));CUDA(cudaMemcpy(recv[r],sum.data(),std::size_t(count)*sizeof(float),cudaMemcpyHostToDevice));}};
    std::cout<<std::setprecision(9)<<"backend,gpus,elements,payload_bytes,host_wall_ms,algorithm_gbps,bus_gbps,max_abs_error\n";
    for(int position=0;position<2;++position){
        int backend=(position+options.order-1)%2;
        for(int r=0;r<ranks;++r){CUDA(cudaSetDevice(r));CUDA(cudaMemsetAsync(recv[r],0xff,std::size_t(count)*sizeof(float),streams[r]));}sync();
        // Both backends complete on every device after each operation.
        auto run=[&]{if(backend==0)collective();else staged();sync();};
        for(int i=0;i<options.warmups;++i)run();
        float error=validate();auto start=std::chrono::steady_clock::now();
        for(int i=0;i<options.iterations;++i)run();
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/options.iterations;
        error=std::max(error,validate());
        double bw=std::size_t(count)*sizeof(float)/(ms*1e6);
        std::cout<<(backend==0?"nccl":"host_staged")<<","<<ranks<<","<<count<<","<<std::size_t(count)*sizeof(float)<<","<<ms<<","<<bw<<","<<(backend==0?bw*2*(ranks-1)/ranks:0)<<","<<error<<"\n";
    }
    for(int r=0;r<ranks;++r){CUDA(cudaSetDevice(r));NCCL(ncclCommDestroy(comm[r]));CUDA(cudaStreamDestroy(streams[r]));CUDA(cudaFree(send[r]));CUDA(cudaFree(recv[r]));}
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
