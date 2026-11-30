#include "gpu.cuh"
#include "reference.hpp"
#include "overlap.hpp"
#include <nccl.h>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <utility>

inline void nccl_overlap_check(ncclResult_t s){require(s==ncclSuccess,std::string("NCCL: ")+ncclGetErrorString(s));}
#define NCCL_OVERLAP(call) nccl_overlap_check(call)

// Independent synthetic FP32 arithmetic, not a GEMM or a training workload.
__global__ void independent_compute(const float* input,float* output,int count,int rounds){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count){float x=input[i];
        for(int j=0;j<rounds;++j)x=__fmaf_rn(x,0.999f,0.0001f);
        output[i]=x;
    }
}
#ifdef COLLECTIVEFORGE_TRACE_LIBRARY
extern "C" int collectiveforge_overlap_run(int argc,char** argv){try{
#else
int main(int argc,char** argv){try{
#endif
    const auto o=parse_overlap(std::vector<std::string>(argv+1,argv+argc));
    int available=0;CUDA(cudaGetDeviceCount(&available));
    require(available>=o.ranks,"not enough visible GPUs; overlap validation must not skip");
    const int ranks=o.ranks;
    std::vector<int> devices(ranks);std::vector<ncclComm_t> comm(ranks);
    std::vector<cudaStream_t> communication(ranks),compute(ranks);
    std::vector<cudaEvent_t> comm_done(ranks);
    std::vector<float*> send(ranks),recv(ranks),work_input(ranks),work_output(ranks);
    Ranks inputs;std::vector<std::vector<float>> work_reference;
    std::cerr<<"experiment=independent_fp32_fma timing=host_wall_sync_both_streams_each_iteration"
        <<" seed="<<o.seed<<" iterations="<<o.iterations<<" warmups="<<o.warmups<<" order="<<o.order
        <<" stream_flags=nonblocking NCCL_DEBUG="<<(std::getenv("NCCL_DEBUG")?std::getenv("NCCL_DEBUG"):"unset")<<"\n";
    for(int r=0;r<ranks;++r){
        devices[r]=r;CUDA(cudaSetDevice(r));print_device();
        CUDA(cudaStreamCreateWithFlags(&communication[r],cudaStreamNonBlocking));
        CUDA(cudaStreamCreateWithFlags(&compute[r],cudaStreamNonBlocking));
        CUDA(cudaEventCreateWithFlags(&comm_done[r],cudaEventDisableTiming));
        CUDA(cudaMalloc(reinterpret_cast<void**>(&send[r]),std::size_t(o.elements)*sizeof(float)));
        CUDA(cudaMalloc(reinterpret_cast<void**>(&recv[r]),std::size_t(o.elements)*sizeof(float)));
        CUDA(cudaMalloc(reinterpret_cast<void**>(&work_input[r]),std::size_t(o.compute_elements)*sizeof(float)));
        CUDA(cudaMalloc(reinterpret_cast<void**>(&work_output[r]),std::size_t(o.compute_elements)*sizeof(float)));
        inputs.push_back(random_values(o.elements,o.seed+r));
        work_reference.push_back(compute_reference(o.compute_elements,o.rounds,o.seed,r));
        std::vector<float> initial(o.compute_elements);
        for(int i=0;i<o.compute_elements;++i)initial[i]=compute_input(i,o.seed,r);
        CUDA(cudaMemcpy(send[r],inputs[r].data(),std::size_t(o.elements)*sizeof(float),cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(work_input[r],initial.data(),std::size_t(o.compute_elements)*sizeof(float),cudaMemcpyHostToDevice));
        // Initialization must finish before either nonblocking stream consumes it.
        CUDA(cudaDeviceSynchronize());
        for(int other=0;other<ranks;++other){int access=0;CUDA(cudaDeviceCanAccessPeer(&access,r,other));
            std::cerr<<"peer,"<<r<<","<<other<<","<<access<<"\n";}
    }
    int version=0;NCCL_OVERLAP(ncclGetVersion(&version));
    std::cerr<<"nccl_runtime_version="<<version<<" header_version="<<NCCL_VERSION_CODE<<"\n";
    NCCL_OVERLAP(ncclCommInitAll(comm.data(),ranks,devices.data()));
    auto sync=[&]{for(int r=0;r<ranks;++r){CUDA(cudaSetDevice(r));
        CUDA(cudaStreamSynchronize(communication[r]));CUDA(cudaStreamSynchronize(compute[r]));}};
    auto collective=[&]{NCCL_OVERLAP(ncclGroupStart());for(int r=0;r<ranks;++r){CUDA(cudaSetDevice(r));
        NCCL_OVERLAP(ncclAllReduce(send[r],recv[r],o.elements,ncclFloat,ncclSum,comm[r],communication[r]));}
        NCCL_OVERLAP(ncclGroupEnd());};
    const auto reference=sum_reference(inputs);
    const char* names[]={"comm_only","compute_only","serial","concurrent"};
    std::cout<<std::setprecision(10)<<"path,gpus,elements,payload_bytes,compute_elements,rounds,host_wall_ms,comm_max_abs_error,compute_max_abs_error\n";
    for(int position=0;position<4;++position){
        int mode=(position+o.order-1)%4;
        if(o.path!="all" && o.path!=names[mode])continue;
        bool do_comm=mode!=1,do_compute=mode!=0;
        for(int r=0;r<ranks;++r){CUDA(cudaSetDevice(r));
            CUDA(cudaMemsetAsync(recv[r],0xff,std::size_t(o.elements)*sizeof(float),communication[r]));
            CUDA(cudaMemsetAsync(work_output[r],0xff,std::size_t(o.compute_elements)*sizeof(float),compute[r]));}
        sync();
        auto run=[&]{
            if(do_comm){
                collective();
                // Record only after GroupEnd has submitted NCCL to its streams.
                for(int r=0;r<ranks;++r){CUDA(cudaSetDevice(r));CUDA(cudaEventRecord(comm_done[r],communication[r]));}
            }
            for(int r=0;r<ranks;++r){CUDA(cudaSetDevice(r));
                // Per-device serialization control, with no intermediate host wait.
                if(mode==2)CUDA(cudaStreamWaitEvent(compute[r],comm_done[r],0));
                if(do_compute){independent_compute<<<(o.compute_elements+255)/256,256,0,compute[r]>>>(
                    work_input[r],work_output[r],o.compute_elements,o.rounds);CUDA(cudaGetLastError());}
            }
            sync(); // Complete both streams on all ranks, even for isolated controls.
        };
        auto validate=[&]{float comm_error=0,compute_error=0;
            for(int r=0;r<ranks;++r){CUDA(cudaSetDevice(r));
                if(do_comm){std::vector<float> got(o.elements);CUDA(cudaMemcpy(got.data(),recv[r],got.size()*sizeof(float),cudaMemcpyDeviceToHost));
                    comm_error=std::max(comm_error,compare(got,reference));}
                if(do_compute){std::vector<float> got(o.compute_elements);CUDA(cudaMemcpy(got.data(),work_output[r],got.size()*sizeof(float),cudaMemcpyDeviceToHost));
                    compute_error=std::max(compute_error,compare(got,work_reference[r],2e-6f,2e-5f));}
            }
            return std::pair<float,float>(comm_error,compute_error);
        };
        for(int i=0;i<o.warmups;++i)run();
        auto errors=validate();auto start=std::chrono::steady_clock::now();
        for(int i=0;i<o.iterations;++i)run();
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/o.iterations;
        const auto after=validate();errors.first=std::max(errors.first,after.first);errors.second=std::max(errors.second,after.second);
        std::cout<<names[mode]<<","<<ranks<<","<<o.elements<<","<<std::size_t(o.elements)*sizeof(float)<<","<<o.compute_elements<<","<<o.rounds
            <<","<<ms<<",";
        if(do_comm)std::cout<<errors.first;std::cout<<",";
        if(do_compute)std::cout<<errors.second;std::cout<<"\n";
    }
    for(int r=0;r<ranks;++r){CUDA(cudaSetDevice(r));NCCL_OVERLAP(ncclCommDestroy(comm[r]));
        CUDA(cudaEventDestroy(comm_done[r]));CUDA(cudaStreamDestroy(communication[r]));CUDA(cudaStreamDestroy(compute[r]));
        CUDA(cudaFree(send[r]));CUDA(cudaFree(recv[r]));CUDA(cudaFree(work_input[r]));CUDA(cudaFree(work_output[r]));}
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
