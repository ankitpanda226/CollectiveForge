#include "gpu.cuh"
#include "distributed.hpp"
#include <nccl.h>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <thread>
#include <unistd.h>

inline void nccl_distributed_check(ncclResult_t s){require(s==ncclSuccess,std::string("NCCL: ")+ncclGetErrorString(s));}
#define NCCL_DIST(call) nccl_distributed_check(call)
inline int environment_int(const char* name,int max){const char* value=std::getenv(name);require(value!=nullptr,std::string("missing Slurm environment: ")+name);
    std::string text(value);std::size_t end=0;int result=std::stoi(text,&end);require(end==text.size()&&result>=0&&result<=max,"invalid Slurm rank");return result;}
int main(int argc,char** argv){try{
    require(std::getenv("SLURM_JOB_ID")!=nullptr,"run distributed workload inside Slurm");
    const auto o=parse_distributed(std::vector<std::string>(argv+1,argv+argc));
    int rank=environment_int("SLURM_PROCID",7);
    int world=environment_int(std::getenv("SLURM_STEP_NUM_TASKS")?"SLURM_STEP_NUM_TASKS":"SLURM_NTASKS",8);
    require(world>=2&&rank<world,"invalid world/rank");int devices=0;CUDA(cudaGetDeviceCount(&devices));
    require(devices==1,"expected exactly one Slurm-bound visible GPU per rank");CUDA(cudaSetDevice(0));
    cudaDeviceProp prop{};CUDA(cudaGetDeviceProperties(&prop,0));char hostname[256]={0};require(gethostname(hostname,sizeof(hostname)-1)==0,"hostname failed");
    std::filesystem::create_directories(o.rendezvous);std::filesystem::create_directories(o.output);
    auto id_path=std::filesystem::path(o.rendezvous)/"nccl.id";ncclUniqueId id{};
    if(rank==0){
        require(!std::filesystem::exists(id_path),"rendezvous already used; allocate a unique trial directory");
        NCCL_DIST(ncclGetUniqueId(&id));auto temporary=id_path;temporary+=".tmp";
        {std::ofstream stream(temporary,std::ios::binary);require(bool(stream),"cannot write rendezvous");
            stream.write(reinterpret_cast<const char*>(&id),sizeof(id));require(bool(stream),"rendezvous write failed");}
        std::filesystem::permissions(temporary,std::filesystem::perms::owner_read|std::filesystem::perms::owner_write);
        std::filesystem::rename(temporary,id_path);
    }else{
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(90);
        while(!std::filesystem::exists(id_path)){
            require(std::chrono::steady_clock::now()<deadline,"rendezvous timeout");std::this_thread::sleep_for(std::chrono::milliseconds(100));}
        std::ifstream stream(id_path,std::ios::binary);stream.read(reinterpret_cast<char*>(&id),sizeof(id));
        require(stream.gcount()==sizeof(id),"invalid rendezvous ID");
    }
    std::vector<float> input(o.elements);for(int i=0;i<o.elements;++i)input[i]=distributed_input(i,rank,o.seed);
    const auto reference=distributed_reference(o.elements,world,o.seed);
    DeviceBuffer<float> send(o.elements),recv(o.elements);send.upload(input);
    cudaStream_t stream{};CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    ncclComm_t comm{};NCCL_DIST(ncclCommInitRank(&comm,world,id,rank));
    int version=0;NCCL_DIST(ncclGetVersion(&version));
    CUDA(cudaMemsetAsync(recv.data,0xff,std::size_t(o.elements)*sizeof(float),stream));CUDA(cudaStreamSynchronize(stream));
    auto run=[&](int count){NCCL_DIST(ncclAllReduce(send.data,recv.data,count,ncclFloat,ncclSum,comm,stream));CUDA(cudaStreamSynchronize(stream));};
    for(int i=0;i<o.warmups;++i)run(o.elements);
    float error=compare(recv.download(),reference);
    // Barrier after every rank has completed CPU validation; no validation skew
    // is charged to the first timed collective. No clock synchronization needed.
    run(1);
    auto begin=std::chrono::steady_clock::now();for(int i=0;i<o.iterations;++i)run(o.elements);
    double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count()/o.iterations;
    error=std::max(error,compare(recv.download(),reference));
    std::string uuid;const char* hex="0123456789abcdef";
    for(unsigned char c:prop.uuid.bytes){uuid+=hex[c>>4];uuid+=hex[c&15];}
    auto result=std::filesystem::path(o.output)/("rank-"+std::to_string(rank)+".json");auto temporary=result;temporary+=".tmp";
    {std::ofstream file(temporary);require(bool(file),"cannot write rank result");
        file<<std::setprecision(12)<<"{\"rank\":"<<rank<<",\"world\":"<<world<<",\"elements\":"<<o.elements<<",\"seed\":"<<o.seed
            <<",\"iterations\":"<<o.iterations<<",\"warmups\":"<<o.warmups<<",\"host\":"<<json_string(hostname)
            <<",\"device\":"<<json_string(prop.name)<<",\"uuid\":"<<json_string(uuid)<<",\"nccl_version\":"<<version
            <<",\"header_version\":"<<NCCL_VERSION_CODE<<",\"host_wall_ms\":"<<ms<<",\"max_abs_error\":"<<error<<"}\n";
        require(bool(file),"rank result write failed");}
    std::filesystem::rename(temporary,result);
    NCCL_DIST(ncclCommDestroy(comm));CUDA(cudaStreamDestroy(stream));
    std::cout<<"Passed distributed rank "<<rank<<" on "<<hostname<<"\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
