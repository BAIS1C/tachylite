// PhaseAttn v3 synthetic test for Windows Vulkan. Codex Desktop GPT-6 (gpt-6).
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <vulkan/vulkan.h>
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-vulkan.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
using Floats = std::vector<float>;
using Bytes = std::vector<uint8_t>;
constexpr int D = 128, Rows = 128, Queries = 3;
#ifdef PROBE_STOCK
constexpr auto build_name="stock";
#else
constexpr auto build_name="patched";
constexpr auto q3 = GGML_TYPE_PHASE_Q3, q2 = GGML_TYPE_PHASE_Q2, e8 = GGML_TYPE_PHASE_E8;
#endif
constexpr auto f16=GGML_TYPE_F16,q4=GGML_TYPE_Q4_0;
static LONG WINAPI crash(EXCEPTION_POINTERS *info) {
    auto p=info->ExceptionRecord;
    HMODULE module{};
    char path[MAX_PATH]{};
    const auto flags=GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    if(GetModuleHandleExA(flags,reinterpret_cast<LPCSTR>(p->ExceptionAddress),&module))
        GetModuleFileNameA(module,path,MAX_PATH);
    const char *slash=std::strrchr(path,'\\');
    std::fprintf(stderr,"FAULT code=0x%08lx module=%s rva=0x%llx thread=%lu\n",p->ExceptionCode,
        slash?slash+1:path,module?uint64_t(p->ExceptionAddress)-uint64_t(module):0ULL,GetCurrentThreadId());
    std::fflush(stderr);
    return EXCEPTION_CONTINUE_SEARCH;
}
static void check(bool value, const std::string &why) {
    if (!value) throw std::runtime_error(why);
}

// Match a physical adapter before GGML creates its own instance. No ggml registry,
// scheduler, CPU fallback or reliance on the desktop's preferred GPU.
static std::string select_device(const char *wanted) {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "Phase Probe";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo args{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    args.pApplicationInfo = &app;
    VkInstance inst{};
    check(vkCreateInstance(&args, nullptr, &inst)==VK_SUCCESS, "Vulkan 1.2 instance unavailable");
    uint32_t count = 0;
    check(vkEnumeratePhysicalDevices(inst, &count, nullptr)==VK_SUCCESS && count>0, "no physical devices");
    std::vector<VkPhysicalDevice> devices(count);
    check(vkEnumeratePhysicalDevices(inst, &count, devices.data())==VK_SUCCESS, "device enumeration failed");
    int chosen = -1;
    std::string name;
    for (uint32_t i=0; i<count; ++i) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(devices[i], &props);
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        VkPhysicalDevice16BitStorageFeatures storage{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
        features.pNext = &storage;
        vkGetPhysicalDeviceFeatures2(devices[i], &features);
        char id[32], vendor[16];
        std::snprintf(id, sizeof(id), "%04x:%04x", props.vendorID, props.deviceID);
        std::snprintf(vendor, sizeof(vendor), "%04x", props.vendorID);
        std::printf("adapter index=%u pci=%s api=%u.%u driver=%u storage16=%d name=\"%s\"\n", i, id,
            VK_API_VERSION_MAJOR(props.apiVersion), VK_API_VERSION_MINOR(props.apiVersion),
            props.driverVersion, int(storage.storageBuffer16BitAccess), props.deviceName);
        if (wanted && (!_stricmp(id,wanted) || !_stricmp(vendor,wanted))) {
            check(chosen==-1, "ambiguous vendor or device, specify a unique PCI ID");
            check(props.deviceType==VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
                  props.deviceType==VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, "not a physical GPU");
            check(storage.storageBuffer16BitAccess!=0, "missing 16-bit storage");
            chosen = int(i);
            name = props.deviceName;
        }
    }
    vkDestroyInstance(inst, nullptr);
    if (!wanted) return {};
    check(chosen>=0, "requested physical GPU is absent");
    check(_putenv_s("GGML_VK_VISIBLE_DEVICES",std::to_string(chosen).c_str())==0,"cannot pin adapter");
    check(ggml_backend_vk_reg() && ggml_backend_vk_get_device_count()==1,"expected exactly one visible GPU");
    char visible[512]{};
    ggml_backend_vk_get_device_description(0,visible,sizeof(visible));
    check(name==visible,"device enumeration changed, refusing to proceed");
    std::printf("selected requested=%s physical=%d visible=0 name=\"%s\"\n",wanted,chosen,visible);
    return name;
}

static Floats data(int rows, uint32_t seed) {
    Floats a(rows*D);
    for (float &x : a) {
        seed=1664525u*seed + 1013904223u;
        x=float(int(seed>>20)-2048)/1024.f;
    }
    return a;
}
static Bytes pack(ggml_type t,const Floats &x) {
    Bytes b(ggml_row_size(t,D)*Rows);
    if(t==f16) {
        std::vector<ggml_fp16_t> tmp(x.size());
        ggml_fp32_to_fp16_row(x.data(),tmp.data(),int64_t(tmp.size()));
        std::memcpy(b.data(),tmp.data(),b.size());
        return b;
    }
    check(ggml_quantize_chunk(t,x.data(),b.data(),0,Rows,D,nullptr)==b.size(),"CPU pack failed");
    return b;
}
static Floats unpack(ggml_type t,const Bytes &b) {
    Floats y(D*Rows);
    check(b.size()==ggml_row_size(t,D)*Rows,"payload length");
    if(t==f16) {
        std::vector<ggml_fp16_t> tmp(y.size());
        std::memcpy(tmp.data(),b.data(),b.size());
        ggml_fp16_to_fp32_row(tmp.data(),y.data(),int64_t(tmp.size()));
        return y;
    }
    ggml_get_type_traits(t)->to_float(b.data(),y.data(),int64_t(y.size()));
    return y;
}
static void compare(const char *what,const Floats &actual,const Floats &ref,double abs_limit,double rel_limit) {
    check(actual.size()==ref.size(),"element count");
    double worst=0, err=0, norm=0;
    for (size_t i=0;i<ref.size();++i) {
        double d=double(actual[i])-ref[i];
        check(std::isfinite(d),"nonfinite result");
        worst=std::max(worst,std::abs(d));
        err+=d*d;
        norm+=double(ref[i])*ref[i];
    }
    const double relative=std::sqrt(err/norm);
    std::printf("compare op=%s n=%zu max_abs=%.8g rel_l2=%.8g max_abs_limit=%g rel_l2_limit=%g\n",
        what,ref.size(),worst,relative,abs_limit,rel_limit);
    check(worst<=abs_limit && relative<=rel_limit,std::string(what)+" tolerance exceeded");
}
static void packed_compare(const char *what,ggml_type t,const Bytes &got,const Bytes &ref) {
    check(got.size()==ref.size(),"packed size");
    if(t==f16) {
        check(got==ref,"expected exact dyadic F16");
        std::printf("packed op=%s bytes=%zu f16_equal=1\n",what,got.size());
        return;
    }
    size_t codes=0, scale_diffs=0;
    int worst=0;
    for (size_t i=0;i<ref.size();i+=ggml_type_size(t)) {
        int a=got[i]+256*got[i+1], b=ref[i]+256*ref[i+1];
        scale_diffs+=a!=b;
        worst=std::max(worst,std::abs(a-b));
        for(size_t j=2;j<ggml_type_size(t);++j) codes+=got[i+j]!=ref[i+j];
    }
    std::printf("packed op=%s bytes=%zu code_byte_mismatches=%zu scale_differences=%zu max_scale_ulp=%d\n",
        what,got.size(),codes,scale_diffs,worst);
    check(codes==0 && worst<=1,"quantized payload mismatch");
}
struct Graph {
    ggml_context *ctx=ggml_init({1024*1024,nullptr,true});
    ggml_cgraph *graph=ggml_new_graph_custom(ctx,64,false);
    ggml_backend_buffer_t buf=nullptr;
    ~Graph() { std::printf("stage=free\n"); if(buf) ggml_backend_buffer_free(buf); ggml_free(ctx); }
    void allocate(ggml_backend_t be,ggml_tensor *out) {
        ggml_set_output(out);
        ggml_build_forward_expand(graph,out);
        check(ggml_graph_n_nodes(graph)==1,"one operator per submission");
        std::printf("stage=allocate op=%s output=%s\n",ggml_op_name(out->op),ggml_type_name(out->type));
        for (int i=0;i<ggml_graph_n_nodes(graph);++i) {
            auto node=ggml_graph_node(graph,i);
            check(ggml_backend_supports_op(be,node),std::string("unsupported ")+ggml_op_name(node->op));
        }
        const auto size=ggml_backend_alloc_ctx_tensors_from_buft_size(ctx,ggml_backend_get_default_buffer_type(be));
        check(size>0 && size<=1024*1024,"tensor allocation exceeds limit");
        buf=ggml_backend_alloc_ctx_tensors_from_buft(ctx,ggml_backend_get_default_buffer_type(be));
        check(buf!=nullptr,"allocation failed");
        std::printf("graph nodes=%d tensor_bytes=%zu\n",ggml_graph_n_nodes(graph),ggml_backend_buffer_get_size(buf));
        std::printf("stage=initialize\n");
        ggml_backend_buffer_clear(buf,0);
        // A nonzero sentinel distinguishes a skipped write from a shader writing zeros.
        Bytes sentinel(ggml_nbytes(out),0x5a);
        ggml_backend_tensor_set(out,sentinel.data(),0,sentinel.size());
        Bytes before(sentinel.size());
        ggml_backend_tensor_get(out,before.data(),0,before.size());
        check(before==sentinel,"sentinel upload failed");
    }
    void run(ggml_backend_t be) {
        std::printf("stage=submit thread=%lu\n",GetCurrentThreadId());
        check(ggml_backend_graph_compute_async(be,graph)==GGML_STATUS_SUCCESS,"graph compute failed");
        std::printf("stage=fence\n");
        ggml_backend_synchronize(be);
        std::printf("stage=readback\n");
    }
};
template<class T> static void upload(ggml_tensor *t,const std::vector<T> &x) {
    check(ggml_nbytes(t)==x.size()*sizeof(T),"upload length");
    std::printf("stage=upload type=%s bytes=%zu\n",ggml_type_name(t->type),ggml_nbytes(t));
    ggml_backend_tensor_set(t,x.data(),0,ggml_nbytes(t));
    Bytes back(ggml_nbytes(t));
    ggml_backend_tensor_get(t,back.data(),0,back.size());
    check(!std::memcmp(x.data(),back.data(),back.size()),"input payload changed before execution");
}
template<class T> static std::vector<T> read(ggml_tensor *t) {
    std::vector<T> x(ggml_nbytes(t)/sizeof(T));
    ggml_backend_tensor_get(t,x.data(),0,ggml_nbytes(t));
    auto bytes=reinterpret_cast<const uint8_t *>(x.data());
    auto end=bytes+ggml_nbytes(t);
    std::printf("result bytes=%zu zeros=%zu sentinel=%zu\n",ggml_nbytes(t),
        size_t(std::count(bytes,end,0)),size_t(std::count(bytes,end,0x5a)));
    check(!std::all_of(bytes,end,[](auto v){return v==0x5a;}),"output sentinel untouched");
    return x;
}
static void rows(ggml_backend_t be,bool gpu,ggml_type t,const std::string &op) {
    std::printf("begin type=%s\n",ggml_type_name(t));
    auto x=data(Rows,1579+int(t));
    // Q4 extrema and integer lattice remove ambiguous rounding ties.
    if(t==q4) for(size_t i=0;i<x.size();++i)
        x[i]=(i%32==0)?-2.f:float(int(x[i]*3.5f))*.25f;
    auto expected=pack(t,x);
    std::vector<int32_t> perm(Rows);
    Bytes scattered(expected.size());
    const size_t stride=ggml_row_size(t,D);
    for(int i=0;i<Rows;++i) {
        perm[i]=(i*5+17)%Rows;
        std::memcpy(scattered.data()+perm[i]*stride,expected.data()+i*stride,stride);
    }
    if(op=="all" || op=="rows" || op=="encode") {
        Graph g;
        auto a=ggml_new_tensor_2d(g.ctx,GGML_TYPE_F32,D,Rows);
        ggml_set_input(a);
        auto dst=ggml_cast(g.ctx,a,t);
        g.allocate(be,dst); upload(a,x); g.run(be);
        packed_compare("cast",t,read<uint8_t>(dst),expected);
    }
    if(op=="all" || op=="rows" || op=="decode") {
        Graph g;
        auto a=ggml_new_tensor_2d(g.ctx,t,D,Rows);
        ggml_set_input(a);
        auto dst=ggml_cast(g.ctx,a,GGML_TYPE_F32);
        g.allocate(be,dst); upload(a,expected); g.run(be);
        compare("cast_f32",read<float>(dst),unpack(t,expected),0.004,0.0015);
    }
    if(op=="all" || op=="rows" || op=="scatter") {
        Graph g;
        auto a=ggml_new_tensor_2d(g.ctx,GGML_TYPE_F32,D,Rows);
        auto idx=ggml_new_tensor_1d(g.ctx,GGML_TYPE_I32,Rows);
        auto dest=ggml_new_tensor_2d(g.ctx,t,D,Rows);
        ggml_set_input(a); ggml_set_input(idx); ggml_set_input(dest);
        auto written=ggml_set_rows(g.ctx,dest,a,idx);
        g.allocate(be,written); upload(a,x); upload(idx,perm); g.run(be);
        packed_compare("set_rows",t,read<uint8_t>(dest),scattered);
    }
    if(op=="all" || op=="rows" || op=="gather") {
        Graph g;
        auto a=ggml_new_tensor_2d(g.ctx,t,D,Rows);
        auto idx=ggml_new_tensor_1d(g.ctx,GGML_TYPE_I32,Rows);
        ggml_set_input(a); ggml_set_input(idx);
        // Upstream CPU GET_ROWS has no Phase cases, so its Phase control uses a cast.
        bool gather=gpu || t==f16 || t==q4;
        auto dst=gather?ggml_get_rows(g.ctx,a,idx):ggml_cast(g.ctx,a,GGML_TYPE_F32);
        g.allocate(be,dst); upload(a,scattered); upload(idx,perm); g.run(be);
        compare(gather?"get_rows":"cpu_scatter_decode",read<float>(dst),unpack(t,gather?expected:scattered),0.006,0.002);
    }
    std::printf("pass type=%s\n",ggml_type_name(t));
}
static void attention(ggml_backend_t be,bool gpu,ggml_type kt,ggml_type vt) {
    std::printf("begin attention K=%s V=%s source=%s\n",ggml_type_name(kt),ggml_type_name(vt),gpu?"quantized":"CPU unpacked F32");
    auto q=data(Queries,73);
    auto kb=pack(kt,data(Rows,314));
    auto vb=pack(vt,data(Rows,615));
    auto k=unpack(kt,kb),v=unpack(vt,vb);
    Floats expected(Queries*D);
    const float scale=1.f/std::sqrt(float(D));
    for(int b=0;b<Queries;++b) {
        std::vector<double> scores(Rows,0);
        for(int r=0;r<Rows;++r) {
            for(int j=0;j<D;++j) scores[r]+=double(q[b*D+j])*k[r*D+j];
            scores[r]*=scale;
        }
        const double maximum=*std::max_element(scores.begin(),scores.end());
        double sum=0;
        for(double &s:scores) { s=std::exp(s-maximum); sum+=s; }
        for(int j=0;j<D;++j) {
            double weighted=0;
            for(int r=0;r<Rows;++r) weighted+=scores[r]*v[r*D+j];
            expected[b*D+j]=float(weighted/sum);
        }
    }
    Graph g;
    auto qt=ggml_new_tensor_2d(g.ctx,GGML_TYPE_F32,D,Queries);
    auto keys=ggml_new_tensor_2d(g.ctx,gpu?kt:GGML_TYPE_F32,D,Rows);
    auto values=ggml_new_tensor_2d(g.ctx,gpu?vt:GGML_TYPE_F32,D,Rows);
    auto out=ggml_flash_attn_ext(g.ctx,qt,keys,values,nullptr,scale,0,0);
    ggml_set_input(qt); ggml_set_input(keys); ggml_set_input(values);
    g.allocate(be,out); upload(qt,q);
    if(gpu) { upload(keys,kb); upload(values,vb); }
    else { upload(keys,k); upload(values,v); }
    g.run(be);
    compare("flash_attn_ext",read<float>(out),expected,gpu?0.01:0.0001,gpu?0.01:0.0001);
    std::printf("pass attention K=%s V=%s\n",ggml_type_name(kt),ggml_type_name(vt));
}
int main(int argc,char **argv) try {
    SetUnhandledExceptionFilter(crash);
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    std::setvbuf(stdout,nullptr,_IONBF,0);
    std::printf("Codex Desktop GPT-6 (gpt-6) PhaseAttn v3 synthetic D=%d KV=%d Q=%d\n",D,Rows,Queries);
    std::printf("probe=2 build=%s main_thread=%lu\n",build_name,GetCurrentThreadId());
    for(const auto s:{"GGML_VK_DISABLE_COOPMAT2","GGML_VK_DISABLE_COOPMAT","GGML_VK_DISABLE_F16","GGML_VK_DISABLE_ASYNC",
                      "GGML_VK_DISABLE_FUSION","GGML_VK_DISABLE_DESCRIPTOR_REUSE","GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"})
        if(std::getenv(s)) std::printf("env %s SET\n",s);
    while (argc>1 && argv[argc-1][0]=='\0') --argc;
    if(argc==2 && std::string(argv[1])=="--list") { select_device(nullptr); return 0; }
    bool gpu=argc>=3 && std::string(argv[1])=="--device";
    check((gpu && argc<=5) || (argc>=2 && argc<=4 && std::string(argv[1])=="--cpu"),
        "usage: phase-probe2 --list | --cpu | --device VVVV[:DDDD] [controls|phase|all|fp16|q4|q3|q2|e8] [all|rows|encode|decode|scatter|gather|attn]");
    const int first=gpu?3:2;
    const std::string filter=argc>first?argv[first]:"controls";
    const std::string op=argc>first+1?argv[first+1]:"all";
    check(op=="all" || op=="rows" || op=="encode" || op=="decode" || op=="scatter" || op=="gather" || op=="attn","invalid op");
    std::vector<ggml_type> formats;
    if(filter=="controls" || filter=="all" || filter=="fp16") formats.push_back(f16);
    if(filter=="controls" || filter=="all" || filter=="q4") formats.push_back(q4);
#ifndef PROBE_STOCK
    if(filter=="phase" || filter=="all" || filter=="q3") formats.push_back(q3);
    if(filter=="phase" || filter=="all" || filter=="q2") formats.push_back(q2);
    if((filter=="phase" || filter=="all" || filter=="e8") && op!="attn") formats.push_back(e8);
#endif
    check(!formats.empty(),"format unavailable for this build or operation");
    if(gpu) select_device(argv[2]);
    std::unique_ptr<ggml_backend,decltype(&ggml_backend_free)> backend(
        gpu?ggml_backend_vk_init(0):ggml_backend_cpu_init(),ggml_backend_free);
    auto be=backend.get();
    check(be && (!gpu || ggml_backend_is_vk(be)),"incorrect backend");
    if(!gpu) ggml_backend_cpu_set_n_threads(be,1);
    std::printf("compute backend=%s filter=%s\n",ggml_backend_name(be),filter.c_str());
    std::printf("op=%s\n",op.c_str());
    for(auto t:formats) {
        if(op!="attn") rows(be,gpu,t,op);
        if(op=="all" || op=="attn") {
            if(t==f16 || t==q4) attention(be,gpu,t,t);
#ifndef PROBE_STOCK
            else if(t==q3 || t==q2) attention(be,gpu,t,e8);
#endif
        }
    }
    backend.reset();
    if(!gpu) check(!GetModuleHandleW(L"vulkan-1.dll") && !GetModuleHandleW(L"ggml-vulkan.dll"),"unexpected Vulkan module");
    std::printf("PASS backend=%s filter=%s op=%s build=%s\n",gpu?"Vulkan":"CPU",filter.c_str(),op.c_str(),build_name);
    return 0;
} catch(const std::exception &e) {
    std::fprintf(stderr,"FAIL %s\n",e.what());
    return 1;
}
