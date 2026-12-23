// Trident thin C-ABI shim for NVIDIA TensorRT (supports TRT 8.5+ / 10.x enqueueV3)
// Compiled into libtrident_trt_shim.so inside the TRT runtime container so the
// Rust `trident` binary stays 100% free of compile-time CUDA/TensorRT dependencies.

#include "trident_trt_shim.h"

#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace {

thread_local std::string g_last_error;

void set_last_error(const std::string& msg) {
    g_last_error = msg;
}

int32_t check_cuda(cudaError_t err, const char* op) {
    if (err == cudaSuccess) {
        return 0;
    }
    std::ostringstream oss;
    oss << "CUDA " << op << " failed (code=" << static_cast<int>(err)
        << "): " << cudaGetErrorString(err);
    set_last_error(oss.str());
    return static_cast<int32_t>(err);
}

class ShimLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kERROR) {
            set_last_error(msg ? std::string("TensorRT: ") + msg : "TensorRT error");
            std::fprintf(stderr, "[trident-trt][ERROR] %s\n", msg ? msg : "");
        } else if (severity == Severity::kWARNING) {
            std::fprintf(stderr, "[trident-trt][WARN] %s\n", msg ? msg : "");
        }
    }
};

ShimLogger& global_logger() {
    static ShimLogger logger;
    return logger;
}

void ensure_plugins_initialized() {
    static std::once_flag once;
    std::call_once(once, []() {
        initLibNvInferPlugins(&global_logger(), "");
    });
}

TrtDataType to_shim_dtype(nvinfer1::DataType dt) {
    switch (dt) {
        case nvinfer1::DataType::kFLOAT:
            return TRT_DTYPE_FP32;
        case nvinfer1::DataType::kHALF:
            return TRT_DTYPE_FP16;
        case nvinfer1::DataType::kINT8:
            return TRT_DTYPE_INT8;
        case nvinfer1::DataType::kINT32:
            return TRT_DTYPE_INT32;
        case nvinfer1::DataType::kBOOL:
            return TRT_DTYPE_BOOL;
        case nvinfer1::DataType::kUINT8:
            return TRT_DTYPE_UINT8;
#if NV_TENSORRT_MAJOR >= 10 || (NV_TENSORRT_MAJOR == 8 && NV_TENSORRT_MINOR >= 6)
        case nvinfer1::DataType::kINT64:
            return TRT_DTYPE_INT64;
#endif
        default:
            return TRT_DTYPE_UNKNOWN;
    }
}

size_t dtype_byte_size(TrtDataType dt) {
    switch (dt) {
        case TRT_DTYPE_BOOL:
        case TRT_DTYPE_INT8:
        case TRT_DTYPE_UINT8:
            return 1;
        case TRT_DTYPE_FP16:
        case TRT_DTYPE_INT16:
            return 2;
        case TRT_DTYPE_FP32:
        case TRT_DTYPE_INT32:
            return 4;
        case TRT_DTYPE_FP64:
        case TRT_DTYPE_INT64:
            return 8;
        default:
            return 0;
    }
}

bool compute_byte_size(const int64_t* dims, int32_t nb_dims, TrtDataType dt, uint64_t* out_bytes) {
    size_t elem_size = dtype_byte_size(dt);
    if (elem_size == 0 || nb_dims < 0 || nb_dims > TRIDENT_TRT_MAX_DIMS) {
        return false;
    }
    uint64_t elems = 1;
    for (int32_t i = 0; i < nb_dims; ++i) {
        if (dims[i] < 0) {
            return false;
        }
        uint64_t d = static_cast<uint64_t>(dims[i]);
        if (d > 0 && elems > UINT64_MAX / d) {
            return false;
        }
        elems *= d;
    }
    if (elems > UINT64_MAX / elem_size) {
        return false;
    }
    *out_bytes = elems * elem_size;
    return true;
}

std::string build_shape_key(int32_t slot_id, const TrtSubmitInput* inputs, int32_t num_inputs) {
    std::ostringstream oss;
    oss << slot_id;
    for (int32_t i = 0; i < num_inputs; ++i) {
        oss << '|';
        for (int32_t d = 0; d < inputs[i].nb_dims; ++d) {
            if (d > 0) oss << ',';
            oss << inputs[i].dims[d];
        }
    }
    return oss.str();
}

struct GraphEntry {
    int32_t state = 0; // 0 = warmup done -> ready to capture, 1 = captured, -1 = non-capturable
    cudaGraphExec_t exec = nullptr;
};

} // namespace

struct TrtRuntime {
    std::unique_ptr<nvinfer1::IRuntime> runtime;
};

struct TrtEngine {
    int32_t device_id = 0;
    int32_t profile_index = 0;
    int32_t num_profiles = 0;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::vector<TrtTensorInfo> tensors;
    std::unordered_map<std::string, bool> input_is_dynamic;
};

struct TrtContext {
    TrtEngine* engine = nullptr;
    int32_t device_id = 0;
    int32_t profile_index = 0;
    bool enable_cuda_graph = false;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    cudaStream_t copy_stream = nullptr;
    cudaStream_t compute_stream = nullptr;
    cudaEvent_t h2d_done_events[TRIDENT_TRT_MAX_SLOTS] = {nullptr, nullptr};
    cudaEvent_t compute_done_events[TRIDENT_TRT_MAX_SLOTS] = {nullptr, nullptr};
    std::unordered_map<std::string, GraphEntry> graph_cache;

    ~TrtContext() {
        (void)cudaSetDevice(device_id);
        if (copy_stream) {
            (void)cudaStreamSynchronize(copy_stream);
        }
        if (compute_stream) {
            (void)cudaStreamSynchronize(compute_stream);
        }
        for (auto& kv : graph_cache) {
            if (kv.second.exec) {
                (void)cudaGraphExecDestroy(kv.second.exec);
            }
        }
        graph_cache.clear();
        for (int i = 0; i < TRIDENT_TRT_MAX_SLOTS; ++i) {
            if (h2d_done_events[i]) (void)cudaEventDestroy(h2d_done_events[i]);
            if (compute_done_events[i]) (void)cudaEventDestroy(compute_done_events[i]);
        }
        context.reset();
        if (copy_stream) (void)cudaStreamDestroy(copy_stream);
        if (compute_stream) (void)cudaStreamDestroy(compute_stream);
    }
};

extern "C" {

uint32_t trident_trt_abi_version(void) {
    return TRIDENT_TRT_ABI_VERSION;
}

const char* trident_trt_last_error(void) {
    return g_last_error.c_str();
}

int32_t trident_trt_set_device(int32_t device_id) {
    return check_cuda(cudaSetDevice(device_id), "cudaSetDevice");
}

int32_t trident_trt_malloc_device(size_t bytes, void** out_ptr) {
    if (!out_ptr) {
        set_last_error("trident_trt_malloc_device: out_ptr is null");
        return -1;
    }
    *out_ptr = nullptr;
    if (bytes == 0) {
        return 0;
    }
    return check_cuda(cudaMalloc(out_ptr, bytes), "cudaMalloc");
}

int32_t trident_trt_free_device(void* ptr) {
    if (!ptr) {
        return 0;
    }
    return check_cuda(cudaFree(ptr), "cudaFree");
}

int32_t trident_trt_malloc_host(size_t bytes, void** out_ptr) {
    if (!out_ptr) {
        set_last_error("trident_trt_malloc_host: out_ptr is null");
        return -1;
    }
    *out_ptr = nullptr;
    if (bytes == 0) {
        return 0;
    }
    return check_cuda(cudaHostAlloc(out_ptr, bytes, cudaHostAllocPortable), "cudaHostAlloc");
}

int32_t trident_trt_free_host(void* ptr) {
    if (!ptr) {
        return 0;
    }
    return check_cuda(cudaFreeHost(ptr), "cudaFreeHost");
}

int32_t trident_trt_create_event(void** out_event) {
    if (!out_event) {
        set_last_error("trident_trt_create_event: out_event is null");
        return -1;
    }
    *out_event = nullptr;
    cudaEvent_t ev = nullptr;
    int32_t rc = check_cuda(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreateWithFlags");
    if (rc == 0) {
        *out_event = static_cast<void*>(ev);
    }
    return rc;
}

int32_t trident_trt_destroy_event(void* event) {
    if (!event) {
        return 0;
    }
    return check_cuda(cudaEventDestroy(static_cast<cudaEvent_t>(event)), "cudaEventDestroy");
}

int32_t trident_trt_sync_event(void* event) {
    if (!event) {
        set_last_error("trident_trt_sync_event: event is null");
        return -1;
    }
    return check_cuda(cudaEventSynchronize(static_cast<cudaEvent_t>(event)), "cudaEventSynchronize");
}

int32_t trident_trt_runtime_create(TrtRuntime** out_rt) {
    if (!out_rt) {
        set_last_error("trident_trt_runtime_create: out_rt is null");
        return -1;
    }
    *out_rt = nullptr;
    ensure_plugins_initialized();
    nvinfer1::IRuntime* raw = nvinfer1::createInferRuntime(global_logger());
    if (!raw) {
        set_last_error("nvinfer1::createInferRuntime returned null");
        return -1;
    }
    auto holder = std::make_unique<TrtRuntime>();
    holder->runtime.reset(raw);
    *out_rt = holder.release();
    return 0;
}

void trident_trt_runtime_destroy(TrtRuntime* rt) {
    delete rt;
}

int32_t trident_trt_engine_load(
    TrtRuntime* rt,
    int32_t device_id,
    const void* plan_data,
    size_t plan_size,
    int32_t profile_index,
    TrtEngine** out_engine) {
    if (!rt || !rt->runtime || !plan_data || plan_size == 0 || !out_engine) {
        set_last_error("trident_trt_engine_load: invalid arguments");
        return -1;
    }
    *out_engine = nullptr;

    int32_t rc = check_cuda(cudaSetDevice(device_id), "cudaSetDevice(engine_load)");
    if (rc != 0) {
        return rc;
    }

    nvinfer1::ICudaEngine* raw_engine = rt->runtime->deserializeCudaEngine(plan_data, plan_size);
    if (!raw_engine) {
        if (g_last_error.empty()) {
            set_last_error("deserializeCudaEngine returned null (check TensorRT version / GPU arch match)");
        }
        return -1;
    }

    auto holder = std::make_unique<TrtEngine>();
    holder->device_id = device_id;
    holder->engine.reset(raw_engine);
    holder->num_profiles = raw_engine->getNbOptimizationProfiles();
    if (holder->num_profiles > 0) {
        if (profile_index < 0 || profile_index >= holder->num_profiles) {
            std::ostringstream oss;
            oss << "requested trt_profile_index " << profile_index
                << " out of range [0, " << holder->num_profiles << ")";
            set_last_error(oss.str());
            return -1;
        }
        holder->profile_index = profile_index;
    } else {
        holder->profile_index = 0;
    }

    // Use a temporary probe context to resolve dynamic output max shapes via kMAX input shapes
    std::unique_ptr<nvinfer1::IExecutionContext> probe_ctx(raw_engine->createExecutionContext());
    if (!probe_ctx) {
        set_last_error("createExecutionContext(probe) returned null");
        return -1;
    }
    if (holder->num_profiles > 0) {
        cudaStream_t probe_stream = nullptr;
        rc = check_cuda(cudaStreamCreateWithFlags(&probe_stream, cudaStreamNonBlocking), "cudaStreamCreate(probe)");
        if (rc != 0) {
            return rc;
        }
        bool ok = probe_ctx->setOptimizationProfileAsync(holder->profile_index, probe_stream);
        (void)cudaStreamSynchronize(probe_stream);
        (void)cudaStreamDestroy(probe_stream);
        if (!ok) {
            set_last_error("setOptimizationProfileAsync(probe) failed");
            return -1;
        }
    }

    const int32_t nb_tensors = raw_engine->getNbIOTensors();
    holder->tensors.reserve(static_cast<size_t>(nb_tensors));

    // Pass 1: collect input shapes & bind kMAX shapes onto probe_ctx
    for (int32_t i = 0; i < nb_tensors; ++i) {
        const char* name = raw_engine->getIOTensorName(i);
        if (!name) {
            set_last_error("getIOTensorName returned null");
            return -1;
        }
        if (raw_engine->getTensorIOMode(name) != nvinfer1::TensorIOMode::kINPUT) {
            continue;
        }
        nvinfer1::Dims declared = raw_engine->getTensorShape(name);
        if (declared.nbDims < 0 || declared.nbDims > TRIDENT_TRT_MAX_DIMS) {
            set_last_error(std::string("input tensor '") + name + "' exceeds TRIDENT_TRT_MAX_DIMS");
            return -1;
        }
        TrtTensorInfo info{};
        std::snprintf(info.name, sizeof(info.name), "%s", name);
        info.is_input = 1;
        info.dtype = static_cast<int32_t>(to_shim_dtype(raw_engine->getTensorDataType(name)));
        info.nb_dims = declared.nbDims;

        bool has_dynamic = false;
        for (int32_t d = 0; d < declared.nbDims; ++d) {
            info.dims[d] = declared.d[d];
            if (declared.d[d] < 0) {
                has_dynamic = true;
            }
        }

        if (has_dynamic && holder->num_profiles > 0) {
            nvinfer1::Dims min_d = raw_engine->getProfileShape(name, holder->profile_index, nvinfer1::OptProfileSelector::kMIN);
            nvinfer1::Dims opt_d = raw_engine->getProfileShape(name, holder->profile_index, nvinfer1::OptProfileSelector::kOPT);
            nvinfer1::Dims max_d = raw_engine->getProfileShape(name, holder->profile_index, nvinfer1::OptProfileSelector::kMAX);
            for (int32_t d = 0; d < info.nb_dims; ++d) {
                info.min_dims[d] = min_d.d[d];
                info.opt_dims[d] = opt_d.d[d];
                info.max_dims[d] = max_d.d[d];
            }
            if (!probe_ctx->setInputShape(name, max_d)) {
                set_last_error(std::string("probe setInputShape(kMAX) failed for input '") + name + "'");
                return -1;
            }
        } else {
            for (int32_t d = 0; d < info.nb_dims; ++d) {
                info.min_dims[d] = declared.d[d];
                info.opt_dims[d] = declared.d[d];
                info.max_dims[d] = declared.d[d];
            }
        }

        if (!compute_byte_size(info.max_dims, info.nb_dims, static_cast<TrtDataType>(info.dtype), &info.max_byte_size)) {
            set_last_error(std::string("failed to compute max_byte_size for input '") + name + "'");
            return -1;
        }
        holder->input_is_dynamic[name] = has_dynamic;
        holder->tensors.push_back(info);
    }

    // Pass 2: collect output tensors using resolved max shapes from probe_ctx
    for (int32_t i = 0; i < nb_tensors; ++i) {
        const char* name = raw_engine->getIOTensorName(i);
        if (!name) {
            continue;
        }
        if (raw_engine->getTensorIOMode(name) != nvinfer1::TensorIOMode::kOUTPUT) {
            continue;
        }
        nvinfer1::Dims declared = raw_engine->getTensorShape(name);
        nvinfer1::Dims resolved_max = probe_ctx->getTensorShape(name);
        if (declared.nbDims < 0 || declared.nbDims > TRIDENT_TRT_MAX_DIMS) {
            set_last_error(std::string("output tensor '") + name + "' exceeds TRIDENT_TRT_MAX_DIMS");
            return -1;
        }

        TrtTensorInfo info{};
        std::snprintf(info.name, sizeof(info.name), "%s", name);
        info.is_input = 0;
        info.dtype = static_cast<int32_t>(to_shim_dtype(raw_engine->getTensorDataType(name)));
        info.nb_dims = declared.nbDims;
        for (int32_t d = 0; d < declared.nbDims; ++d) {
            info.dims[d] = declared.d[d];
            int64_t resolved = (d < resolved_max.nbDims && resolved_max.d[d] >= 0) ? resolved_max.d[d] : declared.d[d];
            info.min_dims[d] = resolved;
            info.opt_dims[d] = resolved;
            info.max_dims[d] = resolved;
        }
        if (!compute_byte_size(info.max_dims, info.nb_dims, static_cast<TrtDataType>(info.dtype), &info.max_byte_size)) {
            set_last_error(std::string("failed to compute max_byte_size for output '") + name + "' (data-dependent output shape not supported)");
            return -1;
        }
        holder->tensors.push_back(info);
    }

    *out_engine = holder.release();
    return 0;
}

void trident_trt_engine_destroy(TrtEngine* engine) {
    if (!engine) return;
    (void)cudaSetDevice(engine->device_id);
    delete engine;
}

int32_t trident_trt_engine_num_profiles(const TrtEngine* engine) {
    return engine ? engine->num_profiles : 0;
}

int32_t trident_trt_engine_num_tensors(const TrtEngine* engine) {
    return engine ? static_cast<int32_t>(engine->tensors.size()) : 0;
}

int32_t trident_trt_engine_tensor_info(
    const TrtEngine* engine,
    int32_t index,
    TrtTensorInfo* out_info) {
    if (!engine || !out_info || index < 0 || static_cast<size_t>(index) >= engine->tensors.size()) {
        set_last_error("trident_trt_engine_tensor_info: index out of bounds");
        return -1;
    }
    *out_info = engine->tensors[static_cast<size_t>(index)];
    return 0;
}

int32_t trident_trt_context_create(
    TrtEngine* engine,
    int32_t device_id,
    int32_t profile_index,
    int32_t enable_cuda_graph,
    TrtContext** out_ctx) {
    if (!engine || !engine->engine || !out_ctx) {
        set_last_error("trident_trt_context_create: invalid arguments");
        return -1;
    }
    *out_ctx = nullptr;

    int32_t rc = check_cuda(cudaSetDevice(device_id), "cudaSetDevice(context_create)");
    if (rc != 0) {
        return rc;
    }

    auto ctx = std::make_unique<TrtContext>();
    ctx->engine = engine;
    ctx->device_id = device_id;
    ctx->profile_index = profile_index;
    ctx->enable_cuda_graph = (enable_cuda_graph != 0);

    rc = check_cuda(cudaStreamCreateWithFlags(&ctx->copy_stream, cudaStreamNonBlocking), "cudaStreamCreate(copy)");
    if (rc != 0) return rc;

    rc = check_cuda(cudaStreamCreateWithFlags(&ctx->compute_stream, cudaStreamNonBlocking), "cudaStreamCreate(compute)");
    if (rc != 0) return rc;

    for (int i = 0; i < TRIDENT_TRT_MAX_SLOTS; ++i) {
        rc = check_cuda(
            cudaEventCreateWithFlags(&ctx->h2d_done_events[i], cudaEventDisableTiming),
            "cudaEventCreate(h2d_done)");
        if (rc != 0) return rc;
        rc = check_cuda(
            cudaEventCreateWithFlags(&ctx->compute_done_events[i], cudaEventDisableTiming),
            "cudaEventCreate(compute_done)");
        if (rc != 0) return rc;
    }

    nvinfer1::IExecutionContext* raw_ctx = engine->engine->createExecutionContext();
    if (!raw_ctx) {
        set_last_error("createExecutionContext returned null");
        return -1;
    }
    ctx->context.reset(raw_ctx);

    if (engine->num_profiles > 0) {
        if (!ctx->context->setOptimizationProfileAsync(profile_index, ctx->compute_stream)) {
            set_last_error("setOptimizationProfileAsync failed");
            return -1;
        }
        rc = check_cuda(cudaStreamSynchronize(ctx->compute_stream), "cudaStreamSynchronize(profile)");
        if (rc != 0) return rc;
    }

    *out_ctx = ctx.release();
    return 0;
}

void trident_trt_context_destroy(TrtContext* ctx) {
    delete ctx;
}

int32_t trident_trt_context_sync(TrtContext* ctx) {
    if (!ctx) return 0;
    int32_t rc = check_cuda(cudaSetDevice(ctx->device_id), "cudaSetDevice(sync)");
    if (rc != 0) return rc;
    rc = check_cuda(cudaStreamSynchronize(ctx->compute_stream), "cudaStreamSynchronize(compute)");
    if (rc != 0) return rc;
    return check_cuda(cudaStreamSynchronize(ctx->copy_stream), "cudaStreamSynchronize(copy)");
}

int32_t trident_trt_context_submit(
    TrtContext* ctx,
    int32_t slot_id,
    const TrtSubmitInput* inputs,
    int32_t num_inputs,
    TrtSubmitOutput* outputs,
    int32_t num_outputs,
    void* done_event) {
    if (!ctx || !ctx->context || !done_event || slot_id < 0 || slot_id >= TRIDENT_TRT_MAX_SLOTS) {
        set_last_error("trident_trt_context_submit: invalid arguments");
        return -1;
    }

    // 1. Async H2D on copy_stream (overlaps with the other slot's compute_stream execution)
    for (int32_t i = 0; i < num_inputs; ++i) {
        if (inputs[i].byte_size > 0) {
            int32_t rc = check_cuda(
                cudaMemcpyAsync(
                    inputs[i].dev_ptr,
                    inputs[i].host_ptr,
                    inputs[i].byte_size,
                    cudaMemcpyHostToDevice,
                    ctx->copy_stream),
                "cudaMemcpyAsync(H2D)");
            if (rc != 0) return rc;
        }
    }

    // 2. Signal compute_stream to wait for this slot's H2D completion
    cudaEvent_t h2d_ev = ctx->h2d_done_events[slot_id];
    int32_t rc = check_cuda(cudaEventRecord(h2d_ev, ctx->copy_stream), "cudaEventRecord(h2d_done)");
    if (rc != 0) return rc;
    rc = check_cuda(cudaStreamWaitEvent(ctx->compute_stream, h2d_ev, 0), "cudaStreamWaitEvent(compute<-h2d)");
    if (rc != 0) return rc;

    // 3. Bind input shapes (when dynamic) & device addresses for this slot
    for (int32_t i = 0; i < num_inputs; ++i) {
        auto dyn_it = ctx->engine->input_is_dynamic.find(inputs[i].name);
        bool is_dynamic = (dyn_it != ctx->engine->input_is_dynamic.end() && dyn_it->second);
        if (is_dynamic) {
            nvinfer1::Dims trt_dims{};
            trt_dims.nbDims = inputs[i].nb_dims;
            using DimT = std::remove_reference_t<decltype(trt_dims.d[0])>;
            for (int32_t d = 0; d < inputs[i].nb_dims; ++d) {
                trt_dims.d[d] = static_cast<DimT>(inputs[i].dims[d]);
            }
            if (!ctx->context->setInputShape(inputs[i].name, trt_dims)) {
                set_last_error(std::string("setInputShape failed for input '") + inputs[i].name + "'");
                return -1;
            }
        }
        if (!ctx->context->setTensorAddress(inputs[i].name, inputs[i].dev_ptr)) {
            set_last_error(std::string("setTensorAddress failed for input '") + inputs[i].name + "'");
            return -1;
        }
    }

    // Resolve actual output shapes and bind output device addresses
    for (int32_t i = 0; i < num_outputs; ++i) {
        nvinfer1::Dims out_dims = ctx->context->getTensorShape(outputs[i].name);
        if (out_dims.nbDims < 0 || out_dims.nbDims > TRIDENT_TRT_MAX_DIMS) {
            set_last_error(std::string("getTensorShape invalid for output '") + outputs[i].name + "'");
            return -1;
        }
        outputs[i].out_nb_dims = out_dims.nbDims;
        for (int32_t d = 0; d < out_dims.nbDims; ++d) {
            outputs[i].out_dims[d] = out_dims.d[d];
        }
        TrtDataType dt = to_shim_dtype(ctx->engine->engine->getTensorDataType(outputs[i].name));
        uint64_t actual_bytes = 0;
        if (!compute_byte_size(outputs[i].out_dims, outputs[i].out_nb_dims, dt, &actual_bytes)) {
            set_last_error(std::string("failed to compute output byte size for '") + outputs[i].name + "'");
            return -1;
        }
        if (actual_bytes > outputs[i].capacity_bytes) {
            std::ostringstream oss;
            oss << "output '" << outputs[i].name << "' actual bytes " << actual_bytes
                << " exceeds slot capacity " << outputs[i].capacity_bytes;
            set_last_error(oss.str());
            return -1;
        }
        outputs[i].out_byte_size = static_cast<size_t>(actual_bytes);
        if (!ctx->context->setTensorAddress(outputs[i].name, outputs[i].dev_ptr)) {
            set_last_error(std::string("setTensorAddress failed for output '") + outputs[i].name + "'");
            return -1;
        }
    }

    // 4. Execute via optional per-(slot, shape) CUDA Graph or direct enqueueV3 on compute_stream
    bool launched_via_graph = false;
    if (ctx->enable_cuda_graph) {
        std::string key = build_shape_key(slot_id, inputs, num_inputs);
        auto it = ctx->graph_cache.find(key);
        if (it == ctx->graph_cache.end()) {
            // Call #1 for this (slot, shape): run warmup enqueueV3 so lazy cuBLAS/cuDNN init happens outside capture
            ctx->graph_cache.emplace(key, GraphEntry{0, nullptr});
        } else if (it->second.state == 1 && it->second.exec != nullptr) {
            rc = check_cuda(cudaGraphLaunch(it->second.exec, ctx->compute_stream), "cudaGraphLaunch");
            if (rc != 0) return rc;
            launched_via_graph = true;
        } else if (it->second.state == 0) {
            // Call #2: sync compute_stream once and capture clean CUDA Graph for this (slot, shape)
            (void)cudaStreamSynchronize(ctx->compute_stream);
            cudaError_t cap_err = cudaStreamBeginCapture(ctx->compute_stream, cudaStreamCaptureModeThreadLocal);
            if (cap_err == cudaSuccess) {
                bool enq_ok = ctx->context->enqueueV3(ctx->compute_stream);
                cudaGraph_t graph = nullptr;
                cudaError_t end_err = cudaStreamEndCapture(ctx->compute_stream, &graph);
                if (enq_ok && end_err == cudaSuccess && graph != nullptr) {
                    cudaGraphExec_t exec = nullptr;
#if CUDART_VERSION >= 12000
                    cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, 0);
#else
                    cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
#endif
                    (void)cudaGraphDestroy(graph);
                    if (inst_err == cudaSuccess && exec != nullptr) {
                        it->second.state = 1;
                        it->second.exec = exec;
                        rc = check_cuda(cudaGraphLaunch(exec, ctx->compute_stream), "cudaGraphLaunch(first)");
                        if (rc != 0) return rc;
                        launched_via_graph = true;
                    } else {
                        it->second.state = -1;
                    }
                } else {
                    if (graph) (void)cudaGraphDestroy(graph);
                    it->second.state = -1;
                }
            } else {
                it->second.state = -1;
            }
        }
    }

    if (!launched_via_graph) {
        if (!ctx->context->enqueueV3(ctx->compute_stream)) {
            if (g_last_error.empty()) {
                set_last_error("IExecutionContext::enqueueV3 returned false");
            }
            return -1;
        }
    }

    // 5. Signal copy_stream to start D2H once compute_stream completes this slot
    cudaEvent_t comp_ev = ctx->compute_done_events[slot_id];
    rc = check_cuda(cudaEventRecord(comp_ev, ctx->compute_stream), "cudaEventRecord(compute_done)");
    if (rc != 0) return rc;
    rc = check_cuda(cudaStreamWaitEvent(ctx->copy_stream, comp_ev, 0), "cudaStreamWaitEvent(copy<-compute)");
    if (rc != 0) return rc;

    // 6. Async D2H (exact actual output bytes) + record slot completion event
    for (int32_t i = 0; i < num_outputs; ++i) {
        if (outputs[i].out_byte_size > 0) {
            rc = check_cuda(
                cudaMemcpyAsync(
                    outputs[i].host_ptr,
                    outputs[i].dev_ptr,
                    outputs[i].out_byte_size,
                    cudaMemcpyDeviceToHost,
                    ctx->copy_stream),
                "cudaMemcpyAsync(D2H)");
            if (rc != 0) return rc;
        }
    }

    return check_cuda(
        cudaEventRecord(static_cast<cudaEvent_t>(done_event), ctx->copy_stream),
        "cudaEventRecord(done)");
}

} // extern "C"
