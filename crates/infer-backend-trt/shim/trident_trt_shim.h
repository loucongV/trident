#ifndef TRIDENT_TRT_SHIM_H
#define TRIDENT_TRT_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TRIDENT_TRT_ABI_VERSION 1u
#define TRIDENT_TRT_MAX_DIMS 8
#define TRIDENT_TRT_MAX_NAME_LEN 256
#define TRIDENT_TRT_MAX_SLOTS 2

typedef enum TrtDataType {
    TRT_DTYPE_UNKNOWN = -1,
    TRT_DTYPE_FP32 = 0,
    TRT_DTYPE_FP16 = 1,
    TRT_DTYPE_INT8 = 2,
    TRT_DTYPE_INT32 = 3,
    TRT_DTYPE_BOOL = 4,
    TRT_DTYPE_UINT8 = 5,
    TRT_DTYPE_INT64 = 6,
    TRT_DTYPE_FP64 = 7,
    TRT_DTYPE_INT16 = 8
} TrtDataType;

typedef struct TrtTensorInfo {
    char name[TRIDENT_TRT_MAX_NAME_LEN];
    int32_t is_input;
    int32_t dtype;
    int32_t nb_dims;
    int64_t dims[TRIDENT_TRT_MAX_DIMS];
    int64_t min_dims[TRIDENT_TRT_MAX_DIMS];
    int64_t opt_dims[TRIDENT_TRT_MAX_DIMS];
    int64_t max_dims[TRIDENT_TRT_MAX_DIMS];
    uint64_t max_byte_size;
} TrtTensorInfo;

typedef struct TrtRuntime TrtRuntime;
typedef struct TrtEngine TrtEngine;
typedef struct TrtContext TrtContext;

typedef struct TrtSubmitInput {
    const char* name;
    const void* host_ptr;
    void* dev_ptr;
    size_t byte_size;
    int32_t nb_dims;
    int64_t dims[TRIDENT_TRT_MAX_DIMS];
} TrtSubmitInput;

typedef struct TrtSubmitOutput {
    const char* name;
    void* host_ptr;
    void* dev_ptr;
    size_t capacity_bytes;
    int32_t out_nb_dims;
    int64_t out_dims[TRIDENT_TRT_MAX_DIMS];
    size_t out_byte_size;
} TrtSubmitOutput;

/* ABI & diagnostics */
uint32_t trident_trt_abi_version(void);
const char* trident_trt_last_error(void);

/* CUDA device, pinned host memory, device memory & synchronization events */
int32_t trident_trt_set_device(int32_t device_id);
int32_t trident_trt_malloc_device(size_t bytes, void** out_ptr);
int32_t trident_trt_free_device(void* ptr);
int32_t trident_trt_malloc_host(size_t bytes, void** out_ptr);
int32_t trident_trt_free_host(void* ptr);
int32_t trident_trt_create_event(void** out_event);
int32_t trident_trt_destroy_event(void* event);
int32_t trident_trt_sync_event(void* event);

/* TensorRT Runtime & shared read-only Engine (one per model per GPU) */
int32_t trident_trt_runtime_create(TrtRuntime** out_rt);
void trident_trt_runtime_destroy(TrtRuntime* rt);

int32_t trident_trt_engine_load(
    TrtRuntime* rt,
    int32_t device_id,
    const void* plan_data,
    size_t plan_size,
    int32_t profile_index,
    TrtEngine** out_engine);
void trident_trt_engine_destroy(TrtEngine* engine);

int32_t trident_trt_engine_num_profiles(const TrtEngine* engine);
int32_t trident_trt_engine_num_tensors(const TrtEngine* engine);
int32_t trident_trt_engine_tensor_info(
    const TrtEngine* engine,
    int32_t index,
    TrtTensorInfo* out_info);

/* Per-instance ExecutionContext owning dual CUDA streams (copy + compute) and optional CUDA Graph cache */
int32_t trident_trt_context_create(
    TrtEngine* engine,
    int32_t device_id,
    int32_t profile_index,
    int32_t enable_cuda_graph,
    TrtContext** out_ctx);
void trident_trt_context_destroy(TrtContext* ctx);
int32_t trident_trt_context_sync(TrtContext* ctx);

/*
 * Asynchronously submits one full batch onto the specified double-buffer slot:
 *   1. H2D on copy_stream
 *   2. h2d_done_event -> compute_stream wait
 *   3. setInputShape + setTensorAddress + enqueueV3 (or cached CUDA Graph launch) on compute_stream
 *   4. compute_done_event -> copy_stream wait
 *   5. D2H (exact actual bytes) on copy_stream + record done_event
 */
int32_t trident_trt_context_submit(
    TrtContext* ctx,
    int32_t slot_id,
    const TrtSubmitInput* inputs,
    int32_t num_inputs,
    TrtSubmitOutput* outputs,
    int32_t num_outputs,
    void* done_event);

#ifdef __cplusplus
}
#endif

#endif /* TRIDENT_TRT_SHIM_H */
