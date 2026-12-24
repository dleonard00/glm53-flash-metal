#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MMContext MMContext;
typedef struct MMBuffer MMBuffer;
typedef struct MMPipeline MMPipeline;
typedef struct MMArgTable MMArgTable;

typedef struct {
    char device_name[128];
    uint64_t memory_size;
    uint64_t max_recommended_working_set_size;
    uint64_t max_buffer_length;
    uint32_t supports_metal4;
} MMDeviceInfo;

typedef struct {
    uint64_t gpu_start_ns;
    uint64_t gpu_end_ns;
    uint64_t submit_ns;
    uint64_t wall_ns;
    int status; // 0 = ok
} MMCommitTiming;

// Lifecycle
MMContext* mm_init(const char* metallib_path);
void mm_destroy(MMContext* ctx);
void mm_get_device_info(MMContext* ctx, MMDeviceInfo* out_info);

// Unified-memory MTLBuffer allocation (storageModeShared, auto-tracked in shared residency set on all banks)
MMBuffer* mm_buf_alloc(MMContext* ctx, size_t size);
// Allocate a buffer tracked ONLY in residency bank `bank` (0=layers 0..31, 1=layers 32..63, 2=dspark)
// keeping each MTL4CommandQueue's residency <= ~185 GiB (< 240 GiB = half of 480 GiB maxWired -> ZERO IOGPU FAILED To Free!)
MMBuffer* mm_buf_alloc_bank(MMContext* ctx, size_t size, int bank);
// Also attach an existing buffer to residency bank `bank` (idempotent; used for boundary/shared slabs)
void mm_buf_attach_bank(MMContext* ctx, MMBuffer* buf, int bank);
// Select active command queue bank (0, 1, or 2) for subsequent mm_cmd_submit_* calls
void mm_cmd_set_bank(MMContext* ctx, int bank);
// Allocate a large weight slab with its OWN per-slab MTLResidencySet (pinned via requestResidency,
// attached per-command-buffer via mm_cmd_use_buf so IOGPUCommandDescriptor::prepare() never double-counts
// >240 GiB across consecutive commits!)
MMBuffer* mm_buf_alloc_slab(MMContext* ctx, size_t size);
void mm_cmd_use_buf(MMContext* ctx, MMBuffer* buf);
// Wrap page-aligned (16 KiB) external memory (e.g. RDMA SharedBuffer) with zero copy
MMBuffer* mm_buf_wrap_nocopy(MMContext* ctx, void* aligned_ptr, size_t size);
void mm_buf_free(MMContext* ctx, MMBuffer* buf);
void* mm_buf_contents(const MMBuffer* buf);
uint64_t mm_buf_gpu_addr(const MMBuffer* buf);
size_t mm_buf_size(const MMBuffer* buf);

// Commit all allocated buffers into the Metal 4 residency set (must call after allocating new buffers)
int mm_residency_commit(MMContext* ctx);
// Drain GPU and detach/end residency set BEFORE freeing MTLBuffers on shutdown (zero IOConnectUnmapMemory warnings)
void mm_residency_release(MMContext* ctx);

// Compute pipeline from loaded metallib
MMPipeline* mm_pipeline_create(MMContext* ctx, const char* fn_name);
int mm_pipelines_create_batch(MMContext* ctx, const char* const* fn_names, MMPipeline** out_pipes, uint32_t count);
void mm_pipeline_destroy(MMPipeline* pipe);
uint32_t mm_pipeline_max_threads(const MMPipeline* pipe);
uint32_t mm_pipeline_simd_width(const MMPipeline* pipe);

// Metal 4 Argument Table
MMArgTable* mm_argtable_create(MMContext* ctx, uint32_t max_buffers);
void mm_argtable_destroy(MMArgTable* at);
void mm_argtable_set_addr(MMArgTable* at, uint32_t index, uint64_t gpu_addr);

// Ring buffer for small kernel parameter structs (reset on mm_cmd_begin)
uint64_t mm_push_constants(MMContext* ctx, const void* data, size_t size);

// Command buffer & compute encoder lifecycle (Metal 4 MTL4CommandBuffer)
int mm_cmd_begin(MMContext* ctx);
int mm_enc_begin(MMContext* ctx);
void mm_enc_set_pipeline(MMContext* ctx, MMPipeline* pipe);
void mm_enc_set_argtable(MMContext* ctx, MMArgTable* at);
void mm_enc_set_tg_mem(MMContext* ctx, size_t bytes, uint32_t index);
void mm_enc_barrier(MMContext* ctx);
void mm_enc_dispatch_tg(MMContext* ctx, uint32_t gx, uint32_t gy, uint32_t gz,
                        uint32_t tx, uint32_t ty, uint32_t tz);
void mm_enc_dispatch_tg_indirect(MMContext* ctx, uint64_t indirect_gpu_addr,
                                 uint32_t tx, uint32_t ty, uint32_t tz);
void mm_enc_dispatch_threads(MMContext* ctx, uint32_t gx, uint32_t gy, uint32_t gz,
                             uint32_t tx, uint32_t ty, uint32_t tz);
void mm_enc_copy_buf(MMContext* ctx, MMBuffer* src, size_t src_off,
                     MMBuffer* dst, size_t dst_off, size_t size);
void mm_enc_end(MMContext* ctx);

// Submit and wait (using MTLSharedEvent for low latency; fills timing if non-NULL)
int mm_cmd_submit_and_wait(MMContext* ctx, MMCommitTiming* timing);

// Async submit + separate wait (for overlapping CPU/RDMA work)
uint64_t mm_cmd_submit_async(MMContext* ctx);
int mm_cmd_wait_ticket(MMContext* ctx, uint64_t ticket);
// Pin thread/process to Apple Silicon USER_INTERACTIVE QoS (prevents background/SSH E-core throttling)
void mm_set_qos_interactive(void);

#ifdef __cplusplus
}
#endif
