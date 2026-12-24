#import "metal_bridge.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <sys/resource.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

static uint64_t monotonic_ns(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) {
        mach_timebase_info(&tb);
    }
    return mach_absolute_time() * tb.numer / tb.denom;
}

struct MMBuffer {
    id<MTLBuffer> buf;
    id<MTLResidencySet> slab_res; // non-nil only for mm_buf_alloc_slab() weight slabs
    uint64_t last_cmd_id;
    void* contents;
    uint64_t gpu_addr;
    size_t size;
};

struct MMPipeline {
    id<MTLComputePipelineState> pso;
    uint32_t max_threads;
    uint32_t simd_width;
};

struct MMArgTable {
    id<MTL4ArgumentTable> table;
};

static constexpr size_t CONST_RING_SIZE = 16 * 1024 * 1024; // 16 MiB total (4 MiB per rotating CMD_RING slot for c16!)
static constexpr int CMD_RING = 4; // Rotating (allocator, cmdbuf, const_slice) slots prevent Metal 4 async races
static constexpr size_t CONST_SLOT_SIZE = CONST_RING_SIZE / CMD_RING;
static constexpr int NUM_BANKS = 3; // 0: layers 0..31 (~168 GiB), 1: layers 32..63 (~163 GiB), 2: dspark (~24 GiB)

struct MMContext {
    id<MTLDevice> device;
    id<NSObject> latency_activity;
    id<MTLLibrary> library;
    id<MTLLibrary> libs[12];
    int num_libs;
    id<MTL4CommandQueue> queues[NUM_BANKS];
    id<MTLResidencySet> bank_res[NUM_BANKS];
    bool bank_dirty[NUM_BANKS];
    int active_bank;
    id<MTL4CommandQueue> queue; // alias to queues[active_bank]
    id<MTL4CommandAllocator> allocators[CMD_RING];
    id<MTL4CommandBuffer> cmdbufs[CMD_RING];
    dispatch_semaphore_t slot_sems[CMD_RING];
    id<MTL4CommandBuffer> cmdbuf; // active slot for current encoding
    int ring_idx;
    id<MTL4ComputeCommandEncoder> encoder;
    id<MTLResidencySet> residency; // shared across all banks (~8 GiB: KV, scratch, dspark, RDMA)
    id<MTLSharedEvent> event;
    MTLSharedEventListener* listener;
    dispatch_queue_t event_queue;
    uint64_t event_counter;
    uint64_t cmd_id;

    MMBuffer* const_buf;
    size_t const_offset;
    bool residency_dirty;
};

extern "C" {

MMContext* mm_init(const char* metallib_path) {
    @autoreleasepool {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        setpriority(PRIO_DARWIN_PROCESS, 0, 0);
        id<NSObject> activity = [[NSProcessInfo processInfo]
            beginActivityWithOptions:(NSActivityUserInitiated | NSActivityLatencyCritical | NSActivityIdleSystemSleepDisabled)
                              reason:@"glm53-flash-metal real-time Metal 4.1 inference"];
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "[metal] MTLCreateSystemDefaultDevice() failed\n");
            return nullptr;
        }

        NSError* err = nil;
        id<MTLLibrary> lib = nil;
        id<MTLLibrary> loaded_libs[12] = {nil};
        int loaded_n = 0;
        if (metallib_path && metallib_path[0] != '\0') {
            NSString* pathStr = [NSString stringWithUTF8String:metallib_path];
            BOOL isDir = NO;
            BOOL exists = [[NSFileManager defaultManager] fileExistsAtPath:pathStr isDirectory:&isDir];
            if ([pathStr hasSuffix:@".metallib"]) {
                NSString* altDir = [[[pathStr stringByDeletingLastPathComponent] stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"metal"];
                BOOL altIsDir = NO;
                BOOL altExists = [[NSFileManager defaultManager] fileExistsAtPath:altDir isDirectory:&altIsDir];
                bool forceRuntime = (!exists);
                if (exists && altExists && altIsDir) {
                    NSDate* libDate = [[[NSFileManager defaultManager] attributesOfItemAtPath:pathStr error:nil] fileModificationDate];
                    NSArray<NSString*>* mfiles = [[NSFileManager defaultManager] contentsOfDirectoryAtPath:altDir error:nil];
                    for (NSString* mf in mfiles) {
                        if (![mf hasSuffix:@".metal"]) continue;
                        NSDate* mDate = [[[NSFileManager defaultManager] attributesOfItemAtPath:[altDir stringByAppendingPathComponent:mf] error:nil] fileModificationDate];
                        if (mDate && libDate && [mDate compare:libDate] == NSOrderedDescending) { forceRuntime = true; break; }
                    }
                }
                if (forceRuntime && altExists && altIsDir) {
                    pathStr = altDir;
                    exists = YES;
                    isDir = YES;
                }
            }
            if (exists && isDir) {
                NSString* commonPath = [pathStr stringByAppendingPathComponent:@"common.metal"];
                NSString* commonSrc = [NSString stringWithContentsOfFile:commonPath encoding:NSUTF8StringEncoding error:&err];
                if (!commonSrc) {
                    fprintf(stderr, "[metal] Failed to read %s: %s\n", commonPath.UTF8String, err ? err.localizedDescription.UTF8String : "unknown");
                    return nullptr;
                }
                MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
                opts.languageVersion = MTLLanguageVersion4_0;
                opts.mathMode = MTLMathModeSafe;
                NSArray<NSString*>* files = @[@"kernels_glm53.metal", @"kernels_prefill.metal", @"kernels_vision.metal", @"kernels_r3.metal", @"kernels_r4.metal", @"kernels_r5.metal", @"kernels_r6.metal", @"kernels_r7.metal"];
                std::vector<NSString*> srcs;
                std::vector<NSString*> names;
                for (NSString* fn in files) {
                    NSString* fpath = [pathStr stringByAppendingPathComponent:fn];
                    if (![[NSFileManager defaultManager] fileExistsAtPath:fpath]) continue;
                    NSString* raw = [NSString stringWithContentsOfFile:fpath encoding:NSUTF8StringEncoding error:&err];
                    if (!raw) {
                        fprintf(stderr, "[metal] Failed to read %s\n", fpath.UTF8String);
                        return nullptr;
                    }
                    NSString* stripped = [raw stringByReplacingOccurrencesOfString:@"#include \"common.metal\"" withString:@""];
                    srcs.push_back([NSString stringWithFormat:@"%@\n%@\n", commonSrc, stripped]);
                    names.push_back(fpath);
                }
                std::vector<id<MTLLibrary>> compiled(srcs.size(), nil);
                std::vector<NSError*> errs(srcs.size(), nil);
                NSString* __strong * srcsPtr = srcs.data();
                id<MTLLibrary> __strong * compPtr = compiled.data();
                NSError* __strong * errsPtr = errs.data();
                dispatch_apply(srcs.size(), dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
                    @autoreleasepool {
                        MTLCompileOptions* topts = [[MTLCompileOptions alloc] init];
                        topts.languageVersion = MTLLanguageVersion4_0;
                        topts.mathMode = MTLMathModeSafe;
                        NSError* terr = nil;
                        compPtr[i] = [dev newLibraryWithSource:srcsPtr[i] options:topts error:&terr];
                        errsPtr[i] = terr;
                    }
                });
                for (size_t i = 0; i < srcs.size(); ++i) {
                    if (!compiled[i]) {
                        fprintf(stderr, "[metal] Runtime Metal compile failed for %s: %s\n",
                                names[i].UTF8String, errs[i] ? errs[i].localizedDescription.UTF8String : "unknown");
                        return nullptr;
                    }
                    loaded_libs[loaded_n++] = compiled[i];
                }
                if (loaded_n == 0) {
                    fprintf(stderr, "[metal] No .metal files found in '%s'\n", pathStr.UTF8String);
                    return nullptr;
                }
                lib = loaded_libs[0];
            } else {
                NSURL* url = [NSURL fileURLWithPath:pathStr];
                lib = [dev newLibraryWithURL:url error:&err];
                if (!lib) {
                    fprintf(stderr, "[metal] Failed to load metallib '%s': %s\n",
                            metallib_path, err ? err.localizedDescription.UTF8String : "unknown");
                    return nullptr;
                }
                loaded_libs[0] = lib;
                loaded_n = 1;
            }
        }

        MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
        rdesc.label = @"ergo-metal-shared-res";
        rdesc.initialCapacity = 256;
        id<MTLResidencySet> res = [dev newResidencySetWithDescriptor:rdesc error:&err];
        if (!res) {
            fprintf(stderr, "[metal] newResidencySetWithDescriptor failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return nullptr;
        }
        [res commit];

        id<MTL4CommandQueue> queues[NUM_BANKS];
        id<MTLResidencySet> bank_res[NUM_BANKS];
        for (int b = 0; b < NUM_BANKS; ++b) {
            MTL4CommandQueueDescriptor* qdesc = [[MTL4CommandQueueDescriptor alloc] init];
            qdesc.label = [NSString stringWithFormat:@"ergo-metal-q-%d", b];
            queues[b] = [dev newMTL4CommandQueueWithDescriptor:qdesc error:&err];
            if (!queues[b]) {
                fprintf(stderr, "[metal] newMTL4CommandQueueWithDescriptor(%d) failed: %s\n",
                        b, err ? err.localizedDescription.UTF8String : "unknown");
                return nullptr;
            }
            MTLResidencySetDescriptor* bdesc = [[MTLResidencySetDescriptor alloc] init];
            bdesc.label = [NSString stringWithFormat:@"ergo-metal-bank-%d", b];
            bdesc.initialCapacity = 64;
            bank_res[b] = [dev newResidencySetWithDescriptor:bdesc error:&err];
            if (!bank_res[b]) {
                fprintf(stderr, "[metal] newResidencySetWithDescriptor(bank %d) failed: %s\n",
                        b, err ? err.localizedDescription.UTF8String : "unknown");
                return nullptr;
            }
            [bank_res[b] commit];
            [queues[b] addResidencySet:res];
            [queues[b] addResidencySet:bank_res[b]];
        }

        id<MTL4CommandAllocator> allocs[CMD_RING];
        id<MTL4CommandBuffer> cbs[CMD_RING];
        for (int i = 0; i < CMD_RING; i++) {
            allocs[i] = [dev newCommandAllocator];
            cbs[i] = [dev newCommandBuffer];
            if (!allocs[i] || !cbs[i]) {
                fprintf(stderr, "[metal] newCommandAllocator/newCommandBuffer(%d) failed\n", i);
                return nullptr;
            }
        }

        id<MTLSharedEvent> ev = [dev newSharedEvent];
        if (!ev) {
            fprintf(stderr, "[metal] newSharedEvent failed\n");
            return nullptr;
        }
        dispatch_queue_t eq = dispatch_queue_create("com.muse-spark-metal.event", DISPATCH_QUEUE_SERIAL);
        MTLSharedEventListener* listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:eq];

        MMContext* ctx = new MMContext();
        ctx->device = dev;
        ctx->latency_activity = activity;
        ctx->library = lib;
        ctx->num_libs = loaded_n;
        for (int i = 0; i < 8; ++i) ctx->libs[i] = (i < loaded_n) ? loaded_libs[i] : nil;
        for (int b = 0; b < NUM_BANKS; ++b) {
            ctx->queues[b] = queues[b];
            ctx->bank_res[b] = bank_res[b];
            ctx->bank_dirty[b] = false;
        }
        ctx->active_bank = 0;
        ctx->queue = queues[0];
        for (int i = 0; i < CMD_RING; i++) {
            ctx->allocators[i] = allocs[i];
            ctx->cmdbufs[i] = cbs[i];
            ctx->slot_sems[i] = dispatch_semaphore_create(0);
        }
        ctx->cmdbuf = cbs[0];
        ctx->ring_idx = 0;
        ctx->encoder = nil;
        ctx->residency = res;
        ctx->event = ev;
        ctx->listener = listener;
        ctx->event_queue = eq;
        ctx->event_counter = 0;
        ctx->cmd_id = 0;
        ctx->const_buf = nullptr;
        ctx->const_offset = 0;
        ctx->residency_dirty = false;

        ctx->const_buf = mm_buf_alloc(ctx, CONST_RING_SIZE);
        if (!ctx->const_buf) {
            mm_destroy(ctx);
            return nullptr;
        }
        mm_residency_commit(ctx);
        return ctx;
    }
}

void mm_residency_release(MMContext* ctx) {
    if (!ctx) return;
    @autoreleasepool {
        if (ctx->event && ctx->event_counter > 0 && ctx->event.signaledValue < ctx->event_counter) {
            [ctx->event waitUntilSignaledValue:ctx->event_counter timeoutMS:10000];
        }
        ctx->encoder = nil;
        ctx->cmdbuf = nil;
        for (int i = 0; i < CMD_RING; i++) {
            ctx->cmdbufs[i] = nil;
            ctx->allocators[i] = nil;
        }
        for (int b = 0; b < NUM_BANKS; ++b) {
            if (ctx->queues[b] && ctx->residency) {
                [ctx->queues[b] removeResidencySet:ctx->residency];
            }
            if (ctx->queues[b] && ctx->bank_res[b]) {
                [ctx->queues[b] removeResidencySet:ctx->bank_res[b]];
            }
            if (ctx->bank_res[b]) {
                [ctx->bank_res[b] removeAllAllocations];
                [ctx->bank_res[b] commit];
                [ctx->bank_res[b] endResidency];
                ctx->bank_dirty[b] = false;
                ctx->bank_res[b] = nil;
            }
            ctx->queues[b] = nil;
        }
        ctx->queue = nil;
        if (ctx->residency) {
            [ctx->residency removeAllAllocations];
            [ctx->residency commit];
            [ctx->residency endResidency];
            ctx->residency_dirty = false;
            ctx->residency = nil;
        }
    }
}

void mm_destroy(MMContext* ctx) {
    if (!ctx) return;
    @autoreleasepool {
        if (ctx->latency_activity) {
            [[NSProcessInfo processInfo] endActivity:ctx->latency_activity];
            ctx->latency_activity = nil;
        }
        mm_residency_release(ctx);
        if (ctx->const_buf) {
            ctx->const_buf->buf = nil;
            delete ctx->const_buf;
            ctx->const_buf = nullptr;
        }
        ctx->queue = nil;
        ctx->residency = nil;
        ctx->listener = nil;
        ctx->event = nil;
        ctx->library = nil;
        for (int i = 0; i < 4; ++i) ctx->libs[i] = nil;
        ctx->device = nil;
        delete ctx;
    }
}

void mm_get_device_info(MMContext* ctx, MMDeviceInfo* out_info) {
    if (!ctx || !out_info) return;
    @autoreleasepool {
        memset(out_info, 0, sizeof(*out_info));
        const char* name = ctx->device.name.UTF8String;
        if (name) {
            strncpy(out_info->device_name, name, sizeof(out_info->device_name) - 1);
        }
        out_info->memory_size = [[NSProcessInfo processInfo] physicalMemory];
        out_info->max_recommended_working_set_size = ctx->device.recommendedMaxWorkingSetSize;
        out_info->max_buffer_length = ctx->device.maxBufferLength;
        out_info->supports_metal4 = 1;
    }
}

MMBuffer* mm_buf_alloc(MMContext* ctx, size_t size) {
    if (!ctx || size == 0) return nullptr;
    @autoreleasepool {
        id<MTLBuffer> b = [ctx->device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!b) {
            fprintf(stderr, "[metal] newBufferWithLength(%zu) failed\n", size);
            return nullptr;
        }
        [ctx->residency addAllocation:b];
        ctx->residency_dirty = true;

        MMBuffer* out = new MMBuffer();
        out->buf = b;
        out->slab_res = nil;
        out->last_cmd_id = 0;
        out->contents = b.contents;
        out->gpu_addr = b.gpuAddress;
        out->size = size;
        return out;
    }
}

MMBuffer* mm_buf_alloc_bank(MMContext* ctx, size_t size, int bank) {
    if (!ctx || size == 0) return nullptr;
    if (bank < 0 || bank >= NUM_BANKS) return mm_buf_alloc(ctx, size);
    @autoreleasepool {
        id<MTLBuffer> b = [ctx->device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!b) {
            fprintf(stderr, "[metal] newBufferWithLength(bank %d, %zu) failed\n", bank, size);
            return nullptr;
        }
        [ctx->bank_res[bank] addAllocation:b];
        ctx->bank_dirty[bank] = true;

        MMBuffer* out = new MMBuffer();
        out->buf = b;
        out->slab_res = nil;
        out->last_cmd_id = 0;
        out->contents = b.contents;
        out->gpu_addr = b.gpuAddress;
        out->size = size;
        return out;
    }
}

void mm_buf_attach_bank(MMContext* ctx, MMBuffer* buf, int bank) {
    if (!ctx || !buf || !buf->buf || bank < 0 || bank >= NUM_BANKS) return;
    @autoreleasepool {
        [ctx->bank_res[bank] addAllocation:buf->buf];
        ctx->bank_dirty[bank] = true;
    }
}

void mm_cmd_set_bank(MMContext* ctx, int bank) {
    if (!ctx || bank < 0 || bank >= NUM_BANKS) return;
    ctx->active_bank = bank;
    ctx->queue = ctx->queues[bank];
}

MMBuffer* mm_buf_alloc_slab(MMContext* ctx, size_t size) {
    if (!ctx || size == 0) return nullptr;
    @autoreleasepool {
        id<MTLBuffer> b = [ctx->device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!b) {
            fprintf(stderr, "[metal] newBufferWithLength(slab %zu) failed\n", size);
            return nullptr;
        }
        NSError* err = nil;
        MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
        rdesc.label = @"ergo-weight-slab";
        rdesc.initialCapacity = 2;
        id<MTLResidencySet> sres = [ctx->device newResidencySetWithDescriptor:rdesc error:&err];
        if (!sres) {
            fprintf(stderr, "[metal] newResidencySetWithDescriptor(slab) failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return nullptr;
        }
        [sres addAllocation:b];
        [sres commit];
        [sres requestResidency];

        MMBuffer* out = new MMBuffer();
        out->buf = b;
        out->slab_res = sres;
        out->last_cmd_id = 0;
        out->contents = b.contents;
        out->gpu_addr = b.gpuAddress;
        out->size = size;
        return out;
    }
}

void mm_cmd_use_buf(MMContext* ctx, MMBuffer* buf) {
    if (!ctx || !ctx->cmdbuf || !buf || !buf->slab_res) return;
    if (buf->last_cmd_id == ctx->cmd_id) return;
    [ctx->cmdbuf useResidencySet:buf->slab_res];
    buf->last_cmd_id = ctx->cmd_id;
}

MMBuffer* mm_buf_wrap_nocopy(MMContext* ctx, void* aligned_ptr, size_t size) {
    if (!ctx || !aligned_ptr || size == 0) return nullptr;
    @autoreleasepool {
        id<MTLBuffer> b = [ctx->device newBufferWithBytesNoCopy:aligned_ptr
                                                         length:size
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
        if (!b) {
            fprintf(stderr, "[metal] newBufferWithBytesNoCopy(%p, %zu) failed\n", aligned_ptr, size);
            return nullptr;
        }
        [ctx->residency addAllocation:b];
        ctx->residency_dirty = true;

        MMBuffer* out = new MMBuffer();
        out->buf = b;
        out->slab_res = nil;
        out->last_cmd_id = 0;
        out->contents = b.contents;
        out->gpu_addr = b.gpuAddress;
        out->size = size;
        return out;
    }
}

void mm_buf_free(MMContext* ctx, MMBuffer* buf) {
    if (!buf) return;
    @autoreleasepool {
        if (buf->slab_res) {
            [buf->slab_res removeAllAllocations];
            [buf->slab_res commit];
            [buf->slab_res endResidency];
            buf->slab_res = nil;
        } else if (ctx && buf->buf) {
            if (ctx->residency) {
                [ctx->residency removeAllocation:buf->buf];
                ctx->residency_dirty = true;
            }
            for (int b = 0; b < NUM_BANKS; ++b) {
                if (ctx->bank_res[b]) {
                    [ctx->bank_res[b] removeAllocation:buf->buf];
                    ctx->bank_dirty[b] = true;
                }
            }
        }
        buf->buf = nil;
        delete buf;
    }
}

void* mm_buf_contents(const MMBuffer* buf) {
    return buf ? buf->contents : nullptr;
}

uint64_t mm_buf_gpu_addr(const MMBuffer* buf) {
    return buf ? buf->gpu_addr : 0;
}

size_t mm_buf_size(const MMBuffer* buf) {
    return buf ? buf->size : 0;
}

int mm_residency_commit(MMContext* ctx) {
    if (!ctx) return -1;
    @autoreleasepool {
        if (ctx->residency_dirty) {
            [ctx->residency commit];
            [ctx->residency requestResidency];
            ctx->residency_dirty = false;
        }
        for (int b = 0; b < NUM_BANKS; ++b) {
            if (ctx->bank_dirty[b] && ctx->bank_res[b]) {
                [ctx->bank_res[b] commit];
                [ctx->bank_res[b] requestResidency];
                ctx->bank_dirty[b] = false;
            }
        }
        return 0;
    }
}

MMPipeline* mm_pipeline_create(MMContext* ctx, const char* fn_name) {
    if (!ctx || !ctx->library || !fn_name) return nullptr;
    @autoreleasepool {
        NSString* fnStr = [NSString stringWithUTF8String:fn_name];
        id<MTLFunction> fn = nil;
        for (int i = 0; i < ctx->num_libs && !fn; ++i) {
            if (ctx->libs[i]) fn = [ctx->libs[i] newFunctionWithName:fnStr];
        }
        if (!fn) {
            fprintf(stderr, "[metal] Function '%s' not found in metallib\n", fn_name);
            return nullptr;
        }
        NSError* err = nil;
        MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = fn;
        id<MTLComputePipelineState> pso = [ctx->device newComputePipelineStateWithDescriptor:desc
                                                                                     options:MTLPipelineOptionNone
                                                                                  reflection:nil
                                                                                       error:&err];
        if (!pso) {
            fprintf(stderr, "[metal] Pipeline '%s' build failed: %s\n",
                    fn_name, err ? err.localizedDescription.UTF8String : "unknown");
            return nullptr;
        }
        MMPipeline* out = new MMPipeline();
        out->pso = pso;
        out->max_threads = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
        out->simd_width = (uint32_t)pso.threadExecutionWidth;
        return out;
    }
}

int mm_pipelines_create_batch(MMContext* ctx, const char* const* fn_names, MMPipeline** out_pipes, uint32_t count) {
    if (!ctx || !ctx->library || !fn_names || !out_pipes || count == 0u) return -1;
    __block int failed = 0;
    dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
        MMPipeline* p = mm_pipeline_create(ctx, fn_names[i]);
        out_pipes[i] = p;
        if (!p) __sync_fetch_and_or(&failed, 1);
    });
    return failed ? -1 : 0;
}

void mm_pipeline_destroy(MMPipeline* pipe) {
    if (!pipe) return;
    @autoreleasepool {
        pipe->pso = nil;
        delete pipe;
    }
}

uint32_t mm_pipeline_max_threads(const MMPipeline* pipe) {
    return pipe ? pipe->max_threads : 0;
}

uint32_t mm_pipeline_simd_width(const MMPipeline* pipe) {
    return pipe ? pipe->simd_width : 0;
}

MMArgTable* mm_argtable_create(MMContext* ctx, uint32_t max_buffers) {
    if (!ctx) return nullptr;
    @autoreleasepool {
        MTL4ArgumentTableDescriptor* desc = [[MTL4ArgumentTableDescriptor alloc] init];
        desc.maxBufferBindCount = max_buffers;
        desc.maxTextureBindCount = 0;
        desc.maxSamplerStateBindCount = 0;
        desc.initializeBindings = YES;
        NSError* err = nil;
        id<MTL4ArgumentTable> at = [ctx->device newArgumentTableWithDescriptor:desc error:&err];
        if (!at) {
            fprintf(stderr, "[metal] newArgumentTableWithDescriptor failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return nullptr;
        }
        MMArgTable* out = new MMArgTable();
        out->table = at;
        return out;
    }
}

void mm_argtable_destroy(MMArgTable* at) {
    if (!at) return;
    @autoreleasepool {
        at->table = nil;
        delete at;
    }
}

void mm_argtable_set_addr(MMArgTable* at, uint32_t index, uint64_t gpu_addr) {
    if (!at || !at->table) return;
    [at->table setAddress:gpu_addr atIndex:index];
}

uint64_t mm_push_constants(MMContext* ctx, const void* data, size_t size) {
    if (!ctx || !ctx->const_buf || !data || size == 0) return 0;
    size_t aligned = (size + 255u) & ~((size_t)255u);
    size_t slot_base = (size_t)ctx->ring_idx * CONST_SLOT_SIZE;
    size_t slot_end  = slot_base + CONST_SLOT_SIZE;
    if (ctx->const_offset + aligned > slot_end) {
        fprintf(stderr, "[metal] FATAL: const ring slot %d overflow (%zu + %zu > %zu)\n",
                ctx->ring_idx, ctx->const_offset, aligned, slot_end);
        abort();
    }
    uint8_t* dst = (uint8_t*)ctx->const_buf->contents + ctx->const_offset;
    memcpy(dst, data, size);
    uint64_t addr = ctx->const_buf->gpu_addr + ctx->const_offset;
    ctx->const_offset += aligned;
    return addr;
}

int mm_cmd_begin(MMContext* ctx) {
    if (!ctx) return -1;
    @autoreleasepool {
        if (ctx->residency_dirty) {
            [ctx->residency commit];
            ctx->residency_dirty = false;
        }
        if (ctx->bank_dirty[ctx->active_bank] && ctx->bank_res[ctx->active_bank]) {
            [ctx->bank_res[ctx->active_bank] commit];
            ctx->bank_dirty[ctx->active_bank] = false;
        }
        ctx->ring_idx = (ctx->ring_idx + 1) % CMD_RING;
        ctx->cmd_id++;
        id<MTL4CommandAllocator> alloc = ctx->allocators[ctx->ring_idx];
        ctx->cmdbuf = ctx->cmdbufs[ctx->ring_idx];
        [alloc reset];
        [ctx->cmdbuf beginCommandBufferWithAllocator:alloc];
        ctx->const_offset = (size_t)ctx->ring_idx * CONST_SLOT_SIZE;
        return 0;
    }
}

int mm_enc_begin(MMContext* ctx) {
    if (!ctx) return -1;
    ctx->encoder = [ctx->cmdbuf computeCommandEncoder];
    return ctx->encoder ? 0 : -1;
}

void mm_enc_set_pipeline(MMContext* ctx, MMPipeline* pipe) {
    if (!ctx || !ctx->encoder || !pipe) return;
    [ctx->encoder setComputePipelineState:pipe->pso];
}

void mm_enc_set_argtable(MMContext* ctx, MMArgTable* at) {
    if (!ctx || !ctx->encoder || !at) return;
    [ctx->encoder setArgumentTable:at->table];
}

void mm_enc_set_tg_mem(MMContext* ctx, size_t bytes, uint32_t index) {
    if (!ctx || !ctx->encoder) return;
    [ctx->encoder setThreadgroupMemoryLength:bytes atIndex:index];
}

void mm_enc_barrier(MMContext* ctx) {
    if (!ctx || !ctx->encoder) return;
    [ctx->encoder barrierAfterEncoderStages:MTLStageDispatch
                        beforeEncoderStages:MTLStageDispatch
                          visibilityOptions:MTL4VisibilityOptionDevice];
}

void mm_enc_dispatch_tg(MMContext* ctx, uint32_t gx, uint32_t gy, uint32_t gz,
                        uint32_t tx, uint32_t ty, uint32_t tz) {
    if (!ctx || !ctx->encoder) return;
    [ctx->encoder dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
                 threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

void mm_enc_dispatch_tg_indirect(MMContext* ctx, uint64_t indirect_gpu_addr,
                                 uint32_t tx, uint32_t ty, uint32_t tz) {
    if (!ctx || !ctx->encoder || indirect_gpu_addr == 0) return;
    [ctx->encoder dispatchThreadgroupsWithIndirectBuffer:(MTLGPUAddress)indirect_gpu_addr
                                   threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

void mm_enc_dispatch_threads(MMContext* ctx, uint32_t gx, uint32_t gy, uint32_t gz,
                             uint32_t tx, uint32_t ty, uint32_t tz) {
    if (!ctx || !ctx->encoder) return;
    [ctx->encoder dispatchThreads:MTLSizeMake(gx, gy, gz)
            threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

void mm_enc_copy_buf(MMContext* ctx, MMBuffer* src, size_t src_off,
                     MMBuffer* dst, size_t dst_off, size_t size) {
    if (!ctx || !ctx->encoder || !src || !dst) return;
    [ctx->encoder copyFromBuffer:src->buf
                    sourceOffset:src_off
                        toBuffer:dst->buf
               destinationOffset:dst_off
                            size:size];
}

void mm_enc_end(MMContext* ctx) {
    if (!ctx || !ctx->encoder) return;
    [ctx->encoder endEncoding];
    ctx->encoder = nil;
}

uint64_t mm_cmd_submit_async(MMContext* ctx) {
    if (!ctx) return 0;
    @autoreleasepool {
        [ctx->cmdbuf endCommandBuffer];
        id<MTL4CommandBuffer> cbs[1] = { ctx->cmdbuf };
        int slot = ctx->ring_idx;
        dispatch_semaphore_t sem = ctx->slot_sems[slot];
        MTL4CommitOptions* opts = [[MTL4CommitOptions alloc] init];
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            if (fb.error != nil) {
                fprintf(stderr, "[metal] Async commit error: %s\n", fb.error.localizedDescription.UTF8String);
            }
            dispatch_semaphore_signal(sem);
        }];
        [ctx->queue commit:cbs count:1 options:opts];
        return (uint64_t)(slot + 1);
    }
}

int mm_cmd_wait_ticket(MMContext* ctx, uint64_t ticket) {
    if (!ctx || ticket == 0) return -1;
    int slot = (int)(ticket - 1);
    if (slot < 0 || slot >= CMD_RING) return -1;
    if (dispatch_semaphore_wait(ctx->slot_sems[slot], dispatch_time(DISPATCH_TIME_NOW, 60LL * NSEC_PER_SEC)) != 0) {
        fprintf(stderr, "[metal] FATAL: GPU feedback wait timeout (60s) on slot=%d\n", slot);
        return -1;
    }
    return 0;
}

void mm_set_qos_interactive(void) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    setpriority(PRIO_DARWIN_PROCESS, 0, 0);
}

int mm_cmd_submit_and_wait(MMContext* ctx, MMCommitTiming* timing) {
    if (!ctx) return -1;
    // Ultra-low-latency MTLSharedEvent spin-wait path (safe with 3-Bank Split-Queue Residency:
    // every bank <= 185 GiB, so commit + signalEvent <= 370 GiB << 480 GiB maxWired!).
    if (!timing) {
        [ctx->cmdbuf endCommandBuffer];
        id<MTL4CommandBuffer> cbs[1] = { ctx->cmdbuf };
        uint64_t target = ++ctx->event_counter;
        [ctx->queue commit:cbs count:1];
        [ctx->queue signalEvent:ctx->event value:target];
        uint64_t spin_start = monotonic_ns();
        while (ctx->event.signaledValue < target) {
            if ((monotonic_ns() - spin_start) > 15000000ULL) {
                if (![ctx->event waitUntilSignaledValue:target timeoutMS:60000]) {
                    fprintf(stderr, "[metal] FATAL: MTLSharedEvent wait timeout (60s)\n");
                    return -1;
                }
                break;
            }
            #if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
            #endif
        }
        return 0;
    }
    @autoreleasepool {
        uint64_t t0 = timing ? monotonic_ns() : 0;
        [ctx->cmdbuf endCommandBuffer];
        id<MTL4CommandBuffer> cbs[1] = { ctx->cmdbuf };

        __block uint64_t gpu_start = 0;
        __block uint64_t gpu_end = 0;
        __block int commit_status = 0;

        dispatch_semaphore_t sem = ctx->slot_sems[ctx->ring_idx];
        MTL4CommitOptions* opts = [[MTL4CommitOptions alloc] init];
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            if (fb.error != nil) {
                fprintf(stderr, "[metal] Commit error: %s\n", fb.error.localizedDescription.UTF8String);
                commit_status = -1;
            }
            if (timing) {
                gpu_start = (uint64_t)(fb.GPUStartTime * 1e9);
                gpu_end = (uint64_t)(fb.GPUEndTime * 1e9);
            }
            dispatch_semaphore_signal(sem);
        }];
        [ctx->queue commit:cbs count:1 options:opts];
        uint64_t t_after_sub = timing ? monotonic_ns() : 0;
        if (dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 60LL * NSEC_PER_SEC)) != 0) {
            fprintf(stderr, "[metal] FATAL: Commit feedback wait timeout (60s)\n");
            return -1;
        }
        if (timing) {
            timing->gpu_start_ns = gpu_start;
            timing->gpu_end_ns = gpu_end;
            timing->submit_ns = t_after_sub - t0;
            timing->wall_ns = monotonic_ns() - t0;
            timing->status = commit_status;
        }
        return commit_status;
    }
}

} // extern "C"
