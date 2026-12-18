// Standalone Metal test to reproduce physical storage buffer store bug.
// Compile: clang++ -std=c++17 -framework Metal -framework Foundation -o metal_phys_ptr_test metal_phys_ptr_test.mm
// Run:     ./metal_phys_ptr_test

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static const char *kMSL_ConstStore = R"(
#include <metal_stdlib>
using namespace metal;
struct Wrapper { int _m0; };
struct Shape { int _m0; int _m1; };
struct ArrayDesc { Shape _m0; char _m1_pad[8]; ulong _m1; };
struct args_t { ArrayDesc _m0; };
kernel void main0(constant args_t& args [[buffer(0)]],
                  uint3 gid [[thread_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]])
{
    int idx = int(gid.x);
    int total_invocs = int(nwg.x * 128u);
    for (int t = idx; t < 28; ) {
        int row_raw = t / 7;
        int row = row_raw - int(((t < 0) && (t != 0)) && ((row_raw * 7) != t));
        (reinterpret_cast<device Wrapper*>(args._m0._m1 + ulong(((row * args._m0._m0._m1) + (t - (row * 7))) << 2)))->_m0 = 99;
        t += total_invocs;
    }
}
)";

static const char *kMSL_IdxStore = R"(
#include <metal_stdlib>
using namespace metal;
struct Wrapper { int _m0; };
struct Shape { int _m0; int _m1; };
struct ArrayDesc { Shape _m0; char _m1_pad[8]; ulong _m1; };
struct args_t { ArrayDesc _m0; };
kernel void main0(constant args_t& args [[buffer(0)]],
                  uint3 gid [[thread_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]])
{
    int idx = int(gid.x);
    int total_invocs = int(nwg.x * 128u);
    for (int t = idx; t < 28; ) {
        int row_raw = t / 7;
        int row = row_raw - int(((t < 0) && (t != 0)) && ((row_raw * 7) != t));
        int col = t - (row * 7);
        (reinterpret_cast<device Wrapper*>(args._m0._m1 + ulong(((row * args._m0._m0._m1) + col) << 2)))->_m0 = (row * 100) + col;
        t += total_invocs;
    }
}
)";

static const char *kMSL_ConstStore_NoStruct = R"(
#include <metal_stdlib>
using namespace metal;
struct Shape { int _m0; int _m1; };
struct ArrayDesc { Shape _m0; char _m1_pad[8]; ulong _m1; };
struct args_t { ArrayDesc _m0; };
kernel void main0(constant args_t& args [[buffer(0)]],
                  uint3 gid [[thread_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]])
{
    int idx = int(gid.x);
    int total_invocs = int(nwg.x * 128u);
    for (int t = idx; t < 28; ) {
        int row_raw = t / 7;
        int row = row_raw - int(((t < 0) && (t != 0)) && ((row_raw * 7) != t));
        *reinterpret_cast<device int*>(args._m0._m1 + ulong(((row * args._m0._m0._m1) + (t - (row * 7))) << 2)) = 99;
        t += total_invocs;
    }
}
)";

static const char *kMSL_ConstStore_VolatileInt = R"(
#include <metal_stdlib>
using namespace metal;
struct Shape { int _m0; int _m1; };
struct ArrayDesc { Shape _m0; char _m1_pad[8]; ulong _m1; };
struct args_t { ArrayDesc _m0; };
kernel void main0(constant args_t& args [[buffer(0)]],
                  uint3 gid [[thread_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]])
{
    int idx = int(gid.x);
    int total_invocs = int(nwg.x * 128u);
    for (int t = idx; t < 28; ) {
        int row_raw = t / 7;
        int row = row_raw - int(((t < 0) && (t != 0)) && ((row_raw * 7) != t));
        *reinterpret_cast<volatile device int*>(args._m0._m1 + ulong(((row * args._m0._m0._m1) + (t - (row * 7))) << 2)) = 99;
        t += total_invocs;
    }
}
)";

// Simple 1D-style addressing: base + t*4 (no row/col decomposition)
static const char *kMSL_ConstStore_Linear = R"(
#include <metal_stdlib>
using namespace metal;
struct Wrapper { int _m0; };
struct Shape { int _m0; int _m1; };
struct ArrayDesc { Shape _m0; char _m1_pad[8]; ulong _m1; };
struct args_t { ArrayDesc _m0; };
kernel void main0(constant args_t& args [[buffer(0)]],
                  uint3 gid [[thread_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]])
{
    int idx = int(gid.x);
    int total_invocs = int(nwg.x * 128u);
    for (int t = idx; t < 28; ) {
        (reinterpret_cast<device Wrapper*>(args._m0._m1 + ulong(t << 2)))->_m0 = 99;
        t += total_invocs;
    }
}
)";

// Store row index (value depends on row but not col — FAILS in Quadrants)
static const char *kMSL_RowStore = R"(
#include <metal_stdlib>
using namespace metal;
struct Wrapper { int _m0; };
struct Shape { int _m0; int _m1; };
struct ArrayDesc { Shape _m0; char _m1_pad[8]; ulong _m1; };
struct args_t { ArrayDesc _m0; };
kernel void main0(constant args_t& args [[buffer(0)]],
                  uint3 gid [[thread_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]])
{
    int idx = int(gid.x);
    int total_invocs = int(nwg.x * 128u);
    for (int t = idx; t < 28; ) {
        int row_raw = t / 7;
        int row = row_raw - int(((t < 0) && (t != 0)) && ((row_raw * 7) != t));
        (reinterpret_cast<device Wrapper*>(args._m0._m1 + ulong(((row * args._m0._m0._m1) + (t - (row * 7))) << 2)))->_m0 = row;
        t += total_invocs;
    }
}
)";

#pragma pack(push, 1)
typedef struct {
    int32_t shape0;
    int32_t shape1;
    char pad[8];
    uint64_t ptr;
} ArgsBuffer;
#pragma pack(pop)

static int run_test(id<MTLDevice> device, id<MTLCommandQueue> queue,
                    const char *name, const char *mslSource,
                    int rows, int cols, int expected_const,
                    bool use_resource) {
    NSError *err = nil;
    NSString *src = [NSString stringWithUTF8String:mslSource];

    MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
    const char *version = std::getenv("PROBE_MSL_VERSION");
    options.languageVersion = version && std::string(version) == "3.0" ? MTLLanguageVersion3_0 : MTLLanguageVersion3_2;
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:options error:&err];
    [options release];
    if (!lib) {
        printf("  %-40s COMPILE ERROR: %s\n", name,
               [[err localizedDescription] UTF8String]);
        return -1;
    }
    id<MTLFunction> func = [lib newFunctionWithName:@"main0"];
    id<MTLComputePipelineState> pso =
        [device newComputePipelineStateWithFunction:func error:&err];
    if (!pso) {
        printf("  %-40s PSO ERROR: %s\n", name,
               [[err localizedDescription] UTF8String]);
        return -1;
    }

    int total = rows * cols;
    size_t data_bytes = total * sizeof(int32_t);

    id<MTLBuffer> dataBuf = [device newBufferWithLength:data_bytes
                                               options:MTLResourceStorageModeShared];
    memset(dataBuf.contents, 0, data_bytes);

    ArgsBuffer args;
    args.shape0 = rows;
    args.shape1 = cols;
    memset(args.pad, 0, sizeof(args.pad));
    args.ptr = dataBuf.gpuAddress;

    id<MTLBuffer> argsBuf = [device newBufferWithLength:sizeof(ArgsBuffer)
                                               options:MTLResourceStorageModeShared];
    memcpy(argsBuf.contents, &args, sizeof(args));

    int group_size = 128;
    int num_groups = (total + group_size - 1) / group_size;

    id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [cmdBuf computeCommandEncoder];
    [encoder setComputePipelineState:pso];
    [encoder setBuffer:argsBuf offset:0 atIndex:0];

    if (use_resource) {
        [encoder useResource:dataBuf
                       usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    }

    [encoder dispatchThreadgroups:MTLSizeMake(num_groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(group_size, 1, 1)];
    [encoder endEncoding];
    [cmdBuf commit];
    [cmdBuf waitUntilCompleted];

    int32_t *result = (int32_t *)dataBuf.contents;
    int correct = 0, wrong = 0;
    int first_wrong_idx = -1;

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            int idx = i * cols + j;
            int expected;
            if (expected_const >= 0) expected = expected_const;
            else if (expected_const == -1) expected = i * 100 + j;
            else expected = i; // -2: row index only
            if (result[idx] == expected) correct++;
            else { if (first_wrong_idx < 0) first_wrong_idx = idx; wrong++; }
        }
    }

    printf("  %-40s %s  (%d/%d", name, wrong == 0 ? "PASS" : "FAIL",
           correct, total);
    if (wrong > 0)
        printf(", wrong[%d]=%d", first_wrong_idx, result[first_wrong_idx]);
    printf(")\n");

    if (wrong > 0 && total <= 32) {
        printf("    raw: [");
        for (int i = 0; i < total; i++) {
            if (i > 0) printf(", ");
            printf("%d", result[i]);
        }
        printf("]\n");
    }

    return wrong == 0 ? 0 : 1;
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { printf("No Metal device.\n"); return 1; }
        printf("Device: %s\n\n", [[device name] UTF8String]);
        id<MTLCommandQueue> queue = [device newCommandQueue];

        printf("=== 4x7 array, 28 elements, workgroup=128, 1 group ===\n");
        run_test(device, queue, "const 99 (struct wrapper)",        kMSL_ConstStore,         4, 7, 99, true);
        run_test(device, queue, "idx i*100+j (struct wrapper)",     kMSL_IdxStore,           4, 7, -1, true);
        run_test(device, queue, "const 99 (no struct, device int*)",kMSL_ConstStore_NoStruct,4, 7, 99, true);
        run_test(device, queue, "const 99 (volatile device int*)",  kMSL_ConstStore_VolatileInt, 4, 7, 99, true);
        run_test(device, queue, "const 99 (linear addr, no row/col)", kMSL_ConstStore_Linear, 4, 7, 99, true);
        run_test(device, queue, "row index (struct wrapper)",       kMSL_RowStore,           4, 7, -2, true);
        run_test(device, queue, "const 99 (no useResource)",        kMSL_ConstStore,         4, 7, 99, false);
        printf("\n=== Additional variants ===\n");

        // Const store but with col computed and used only in address (not value)
        static const char *kMSL_ConstStore_ColVar = R"(
#include <metal_stdlib>
using namespace metal;
struct Wrapper { int _m0; };
struct Shape { int _m0; int _m1; };
struct ArrayDesc { Shape _m0; char _m1_pad[8]; ulong _m1; };
struct args_t { ArrayDesc _m0; };
kernel void main0(constant args_t& args [[buffer(0)]],
                  uint3 gid [[thread_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]])
{
    int idx = int(gid.x);
    int total_invocs = int(nwg.x * 128u);
    for (int t = idx; t < 28; ) {
        int row_raw = t / 7;
        int row = row_raw - int(((t < 0) && (t != 0)) && ((row_raw * 7) != t));
        int col = t - (row * 7);
        (reinterpret_cast<device Wrapper*>(args._m0._m1 + ulong(((row * args._m0._m0._m1) + col) << 2)))->_m0 = 99;
        t += total_invocs;
    }
}
)";
        run_test(device, queue, "const 99 (col var in addr only)",
                 kMSL_ConstStore_ColVar, 4, 7, 99, true);

        // Use t directly as linear index for address (but still compute row for value)
        static const char *kMSL_ConstStore_LinearAddr = R"(
#include <metal_stdlib>
using namespace metal;
struct Wrapper { int _m0; };
struct Shape { int _m0; int _m1; };
struct ArrayDesc { Shape _m0; char _m1_pad[8]; ulong _m1; };
struct args_t { ArrayDesc _m0; };
kernel void main0(constant args_t& args [[buffer(0)]],
                  uint3 gid [[thread_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]])
{
    int idx = int(gid.x);
    int total_invocs = int(nwg.x * 128u);
    for (int t = idx; t < 28; ) {
        (reinterpret_cast<device Wrapper*>(args._m0._m1 + ulong(t << 2)))->_m0 = 99;
        t += total_invocs;
    }
}
)";
        run_test(device, queue, "const 99 (linear t<<2, struct)",
                 kMSL_ConstStore_LinearAddr, 4, 7, 99, true);

        // Row/col decomposition but use simple row*cols+col (no runtime stride)
        static const char *kMSL_ConstStore_HardcodedStride = R"(
#include <metal_stdlib>
using namespace metal;
struct Wrapper { int _m0; };
struct Shape { int _m0; int _m1; };
struct ArrayDesc { Shape _m0; char _m1_pad[8]; ulong _m1; };
struct args_t { ArrayDesc _m0; };
kernel void main0(constant args_t& args [[buffer(0)]],
                  uint3 gid [[thread_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]])
{
    int idx = int(gid.x);
    int total_invocs = int(nwg.x * 128u);
    for (int t = idx; t < 28; ) {
        int row_raw = t / 7;
        int row = row_raw - int(((t < 0) && (t != 0)) && ((row_raw * 7) != t));
        int col = t - (row * 7);
        (reinterpret_cast<device Wrapper*>(args._m0._m1 + ulong(((row * 7) + col) << 2)))->_m0 = 99;
        t += total_invocs;
    }
}
)";
        run_test(device, queue, "const 99 (hardcoded stride=7)",
                 kMSL_ConstStore_HardcodedStride, 4, 7, 99, true);

        // Row/col but use device int* with runtime stride, const store, col var extracted
        static const char *kMSL_ConstStore_DevicePtr = R"(
#include <metal_stdlib>
using namespace metal;
struct Shape { int _m0; int _m1; };
struct ArrayDesc { Shape _m0; char _m1_pad[8]; ulong _m1; };
struct args_t { ArrayDesc _m0; };
kernel void main0(constant args_t& args [[buffer(0)]],
                  uint3 gid [[thread_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]])
{
    int idx = int(gid.x);
    int total_invocs = int(nwg.x * 128u);
    device int* base = reinterpret_cast<device int*>(args._m0._m1);
    for (int t = idx; t < 28; ) {
        int row_raw = t / 7;
        int row = row_raw - int(((t < 0) && (t != 0)) && ((row_raw * 7) != t));
        int col = t - (row * 7);
        base[row * args._m0._m0._m1 + col] = 99;
        t += total_invocs;
    }
}
)";
        run_test(device, queue, "const 99 (base[row*stride+col])",
                 kMSL_ConstStore_DevicePtr, 4, 7, 99, true);

        printf("\n");
    }
    return 0;
}
