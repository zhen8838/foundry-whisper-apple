#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstring>
#include <memory>

namespace {
struct Device {
    id<MTLDevice> gpu;
    id<MTLLibrary> library;
    id<MTLCommandQueue> queue;
};

struct Buffer {
    IOSurfaceRef surface = nullptr;
    id<MTLBuffer> buffer;

    ~Buffer() {
        buffer = nil;
        if (surface) CFRelease(surface);
    }
};

}

extern "C" void *metal_device(const char *path) {
    @autoreleasepool {
        auto device = std::make_unique<Device>();
        device->gpu = MTLCreateSystemDefaultDevice();
        auto url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        NSError *error = nil;
        device->library = [device->gpu newLibraryWithURL:url error:&error];
        device->queue = [device->gpu newCommandQueue];
        if (!device->queue || !device->library) {
            NSLog(@"Whisper Metal device: %@", error);
            return nullptr;
        }
        return device.release();
    }
}

extern "C" void metal_device_destroy(Device *device) { delete device; }

extern "C" void *metal_pipeline(Device *device, const char *name) {
    @autoreleasepool {
        auto function = [device->library newFunctionWithName:[NSString stringWithUTF8String:name]];
        NSError *error = nil;
        id<MTLComputePipelineState> pipeline = function
            ? [device->gpu newComputePipelineStateWithFunction:function error:&error] : nil;
        if (!pipeline) NSLog(@"Whisper Metal pipeline %s: %@", name, error);
        return (__bridge_retained void *)pipeline;
    }
}

extern "C" void metal_pipeline_destroy(void *pipeline) { CFRelease(pipeline); }

extern "C" void *metal_buffer(Device *device, size_t bytes, bool shared_surface, uint32_t *surface_id) {
    @autoreleasepool {
        auto buffer = std::make_unique<Buffer>();
        const auto mode = MTLResourceStorageModeShared;
        if (shared_surface) {
            const size_t page = 16384;
            const size_t padded = (bytes + page - 1) / page * page;
            NSDictionary *properties = @{
                (__bridge NSString *)kIOSurfaceWidth : @(padded),
                (__bridge NSString *)kIOSurfaceHeight : @1,
                (__bridge NSString *)kIOSurfaceBytesPerElement : @1,
                (__bridge NSString *)kIOSurfaceBytesPerRow : @(padded),
                (__bridge NSString *)kIOSurfaceAllocSize : @(padded),
                (__bridge NSString *)kIOSurfacePixelFormat : @0,
            };
            buffer->surface = IOSurfaceCreate((__bridge CFDictionaryRef)properties);
            if (!buffer->surface) return nullptr;
            auto base = IOSurfaceGetBaseAddress(buffer->surface);
            if (!base || reinterpret_cast<uintptr_t>(base) % page || IOSurfaceGetAllocSize(buffer->surface) < padded)
                return nullptr;
            buffer->buffer = [device->gpu newBufferWithBytesNoCopy:base length:padded options:mode deallocator:nil];
            if (buffer->buffer.contents != base) return nullptr;
            *surface_id = IOSurfaceGetID(buffer->surface);
        } else {
            buffer->buffer = [device->gpu newBufferWithLength:bytes options:mode];
        }
        return buffer->buffer ? buffer.release() : nullptr;
    }
}

extern "C" void metal_buffer_destroy(Buffer *buffer) { delete buffer; }

extern "C" int metal_copy(Buffer *buffer, void *host, size_t bytes, bool write) {
    if (bytes > buffer->buffer.length) return 1;
    auto flags = static_cast<IOSurfaceLockOptions>(write ? 0 : kIOSurfaceLockReadOnly);
    if (buffer->surface && IOSurfaceLock(buffer->surface, flags, nullptr) != kIOReturnSuccess) return 1;
    void *data = buffer->buffer.contents;
    if (write) std::memcpy(data, host, bytes);
    else std::memcpy(host, data, bytes);
    return buffer->surface && IOSurfaceUnlock(buffer->surface, flags, nullptr) != kIOReturnSuccess;
}

extern "C" int metal_run(Device *device, void *state, Buffer *const *buffers, uint32_t count,
                         const void *params, size_t params_bytes, const uint32_t *dims, uint64_t *gpu_ns) {
    @autoreleasepool {
        auto command = [device->queue commandBuffer];
        auto encoder = [command computeCommandEncoder];
        if (!encoder) return 1;
        [encoder setComputePipelineState:(__bridge id<MTLComputePipelineState>)state];
        for (uint32_t i = 0; i < count; ++i)
            [encoder setBuffer:buffers[i]->buffer offset:0 atIndex:i];
        if (params_bytes) [encoder setBytes:params length:params_bytes atIndex:count];
        [encoder dispatchThreadgroups:MTLSizeMake(dims[0], dims[1], dims[2])
                threadsPerThreadgroup:MTLSizeMake(dims[3], dims[4], dims[5])];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"Whisper Metal dispatch: %@", command.error);
            return 2;
        }
        const double elapsed = command.GPUEndTime - command.GPUStartTime;
        if (!std::isfinite(elapsed) || elapsed <= 0) return 3;
        *gpu_ns = std::llround(elapsed * 1e9);
        return 0;
    }
}

