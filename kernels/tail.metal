#include <metal_stdlib>
using namespace metal;

constant constexpr uint Channels = 1280;
constant constexpr uint Tokens = 1500;
#ifndef TAIL_INPUT_PITCH
#define TAIL_INPUT_PITCH 1536
#endif
#ifndef TAIL_OUTPUT_PITCH
#define TAIL_OUTPUT_PITCH 1500
#endif
constant constexpr uint Tile = 32;
constant constexpr uint Parts = 8;

kernel void tail_norm(device const half *input [[buffer(0)]], device half *output [[buffer(1)]],
                      device const float *parameters [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
                      uint2 local [[thread_position_in_threadgroup]]) {
    threadgroup float2 partial[Parts][Tile];
    threadgroup float2 stats[Tile];
    uint token = group.x * Tile + local.x;
    uint column = min(token, Tokens - 1);
    float origin = input[column];
    float2 sums = 0;
    for (uint channel = local.y; channel < Channels; channel += Parts) {
        float centered = float(input[channel * TAIL_INPUT_PITCH + column]) - origin;
        sums += float2(centered, centered * centered);
    }
    partial[local.y][local.x] = sums;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local.y == 0) {
        for (uint part = 1; part < Parts; ++part)
            sums += partial[part][local.x];
        float2 moments = sums / float(Channels);
        float variance = max(0.0f, fma(-moments.x, moments.x, moments.y));
        stats[local.x] = float2(moments.x, rsqrt(variance + parameters[3 * Channels]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (token >= Tokens) return;
    float2 normalization = stats[local.x];
    for (uint channel = local.y; channel < Channels; channel += Parts) {
        uint input_offset = channel * TAIL_INPUT_PITCH + column;
        uint output_offset = channel * TAIL_OUTPUT_PITCH + column;
        half normalized = half(((float(input[input_offset]) - origin) - normalization.x) * normalization.y);
        output[output_offset] = half(fma(float(normalized) - parameters[2 * Channels + channel],
                                         parameters[channel], parameters[Channels + channel]));
    }
}

