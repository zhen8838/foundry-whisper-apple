// Self-attention core of one Whisper encoder layer on the GPU.
//
// Each channel has pitch contiguous fp16 positions. The layer's [1,1280,12,128]
// layout flattens (h,w) to h*128+w within each channel. Each K/V block stays within
// the valid tokens; the fused dispatch writes zero for queries past the last token.
//
// T is the arithmetic type of the score, probability and output fragments; the row
// statistics (max, sum) are float.
#include <metal_stdlib>
using namespace metal;
#include "shape.h"

constant constexpr uint D = 64;         // head dimension
constant constexpr uint LD = kKeys + 4;  // row pitch of a staged block; the padding spreads rows over banks
constant constexpr uint kLoads = D * kKeys / 4 / (32 * kSimdgroups);  // half4 per thread per staged block
constant constexpr float kMasked = -HALF_MAX;  // finite stand-in for -inf: fast math assumes finite values

template <typename T> using frag = simdgroup_matrix<T, 8, 8>;

// The two elements a lane holds in an 8x8 fragment: row (lane / 16) * 4 + (lane / 2) % 4,
// columns col(lane) and col(lane) + 1.
template <typename T> thread vec<T, 2> &elems(thread frag<T> &m) {
    return *reinterpret_cast<thread vec<T, 2> *>(&m.thread_elements());
}

uint col(uint lane) { return ((lane >> 3) & 1) * 4 + (lane & 1) * 2; }

// Reduces a per-row value over the four lanes that share the row.
float row_max(float x) {
    x = max(x, simd_shuffle_xor(x, 1));
    return max(x, simd_shuffle_xor(x, 8));
}

float row_sum(float x) {
    x += simd_shuffle_xor(x, 1);
    return x + simd_shuffle_xor(x, 8);
}

// What one run of the key-block loop computes.
enum Pass : uint {
    kFused,   // scores, online softmax and probabilities · V in one dispatch
    kScores,  // unscaled scores, written to the score buffer
    kProbsV,  // probabilities read from the score buffer, times V
};

// Grid: (query blocks of kRows * kSimdgroups, heads). Each simdgroup owns kRows queries and
// walks all keys in blocks of kKeys; the threadgroup stages each K/V block in threadgroup
// memory while the next block is already loading into registers.
template <typename T, Pass P>
kernel void attention(device const half *q [[buffer(0)]], device const half *k [[buffer(1)]],
                      device const half *v [[buffer(2)]], device half *o [[buffer(3)]],
                      constant Shape &s [[buffer(4)]], device T *scores [[buffer(5)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint tid [[thread_index_in_threadgroup]]) {
    constexpr bool uses_k = P != kProbsV, uses_v = P != kScores;
    threadgroup half ks[D * LD], vs[D * LD];
    const uint head = group.y * D * s.pitch;
    // The last query block of a range is moved back to end at q_end; it overlaps its
    // predecessor, which writes the same values.
    const uint i0 = min(s.q_begin + (group.x * kSimdgroups + sg) * kRows, s.q_end - kRows);
    device T *score_rows = scores + (group.y * s.tokens + i0) * s.pitch;

    frag<half> qf[D / 8];  // Q, read transposed from Qᵀ
    if (uses_k)
        for (uint d = 0; d < D / 8; ++d)
            simdgroup_load(qf[d], q + head + d * 8 * s.pitch + i0, s.pitch, 0, true);
    frag<T> of[D / 8];
    for (uint d = 0; d < D / 8; ++d)
        of[d] = make_filled_simdgroup_matrix<T, 8, 8>(0);
    float m = kMasked, l = 0;

    // Thread tid moves the half4 number tid + n * 32 * kSimdgroups of a D x kKeys block.
    auto row_of = [&](uint n) { return (tid + n * 32 * kSimdgroups) / (kKeys / 4); };
    auto col_of = [&](uint n) { return (tid + n * 32 * kSimdgroups) % (kKeys / 4) * 4; };
    half4 kr[kLoads], vr[kLoads];
    auto fetch = [&](uint j0) {
        for (uint n = 0; n < kLoads; ++n) {
            const uint at = head + row_of(n) * s.pitch + j0 + col_of(n);
            if (uses_k)
                kr[n] = *(device const half4 *)(k + at);
            if (uses_v)
                vr[n] = *(device const half4 *)(v + at);
        }
    };
    // The last block is moved back to end at the last key.
    auto block_start = [&](uint b) { return min(b * kKeys, s.tokens - kKeys); };

    fetch(0);
    for (uint b = 0; b * kKeys < s.tokens; ++b) {
        const uint j0 = block_start(b);
        const uint seen = b * kKeys - j0;  // leading keys of this block already counted
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint n = 0; n < kLoads; ++n) {
            const uint at = row_of(n) * LD + col_of(n);
            if (uses_k)
                *(threadgroup half4 *)(ks + at) = kr[n];
            if (uses_v)
                *(threadgroup half4 *)(vs + at) = vr[n];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((b + 1) * kKeys < s.tokens)
            fetch(block_start(b + 1));

        frag<T> sf[kKeys / 8];
        if (uses_k) {
            for (uint c = 0; c < kKeys / 8; ++c)
                sf[c] = make_filled_simdgroup_matrix<T, 8, 8>(0);
            for (uint d = 0; d < D / 8; ++d)
                for (uint c = 0; c < kKeys / 8; ++c) {
                    frag<half> kf;
                    simdgroup_load(kf, ks + d * 8 * LD + c * 8, LD);
                    simdgroup_multiply_accumulate(sf[c], qf[d], kf, sf[c]);
                }
        }
        if (P == kScores) {
            for (uint c = 0; c < kKeys / 8; ++c)
                simdgroup_store(sf[c], score_rows + j0 + c * 8, s.pitch);
            continue;
        }
        if (P == kProbsV)
            for (uint c = 0; c < kKeys / 8; ++c) {
                simdgroup_load(sf[c], score_rows + j0 + c * 8, s.pitch);
                const uint j = c * 8 + col(lane);
                elems(sf[c]) = select(elems(sf[c]), vec<T, 2>(0), bool2(j < seen, j + 1 < seen));
            }
        if (P == kFused) {
            float block_max = kMasked;
            for (uint c = 0; c < kKeys / 8; ++c) {
                thread vec<T, 2> &e = elems(sf[c]);
                const uint j = c * 8 + col(lane);
                e = select(e, vec<T, 2>(kMasked), bool2(j < seen, j + 1 < seen));
                block_max = max(block_max, float(max(e.x, e.y)));
            }
            const float m_new = max(m, row_max(block_max) * s.scale);
            float sum = 0;
            for (uint c = 0; c < kKeys / 8; ++c) {
                thread vec<T, 2> &e = elems(sf[c]);
                e = exp2(e * T(s.scale) - T(m_new));
                sum += float(e.x) + float(e.y);
            }
            const float alpha = exp2(m - m_new);
            l = l * alpha + row_sum(sum);
            m = m_new;
            for (uint d = 0; d < D / 8; ++d)
                elems(of[d]) *= T(alpha);
        }
        // O += P · V, reading V fragments transposed from the staged Vᵀ block.
        for (uint d = 0; d < D / 8; ++d)
            for (uint c = 0; c < kKeys / 8; ++c) {
                frag<half> vf;
                simdgroup_load(vf, vs + d * 8 * LD + c * 8, LD, 0, true);
                simdgroup_multiply_accumulate(of[d], sf[c], vf, of[d]);
            }
    }
    if (P == kScores)
        return;
    const float inv_l = P == kFused ? 1 / l : 1;
    const uint row = (lane / 16) * 4 + (lane / 2) % 4;
    for (uint d = 0; d < D / 8; ++d) {
        frag<half> h;
        if (P == kFused && i0 + row >= s.tokens)
            elems(h) = half2(0);
        else
            elems(h) = vec<half, 2>(vec<float, 2>(elems(of[d])) * inv_l);
        simdgroup_store(h, o + head + d * 8 * s.pitch + i0, s.pitch, 0, true);
    }
}

template [[host_name("fused_float")]] [[kernel]] decltype(attention<float, kFused>) attention<float, kFused>;
