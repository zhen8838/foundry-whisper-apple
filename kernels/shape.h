// Kernel arguments and tile sizes shared by attn.metal and main.mm.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

struct Shape {
    uint tokens;
    uint pitch;    // elements between two channel rows of a feature map
    uint q_begin;  // first query of this dispatch
    uint q_end;    // one past the last query of this dispatch
    float scale;   // softmax scale times log2(e): probabilities are exp2(scale * q·k - max)
};

enum : uint {
    kRows = 8,        // queries per simdgroup: one row of 8x8 fragments
    kSimdgroups = 4,  // simdgroups per threadgroup; they share each staged key block
    kKeys = 16,       // keys per block staged in threadgroup memory
};
