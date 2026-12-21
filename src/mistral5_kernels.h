// Decode kernels for Mistral 5 Nano's routed experts: int8 activations (per 32 values) and DP4A over the experts'
// file layouts, every routed expert of a layer in one launch.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace ink::mistral5 {

// The formats expert_matvec handles.
bool expert_kernel_supported(uint32_t type);

// xq / xd = int8 values and scales of x, per 32 values (n a multiple of 32); with `activate`, of
// max(0, 16 tanh(x / 16))^2 instead (the experts' activation, fused into the down projection's input).
void quantize_blocks(sycl::queue & q, const float * x, int n, int8_t * xq, float * xd, bool activate);

// y[o * rows_e + r] = row r of the matrix at bases[s] . x_o, with o = map[s] (s without a map) and x_o the int8
// input at block offset (o / x_div) * x_slot_blocks (0: all slots share one input; x_div: slots an input). Matrices are `rows_e` rows of `cols`
// values in `type`. The map (device memory) lets experts of different formats write one rank-ordered output.
void expert_matvec(sycl::queue & q, uint32_t type, const uint8_t * const * bases, size_t row_bytes, int cols,
                   int rows_e, int slots, const int8_t * xq, const float * xd, int x_slot_blocks, float * y,
                   const int32_t * map = nullptr, int x_div = 1);

// An in-flight bank can run several matrices per kernel. start indexes
// the routing map, offset indexes the compact intermediate activations.
struct ExpertGroup {
    static constexpr int capacity = 16, threshold = 8, tile_size = 64;
    struct Entry { const uint8_t * base; int start, offset, count, tile; };
    Entry entries[capacity]{};
    int tiles = 0, size = 0;
    void append(const uint8_t * base, int start, int offset, int count) {
        entries[size++] = {base, start, offset, count, tiles};
        tiles += (count + tile_size - 1) / tile_size;
    }
};
void expert_group(sycl::queue &, uint32_t type, ExpertGroup group, size_t rb, int cols, int rows,
                  const int32_t * in, const int32_t * out, const int8_t * xq, const float * xd, float * y);

// Prefill: one expert's matrix (rows of `cols` values at base) for `count` routed tokens: y[out[j] * rows + r] =
// row r . x_in[j], x_i the int8 input at block offset i * cols / 32 (in / out in device memory; nullptr: j).
void expert_tokens(sycl::queue & q, uint32_t type, const uint8_t * base, size_t row_bytes, int cols, int rows, int count,
                   const int32_t * in, const int32_t * out, const int8_t * xq, const float * xd, float * y);

}  // namespace ink::mistral5
