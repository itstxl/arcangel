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
// values in `type`; slots whose base is null are skipped. The map (device memory) lets experts of different formats write one rank-ordered output.
void expert_matvec(sycl::queue & q, uint32_t type, const uint8_t * const * bases, size_t row_bytes, int cols,
                   int rows_e, int slots, const int8_t * xq, const float * xd, int x_slot_blocks, float * y,
                   const int32_t * map = nullptr, int x_div = 1);

// Prefill: many experts of one format pair in a launch. Entry e's `count` routed tokens are rows start.. of the input
// map and rows offset.. of the compact buffers. Offsets are multiples of row_align, so whole 8-row blocks can be stored.
struct ExpertGroup {
    static constexpr int capacity = 64, row_align = 8;
    struct Entry { const uint8_t * base; int start, offset, count, tile; };
    Entry entries[capacity]{};
    int size = 0;
    void append(const uint8_t * base, int start, int offset, int count) { entries[size++] = {base, start, offset, count, 0}; }
};
bool expert_tiles_supported(uint32_t type, int cols, int rows);
// dst row offset + j = src row in[start + j] as FP16, for every entry; `total` compact rows.
void gather_rows(sycl::queue & q, const ExpertGroup & group, int total, const float * src, const int32_t * in,
                 sycl::half * dst, int cols);
// y = W . x a compact row at a time through FP16 XMX, W decoded from its file layout in registers. With `activate`,
// y = max(0, 16 tanh(z / 16))^2 of it. x and y are 64-byte aligned with cols and rows multiples of 256.
void expert_tiles(sycl::queue & q, uint32_t type, ExpertGroup group, size_t row_bytes, int cols, int rows,
                  const sycl::half * x, sycl::half * y, bool activate);

// A chunk of the recurrent layers' state update (state: value columns of key_width floats). a / b: decay and write
// coefficients of every (token, group) and (token, step, group), already through their activations.
struct RecurrentChunk {
    const float * query, * key, * value, * decay, * write, * gate;
    float * state, * out;
    int groups, count;
};
void recurrent_chunk(sycl::queue & q, const RecurrentChunk & c);

}  // namespace ink::mistral5
