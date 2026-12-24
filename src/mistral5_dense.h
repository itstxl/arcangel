#pragma once

#include "weight_ops.h"

namespace ink::mistral5 {

// A dense matrix in linear 4 bits. Rows go in tiles of 16 (a sub-group lane each), columns in blocks of 32 values:
//   codes:  [tile][block][m = 0..3][row]   dwords, value 4 m + j of the block in the low nibble of byte j and value
//           16 + 4 m + j in the high one, two's complement
//   scales: [tile][superblock of 256 values]{ int8 [block 0..7][half][row], f16 [row] }
// value = code * int8 scale * f16 scale. Signed scales, so whichever side of zero reaches further gets the -8.
constexpr uint32_t linear4_type = 2024;
constexpr int linear4_tile = 16;
constexpr size_t linear4_codes(int rows, int cols) { return (size_t) rows * cols / 2; }
constexpr size_t linear4_scales(int rows, int cols) { return (size_t) rows * (cols / 256) * 18; }
inline bool linear4_fits(int rows, int cols) { return cols % 256 == 0 && cols <= 16384 && rows % linear4_tile == 0; }

// Q8_0 rows (34-byte blocks) into the two planes.
void linear4_quantize(sycl::queue & q, const uint8_t * src, uint8_t * codes, uint8_t * scales, int rows, int cols);
// The matrix as half floats, row after row.
void linear4_unpack(sycl::queue & q, const uint8_t * codes, const uint8_t * scales, sycl::half * out, int rows, int cols);
// Matrices over the same count input rows (up to 8: one launch; more: XMX, a launch
// each after one rounding), segment i writing token t's rows at y + t * rows.
sycl::event linear4_multi(sycl::queue & q, const DenseSegment * segments, int n, int cols, const float * x, int count);

// A router (rows a multiple of 16, cols of 256) whose float weights are all bf16 values, as those: tiles of 16 rows,
// [tile][column][row]. router_fits checks the values.
bool router_fits(const float * w, int rows, int cols);
void router_pack(sycl::queue & q, const float * src, uint16_t * dst, int rows, int cols);
void router_unpack(sycl::queue & q, const uint16_t * src, float * dst, int rows, int cols);
// For each of count (up to 8) inputs: p = sigmoid(row . x) into raw (unless null), and (logits ? row . x : p) + bias
// into rank. One pass over the weights.
sycl::event router_scores(sycl::queue & q, const uint16_t * w, const float * bias, const float * x, int rows, int cols,
                          int count, bool logits, float * raw, float * rank);

}
