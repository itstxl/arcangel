#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace ink {

struct W;

// Multiply a packed GGML matrix by contiguous input rows. Indexing permits experts to read only the
// tokens routed to them and to write directly to their positions in the routed batch.
void packed_matvec(sycl::queue & q, uint32_t type, const uint8_t * w, size_t stride, int cols, int rows,
                   const float * x, float * y, int count, const int32_t * input_rows = nullptr,
                   const int32_t * output_rows = nullptr);

// A Q8_0 matrix repacked as Q8_0R (int8 rows of `cols` values, then f16 scales, `cols / 32` a row) times `count`
// vectors, the activations rounded to int8 per 32 values (llama.cpp's q8_0 dot): DP4A, ~365 GB/s on a B580.
void q8r_matvec(sycl::queue & q, const uint8_t * w, const uint8_t * scales, int cols, int rows, const float * x,
                float * y, int count);

// One launch over `slots` expert matrices of `rows_e` rows each (matrix s at bases[s], a device array of pointers),
// slot s reading x + s * x_stride and writing y + s * rows_e.
void packed_matvec_slots(sycl::queue & q, uint32_t type, const uint8_t * const * bases, size_t stride, int cols,
                         int rows_e, int slots, const float * x, size_t x_stride, float * y);

// Several Q8_0R matrices over the same input in one launch a token (one activation rounding): q / k / v / gate ...
// Segment i writes rows of token t at y + t * rows. At most 8 segments.
struct Q8RSegment {
    const uint8_t * w = nullptr, * scales = nullptr;
    int rows = 0;
    float * y = nullptr;
};
void q8r_multi(sycl::queue & q, const Q8RSegment * segments, int n, int cols, const float * x, int count);

// A dense matrix in IQ4_XS, repacked as qwen4's IQ4_XSR planes: 16 nibble bytes a 32-value block row after row, then
// 8 bytes (d, scales_h, scales_l[4]) a 256-value superblock row after row. int8 activations; XMX from 8 tokens.
constexpr uint32_t iq4r_type = 2023;
// Matrices of one repacked format (Q8_0R: w = int8 rows, a = scales; IQ4_XSR: w = nibbles, a = meta;
// NVFP4R: w = nibbles, a = scales) over the same
// count input rows in one launch that also rounds the activations (no quantize kernel). Segment i writes token t's
// rows at y + t * rows. dense_fused says whether the shape qualifies (count 1..8, below the XMX threshold).
struct DenseSegment {
    const uint8_t * w = nullptr, * a = nullptr;
    int rows = 0;
    float * y = nullptr;
    float alpha = 1.0f;
};
bool dense_fused(int cols, int count);
void dense_multi(sycl::queue & q, uint32_t type, const DenseSegment * segments, int n, int cols, const float * x,
                 int count);
void iq4r_matvec(sycl::queue & q, const uint8_t * nibbles, const uint8_t * meta, int cols, int rows, const float * x,
                 float * y, int count);

// y[t] = alpha * w . x[t] for `count` contiguous rows, w as load_weight(repack) returns it in BF16, Q8_0R or NVFP4R.
// Few rows: int8 activations for the packed formats, float for BF16. From 8 rows: XMX / oneMKL with f16 / bf16 ones.
void dense_matmul(sycl::queue & q, const W & w, const float * x, float * y, int count, float alpha = 1.0f);
// Frees the scratch dense_matmul keeps for a queue (an engine's destructor).
void dense_scratch_free(sycl::queue & q);

}
