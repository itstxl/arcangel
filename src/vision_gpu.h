// The image encoder's blocks and merger on the GPU, in memory the caller lends for the call (docs/vision.md)
#pragma once

#include "vision.h"

#include <sycl/sycl.hpp>

namespace ink::vision {

// the scratch memory encode_gpu needs for an image of w x h pixels; 0: it cannot run (a build without oneMKL)
size_t gpu_scratch(Encoder & e, sycl::queue & q, int w, int h);

// Encoder::encode() on q's device with mem [bytes] of its memory as scratch, the weights streamed in block by block.
// False when it cannot run there (too little memory, or a build without oneMKL): nothing was done, use encode().
bool encode_gpu(Encoder & e, sycl::queue & q, uint8_t * mem, size_t bytes, const uint8_t * rgb, int w, int h, float * out);

}  // namespace ink::vision
