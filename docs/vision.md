# Images (Qwen4)

Qwen4-35B-A3B reads images when the server has its image projector, a separate GGUF of 0.6 GB (Q8_0) to 0.9 GB (BF16):

```
server/run.sh --mmproj ~/models/mmproj-Qwen4-35B-A3B-Q8_0.gguf      # or ARCANGEL_MMPROJ in arcangel.env
```

Any `mmproj` file made for Qwen4-35B-A3B works with any quant of the model: projector type `qwen3vl_merger`, tensors in
F32, F16, BF16 or Q8_0. In Docker, put it in the models directory and set `ARCANGEL_MMPROJ=/models/mmproj-....gguf`.

```
curl http://127.0.0.1:8082/v1/chat/completions -H 'Content-Type: application/json' -d @- <<EOF
{"messages": [{"role": "user", "content": [
  {"type": "text", "text": "What does this say?"},
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,$(base64 -w0 screenshot.png)"}}]}]}
EOF
```

- **Input:** PNG, JPEG, WebP, GIF (the first frame) or BMP as base64 `data:` URLs, any number per request, in any
  message, tool results included. `http(s)` URLs, video and audio get a 400 that says so: the server never fetches
  anything.
- **Size:** an image takes one token per 32 x 32 pixels. Larger images than `--image-max-tokens`
  (`ARCANGEL_IMAGE_MAX_TOKENS`, default 1024: about a megapixel) are scaled down to it. Raise it (up to 4096 is what the
  model was made for) to read small text in large screenshots; the encoding time grows faster than the size.
- **Speed:** images are encoded on the card, in memory borrowed from the cache of experts for that moment (as long prompts
  do), so nothing is taken from the cache for good. Small images (under 64 tokens), cards that hold every expert, two-card
  mode and builds without oneMKL use the CPU instead (AVX2, half the hardware threads or `ARCANGEL_IMAGE_THREADS`);
  `ARCANGEL_IMAGE_GPU=0` forces it. An image already in the conversation costs nothing on later turns; the rows of recent
  images are also kept (256 MB of RAM).

  | Image | Tokens | Arc Pro B50 | Arc B580 | CPU (Ryzen 9 3900X) |
  |---|---|---|---|---|
  | 640 x 448 | 280 | 0.3 s | 0.3 s | 1.3 s |
  | 768 x 768 | 576 | 0.7 s | 0.5 s | 3.8 s |
  | 1440 x 704 | 990 | 1.5 s | 1.0 s | 7.7 s |
  | 1984 x 768 | 1488 | 2.9 s | - | - |
  | 1920 x 1056 | 1980 | 4.5 s | - | - |
  | 1664 x 1248 | 2028 | 4.8 s | - | - |

  The last three were timed on a server in normal use, with the BF16 projector and `--image-max-tokens 2048`; the others
  with the Q8_0 one. `-`: not measured. Sizes above 2028 tokens have not been timed.
- **Accuracy:** answers follow llama.cpp's on the same files, its occasional misreadings included (UD-Q2_K_XL).
- Without `--mmproj` the server is text-only and handles requests exactly as before.

## How it works

`src/vision.cpp` is the encoder: 16 x 16 patches, the position table interpolated to the image's grid, 27 ViT blocks with
2-D rotary positions, and a merger that turns 2 x 2 patches into one row of the text model's width. The weights stay
in the mapped file: the CPU unpacks them a few rows at a time, the GPU (`src/vision_gpu.cpp`) gets them block by block.

In the prompt an image is `<|vision_start|>`, one `<|image_pad|>` per token, `<|vision_end|>`. The engine puts the
encoder's rows in place of the pads' embeddings, for the trunk and for the MTP block. The n-gram table is looked up with
the pad's id.

Rotary positions are the model's interleaved M-RoPE: text tokens count up by one in all three components; an image's
tokens share the temporal position and take their row and column in the other two; the text after it continues from the
larger side. So a 1024-token square image advances the position by 32. With `--mmproj` the engine keeps a table of every
token's position in VRAM (12 bytes a token of context), used by the attention, the sparse-attention indexer (a block turns by
its first token's position) and the MTP block. Snapshots carry what is needed to continue after an image.

The prompt cache compares token ids, and every image has the same pads, so the server uses a negative number made
from the image's hash in their place: a different image in the same spot is read again.

The session cache (`--session-cache`) keeps conversations with images as it does text: `meta.json` has each image's number and
place, the position offset after the images and the positions of the last unfinished block, and the projector's name,
size and hash. With another projector, or without `--mmproj`, those conversations stay on disk unused.

## Checks

`tests/test_vision_cpu.cpp` (the encoder against a plain double-precision version) and `tests/test_images.py` (requests, layout,
prompt cache) need no GPU and run in CI. `test-vision-gpu MMPROJ` compares the GPU encoder with the CPU's. `tests/images_qwen4.py` runs an image prompt on a card and compares it with
logits dumped from llama.cpp.
