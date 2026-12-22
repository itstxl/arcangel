"""Images in chat requests (Qwen4 with --mmproj; docs/vision.md): the request's image parts to pixels, the encoder in
libinkling.so, and the layout of a prompt that has image tokens in it."""
import base64
import binascii
import ctypes
import hashlib
import io
import math
import re
import secrets
import threading
import time
from collections import OrderedDict

import numpy as np

MIN_TOKENS = 8  # as llama.cpp for this projector
MAX_PIXELS = 100_000_000  # of the image as sent, checked before it is decoded
FORMATS = ("PNG", "JPEG", "WEBP", "GIF", "BMP")


class ImageError(ValueError):
    """The request's images cannot be served (HTTP 400)."""


class Image:
    """One image, resized: rgb [h][w][3]; gw x gh image tokens. id: a negative number that stands for its tokens in the
    server's token lists, so that the prompt cache tells images apart (the model has one id for all of them)."""

    def __init__(self, rgb, side):
        self.rgb = rgb
        self.gh, self.gw = rgb.shape[0] // side, rgb.shape[1] // side
        self.n = self.gw * self.gh
        self.key = hashlib.sha256(repr(rgb.shape).encode() + rgb.tobytes()).digest()
        self.id = -1 - (int.from_bytes(self.key[:8], "little") >> 2)


def smart_resize(w, h, side, max_tokens):
    """The size an image is encoded at: multiples of `side`, the aspect ratio about kept, MIN_TOKENS to max_tokens."""
    if max(w, h) > 200 * min(w, h):
        raise ImageError(f"image of {w} x {h} pixels: the aspect ratio must be below 200")
    lo, hi = MIN_TOKENS * side * side, max_tokens * side * side
    w2, h2 = round(w / side) * side, round(h / side) * side
    if w2 * h2 > hi:
        b = math.sqrt(w * h / hi)
        w2, h2 = math.floor(w / b / side) * side, math.floor(h / b / side) * side
    elif w2 * h2 < lo:
        b = math.sqrt(lo / (w * h))
        w2, h2 = math.ceil(w * b / side) * side, math.ceil(h * b / side) * side
    return max(w2, side), max(h2, side)


def data_url_bytes(url):
    if not isinstance(url, str) or not url:
        raise ImageError("image_url needs a url")
    if url[:5].lower() != "data:":
        raise ImageError("image_url must be a base64 data: URL (data:image/png;base64,...): this server does not fetch images")
    head, comma, data = url.partition(",")
    if not comma or not head.lower().endswith(";base64"):
        raise ImageError("image_url: the data: URL must be base64 (data:image/png;base64,...)")
    try:
        return base64.b64decode("".join(data.split()), validate=True)
    except (binascii.Error, ValueError):
        raise ImageError("image_url: invalid base64") from None


def decode(data, side, max_tokens):
    import PIL.Image
    import PIL.ImageOps

    try:
        im = PIL.Image.open(io.BytesIO(data), formats=FORMATS)
        if im.width * im.height > MAX_PIXELS:
            raise ImageError(f"image of {im.width} x {im.height} pixels: too large (the limit is {MAX_PIXELS // 10**6} megapixels)")
        im = PIL.ImageOps.exif_transpose(im)
        if im.mode.startswith("I"):  # 16-bit gray (PNG): convert() would clip it to white, not scale it
            im = PIL.Image.fromarray((np.asarray(im).astype(np.uint32) >> 8).clip(0, 255).astype(np.uint8))
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:  # transparent: on white
            im = im.convert("RGBA")
            im = PIL.Image.alpha_composite(PIL.Image.new("RGBA", im.size, "white"), im)
        im = im.convert("RGB")
        im = im.resize(smart_resize(im.width, im.height, side, max_tokens), PIL.Image.Resampling.BICUBIC)
    except ImageError:
        raise
    except Exception as e:  # Pillow raises many kinds for damaged files
        raise ImageError(f"could not read the image ({', '.join(FORMATS)} are supported): {e}") from None
    return np.asarray(im, dtype=np.uint8)


class Media:
    """A request's images, and the markers that stand for them in its messages until the prompt is tokenized."""

    def __init__(self):
        self.images = []
        self.nonce = secrets.token_hex(8)

    def marker(self, i):
        return f"[image {self.nonce} {i}]"

    def tokenize(self, prompt, encode, start_id, end_id):
        """The rendered prompt's token ids, every marker replaced by its image (start, the image's id for each of its
        tokens, end), and the Layout of the images in it."""
        toks, spans = [], []
        for k, piece in enumerate(re.split(rf"\[image {self.nonce} (\d+)\]", prompt)):
            if k % 2 == 0:
                toks += encode(piece) if piece else []
                continue
            im = self.images[int(piece)]
            toks.append(start_id)
            spans.append((len(toks), im))
            toks += [im.id] * im.n
            toks.append(end_id)
        return toks, Layout(len(toks), spans)


class Layout:
    """Where the images of a prompt are. rope: the (t, h, w) rotary position of every token: text counts up by one; an
    image's tokens share t and take their row and column, and the text after it goes on from the larger side."""

    def __init__(self, n, spans):
        self.spans = spans  # [(index of its first token, Image)]
        self.rope = np.empty((n, 3), dtype=np.int32)
        at = pos = 0
        for i, im in spans:
            self.rope[at:i] = np.arange(pos, pos + i - at, dtype=np.int32)[:, None]
            pos += i - at
            r = np.arange(im.n, dtype=np.int32)
            self.rope[i:i + im.n] = np.stack([np.full(im.n, pos, np.int32), pos + r // im.gw, pos + r % im.gw], axis=1)
            pos += max(im.gw, im.gh)
            at = i + im.n
        self.rope[at:] = np.arange(pos, pos + n - at, dtype=np.int32)[:, None]
        self.next = pos + n - at

    def after(self, start):
        """The spans that have tokens at or after index `start`."""
        return [(i, im) for i, im in self.spans if i + im.n > start]


class Encoder:
    """The projector GGUF, run by libinkling.so on the engine's card or the CPU. Keeps the rows of recent images: a client sends a
    conversation's images again with every turn."""

    CACHE_BYTES = 256 << 20

    def __init__(self, lib, path, max_tokens, threads=0):
        import PIL.Image  # noqa: F401  (a missing Pillow should stop the start, not the first image)

        if not hasattr(lib, "ink_vision_open"):
            raise RuntimeError("libinkling.so does not support --mmproj: rebuild it")
        self.lib = lib
        lib.ink_error.restype = ctypes.c_char_p
        lib.ink_vision_open.restype = ctypes.c_void_p
        lib.ink_vision_open.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.ink_vision_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
        lib.ink_image_encode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
        self.h = lib.ink_vision_open(str(path).encode(), threads)
        if not self.h:
            raise RuntimeError("--mmproj: " + lib.ink_error().decode())
        info = (ctypes.c_int32 * 3)()
        lib.ink_vision_info(self.h, info)
        self.side, self.n_embd = info[0] * info[1], info[2]
        if max_tokens < MIN_TOKENS:
            raise ValueError(f"--image-max-tokens must be at least {MIN_TOKENS}")
        self.max_tokens = max_tokens
        self.path, self.threads = str(path), threads  # for card processes, which open the projector themselves
        self.cache = OrderedDict()
        self.lock = threading.Lock()  # one encoder for every card (--devices): its worker threads run one image at a time

    def take(self, body):
        """The request with its image parts decoded and replaced by markers: (body, Media), Media None without images."""
        media, messages = Media(), []
        for m in body.get("messages") or []:
            content = m.get("content") if isinstance(m, dict) else None
            if isinstance(content, list):
                m = dict(m, content=[self._part(p, media) for p in content])
            messages.append(m)
        return (dict(body, messages=messages), media) if media.images else (body, None)

    def _part(self, part, media):
        kind = part.get("type") if isinstance(part, dict) else None
        if kind in ("video", "video_url", "audio", "audio_url", "input_audio"):
            raise ImageError(f"content parts of type {kind} are not supported (text and image_url are)")
        if kind not in ("image", "image_url"):
            return part
        url = part.get("image_url", part.get("image", part.get("url")))
        if isinstance(url, dict):
            url = url.get("url")
        media.images.append(Image(decode(data_url_bytes(url), self.side, self.max_tokens), self.side))
        return {"type": "text", "text": media.marker(len(media.images) - 1)}

    def attach(self, eng):
        """Prepare an engine (at start, and each time it is opened again) for prompts with images. A card in a process
        of its own (card_worker.CardLib) opens the projector there: this process's handle means nothing in it."""
        L = eng.lib
        if hasattr(L, "open_images") and L.open_images(self.path, self.threads, self.side) < 0:
            raise RuntimeError("--mmproj: " + L.ink_error().decode())
        i32p, f32p = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)
        L.ink_image_init.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.ink_image_encode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, f32p]
        L.ink_prefill_images.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, i32p, ctypes.c_int, i32p, f32p,
                                         ctypes.c_int, f32p]
        eng.check(L.ink_image_init(eng.h, self.n_embd))

    def rows(self, im, eng=None):
        """The image's embedding rows [n][n_embd]. eng: the engine the prompt is for, whose card encodes if it can
        (through its own library: a card process encodes in that process)."""
        with self.lock:
            return self._rows(im, eng)

    def _rows(self, im, eng):
        L, h = (self.lib, None) if eng is None else (eng.lib, eng.h)
        x = self.cache.get(im.key)
        if x is None:
            t0 = time.time()
            x = np.empty((im.n, self.n_embd), dtype=np.float32)
            rgb = np.ascontiguousarray(im.rgb)
            on = L.ink_image_encode(h, self.h, rgb.ctypes.data_as(ctypes.c_char_p), rgb.shape[1], rgb.shape[0],
                                           x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            if on < 0:
                raise RuntimeError("image encoder: " + L.ink_error().decode())
            print(f"image: {rgb.shape[1]} x {rgb.shape[0]}, {im.n} tokens, encoded on the {'GPU' if on else 'CPU'} in {time.time() - t0:.2f} s", flush=True)
            self.cache[im.key] = x
            while len(self.cache) > 1 and sum(v.nbytes for v in self.cache.values()) > self.CACHE_BYTES:
                self.cache.popitem(last=False)
        self.cache.move_to_end(im.key)
        return x
