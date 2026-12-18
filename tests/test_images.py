"""Image requests without a GPU or a model: request parsing and errors, prompt layout and rotary positions, the prompt
cache with images in it, and the HTTP answers."""
import base64
import io
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image as Pil

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "server"))
sys.path.insert(0, str(REPO / "tests"))

import images  # type: ignore[import-not-found]  # noqa: E402
import inkling_server as srv  # type: ignore[import-not-found]  # noqa: E402
from test_spec_server import _bare_engine, _logits_after  # noqa: E402

START, PAD, END = 248053, 248056, 248054


def data_url(im, fmt="PNG", **kw):
    b = io.BytesIO()
    im.save(b, fmt, **kw)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(b.getvalue()).decode()


def solid(color, size=(128, 96), mode="RGB"):
    return Pil.new(mode, size, color)


def part(url):
    return {"type": "image_url", "image_url": {"url": url}}


def encoder(max_tokens=1024):
    e = images.Encoder.__new__(images.Encoder)
    e.side, e.n_embd, e.max_tokens = 32, 4, max_tokens
    return e


def user(*parts):
    return {"messages": [{"role": "user", "content": list(parts)}]}


def enc(s):
    return [ord(c) for c in s]


# --- pixels

@pytest.mark.parametrize("w,h,want", [(640, 480, (640, 480)), (650, 490, (640, 480)), (4000, 3000, (1152, 864)), (10, 10, (96, 96)),
                                      (1, 150, (32, 1120)), (1024, 1024, (1024, 1024))])
def test_sizes_are_on_the_token_grid_and_within_the_limits(w, h, want):
    got = images.smart_resize(w, h, 32, 1024)
    assert got == want
    assert got[0] % 32 == got[1] % 32 == 0 and 8 <= got[0] * got[1] // 1024 <= 1024


def test_an_extreme_aspect_ratio_is_refused():
    with pytest.raises(images.ImageError, match="aspect ratio"):
        images.smart_resize(10000, 10, 32, 1024)


def test_transparent_pixels_become_white_and_exif_rotation_is_applied():
    im = images.decode(images.data_url_bytes(data_url(solid((0, 0, 0, 0), mode="RGBA"))), 32, 1024)
    assert im.shape == (96, 128, 3) and (im == 255).all()
    exif = Pil.Exif()
    exif[0x0112] = 6  # shown turned by 90 degrees
    im = images.decode(images.data_url_bytes(data_url(solid("red"), "JPEG", exif=exif)), 32, 1024)
    assert im.shape == (128, 96, 3)


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP", "GIF", "BMP"])
def test_formats(fmt):
    im = images.decode(images.data_url_bytes(data_url(solid("red"), fmt)), 32, 1024)
    assert im.shape == (96, 128, 3) and im[..., 0].min() > 240 and im[..., 1:].max() < 15


@pytest.mark.parametrize("p,match", [
    (part("https://example.com/a.png"), "does not fetch"),
    (part("file:///etc/passwd"), "does not fetch"),
    (part("data:image/png,abc"), "must be base64"),
    (part("data:image/png;base64,@@@"), "invalid base64"),
    (part("data:image/png;base64," + base64.b64encode(b"not an image").decode()), "could not read"),
    (part(data_url(solid("red"))[:-60]), "could not read|invalid base64"),
    (part(None), "needs a url"),
    ({"type": "image_url"}, "needs a url"),
    ({"type": "video_url", "video_url": {"url": "x"}}, "video_url are not supported"),
])
def test_bad_parts_say_why(p, match):
    with pytest.raises(images.ImageError, match=match):
        encoder().take(user(p))


# --- prompt layout

def test_markers_become_image_tokens_with_rotary_positions():
    e = encoder()
    body = user({"type": "text", "text": "ab"}, part(data_url(solid("red", (128, 64)))), {"type": "text", "text": "cde"})
    b2, media = e.take(body)
    assert body["messages"][0]["content"][1]["type"] == "image_url"  # the request itself is left alone
    text = "".join(p["text"] for p in b2["messages"][0]["content"])
    toks, lay = media.tokenize(text, enc, START, END)
    im = media.images[0]
    assert (im.gw, im.gh, im.n) == (4, 2, 8) and im.id < 0
    assert toks == enc("ab") + [START] + [im.id] * 8 + [END] + enc("cde")
    assert lay.rope.tolist() == [[0] * 3, [1] * 3, [2] * 3,
                                 [3, 3, 3], [3, 3, 4], [3, 3, 5], [3, 3, 6], [3, 4, 3], [3, 4, 4], [3, 4, 5], [3, 4, 6],
                                 [7] * 3, [8] * 3, [9] * 3, [10] * 3]
    assert lay.next == 11
    assert [i for i, _ in lay.after(0)] == [3] and lay.after(10) and not lay.after(11)


@pytest.mark.parametrize("before,gw,gh,after,n_past", [(4, 20, 14, 19, 43), (1125, 24, 24, 1961, 3110), (4, 18, 14, 54, 76)])
def test_positions_after_an_image_are_llama_cpps(before, gw, gh, after, n_past):
    """n_past as llama.cpp's mtmd reported it for these prompts."""
    im = images.Image(np.zeros((gh * 32, gw * 32, 3), np.uint8), 32)
    assert images.Layout(before + im.n + after, [(before, im)]).next == n_past


def test_several_images_and_text_that_looks_like_a_placeholder():
    e = encoder()
    red, blue = (part(data_url(solid(c, (96, 96)))) for c in ("red", "blue"))
    b2, media = e.take({"messages": [{"role": "system", "content": "<|image_pad|> [image 0 0]"},
                                     {"role": "user", "content": [red, blue]}, {"role": "tool", "content": [red]}]})
    a, b, c = media.images
    assert a.id == c.id != b.id
    text = b2["messages"][0]["content"] + "".join(p["text"] for m in b2["messages"][1:] for p in m["content"])
    toks, lay = media.tokenize(text, enc, START, END)
    assert toks[:25] == enc("<|image_pad|> [image 0 0]")
    assert [im for _, im in lay.spans] == [a, b, c] and lay.next == 25 + 3 * (2 + 3)


def test_requests_without_images_pass_through():
    body = user({"type": "text", "text": "hi"})
    assert encoder().take(body) == (body, None)


# --- the prompt cache

def image_engine():
    e = _bare_engine()
    e.image_calls = []

    def prefill_images(toks, start, layout, end=None):
        end = len(toks) if end is None else end
        e.read = e.read[:start] + list(toks[start:end])
        e.logits[:] = _logits_after(e.read)
        e.image_calls.append((start, [i for i, _ in layout.after(start)]))

    e.prefill_images = prefill_images
    return e


def layout_of(im, before=5, after=4):
    toks = list(range(1, before)) + [START] + [im.id] * im.n + [END] + list(range(10, 10 + after))
    return toks, images.Layout(len(toks), [(before, im)])


def test_another_image_in_the_same_place_is_read_again():
    e = image_engine()
    red, blue = (images.Image(np.asarray(solid(c)), 32) for c in ("red", "blue"))
    t1, l1 = layout_of(red)
    assert e.load_prompt(t1, l1) == len(t1)
    t2, l2 = layout_of(blue)
    assert e.load_prompt(t2, l2) == len(t2)  # the same model tokens, but not the same prompt
    assert e.image_calls == [(0, [5]), (0, [5])]


def test_a_follow_up_does_not_encode_the_image_again():
    e = image_engine()
    t, lay = layout_of(images.Image(np.asarray(solid("red")), 32))
    e.load_prompt(t, lay)
    t2 = t + [7, 8, 9]
    assert e.load_prompt(t2, images.Layout(len(t2), lay.spans)) == 3
    assert len(e.image_calls) == 1 and e.processed == [3]


def test_a_failed_image_prompt_leaves_nothing_behind():
    e = image_engine()
    ok, lay = layout_of(images.Image(np.asarray(solid("red")), 32))
    e.load_prompt(ok, lay)
    good = e.prefill_images

    def fail(toks, start, layout, end=None):
        e.read = e.read[:start] + list(toks[start:start + 3])
        raise RuntimeError("encoder")

    e.prefill_images = fail
    t, lay2 = layout_of(images.Image(np.asarray(solid("blue")), 32))
    with pytest.raises(RuntimeError):
        e.load_prompt(t, lay2)
    assert e.tokens == [] and e.read == []
    e.prefill_images = good
    assert e.load_prompt(ok, lay) == len(ok)
    assert e.read == ok


def test_16_bit_gray_is_scaled_not_clipped():
    ramp = np.linspace(0, 65535, 256 * 128).reshape(128, 256).astype(np.uint16)
    b = io.BytesIO()
    Pil.fromarray(ramp).save(b, "PNG")
    x = images.decode(b.getvalue(), 32, 1024)
    assert 120 < x.mean() < 135 and x.min() < 5 and x.max() > 250


def test_one_image_is_encoded_at_a_time():
    """Two cards (--devices) share the encoder, whose worker threads cannot run two images at once."""
    busy, worst = [], []

    def ink_image_encode(eng, h, rgb, w, h_, out):
        busy.append(eng)
        time.sleep(0.05)
        worst.append(len(busy))
        busy.remove(eng)
        return 0

    e = encoder()
    e.h, e.lock, e.lib, e.cache = 1, threading.Lock(), SimpleNamespace(ink_image_encode=ink_image_encode), images.OrderedDict()
    ims = [images.Image(np.asarray(solid((i, 0, 0))), 32) for i in range(2)]
    ts = [threading.Thread(target=e.rows, args=(im, k)) for k, im in enumerate(ims)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert worst == [1, 1]


def test_what_the_engine_gets():
    e = srv.Engine.__new__(srv.Engine)
    e.h, e.image_id, e.lp = 1, PAD, None
    e.check = lambda rc: rc
    e.vision = SimpleNamespace(rows=lambda im, engine: np.arange(im.n * 4, dtype=np.float32).reshape(im.n, 4))
    got = {}

    def ink_prefill_images(h, ids, n, pos0, rope, nxt, at, rows, n_img, lp):
        got.update(ids=ids[:n], pos0=pos0, rope=rope[:n * 3], next=nxt, at=at[:n_img], rows=rows[:n_img * 4])
        return 0

    e.lib = SimpleNamespace(ink_prefill_images=ink_prefill_images)
    im = images.Image(np.asarray(solid("red", (64, 64))), 32)
    toks, lay = layout_of(im, before=3, after=1)
    e.prefill_images(toks, 1, lay)
    assert got["ids"] == [2, START, PAD, PAD, PAD, PAD, END, 10]
    assert got["at"] == [i for i, t in enumerate(got["ids"]) if t == PAD]
    assert got["rows"] == list(range(16)) and got["rope"] == lay.rope[1:].ravel().tolist() and got["next"] == lay.next
    e.prefill_images(toks, 5, lay)  # from inside the image: its remaining rows
    assert got["rows"] == list(range((5 - 3) * 4, 16)) and got["at"] == [0, 1]
    e.prefill_images(toks, 0, lay, 6)  # up to a pause inside the image
    assert got["ids"] == [1, 2, START, PAD, PAD, PAD]
    assert got["rope"] == lay.rope[:6].ravel().tolist() and got["next"] == lay.rope[6, 0]
    assert got["rows"] == list(range(12)) and got["at"] == [3, 4, 5]


def test_a_conversation_with_images_goes_to_disk_when_the_library_can():
    im = images.Image(np.asarray(solid("red")), 32)
    t = srv.disk_tokens([5, im.id, 7])
    assert t.dtype == np.int64 and t.tolist() == [5, im.id, 7]
    e = srv.Engine.__new__(srv.Engine)
    e.h, e.tokens, e.prompt_len, e.device = 1, [5, im.id, 7], 3, None
    saved = []
    e.cache = SimpleNamespace(min_tokens=1, metrics=None, save=lambda eng, toks, why, card: saved.append(toks.tolist()))
    e.lib = SimpleNamespace()  # an older library: no ink_state_rope
    e.save_to_disk("test")
    assert saved == []
    e.lib.ink_state_rope = None
    e.save_to_disk("test")
    assert saved == [[5, im.id, 7]]


def test_a_saved_image_is_the_pad_token_to_the_engine():
    e = srv.Engine.__new__(srv.Engine)
    e.h, e.image_id, e.check, got = 1, PAD, lambda rc: rc, []
    e.lib = SimpleNamespace(ink_state_load=lambda h, snap, t, n, src: got.append(t[:n]) or 0)
    e.state_load(8, np.array([5, -(2**61), -(2**61), 7]), np.zeros(8, np.uint8))
    assert got == [[5, PAD, PAD, 7]]


def test_copy_drafts_stop_at_an_image():
    d = srv.PromptLookupDrafter([1, 2, 3, 4, 5, 6, 7, 8, 9, -5, -5, 1], min_match=8)
    for t in (2, 3, 4, 5, 6, 7, 8):
        d.append(t)
    assert d.propose(8) == [9]


def test_encoded_rows_are_kept_within_the_budget():
    calls = []

    def ink_image_encode(eng, h, rgb, w, h_, out):
        calls.append((w, h_))
        return 0

    e = encoder()
    e.h, e.lock, e.lib, e.cache = 1, threading.Lock(), SimpleNamespace(ink_image_encode=ink_image_encode), images.OrderedDict()
    ims = [images.Image(np.asarray(solid((i, 0, 0))), 32) for i in range(3)]
    e.CACHE_BYTES = 2 * ims[0].n * 4 * 4
    for i in (0, 1, 0, 2, 0, 1):  # 2 evicts 1, the least recently used
        assert e.rows(ims[i]).shape == (12, 4)
    assert len(calls) == 4


# --- HTTP

@pytest.fixture
def post():
    s = object.__new__(srv.Server)
    s.lock, s.eng, s.version = threading.Lock(), SimpleNamespace(broken=lambda: False), "t"
    s.args, s.seen = SimpleNamespace(name="qwen4"), []

    def generate(body, emit, gone=None, arrived=None, media=None):
        s.seen.append((body, media))
        emit("content", "ok")
        return {"finish": "stop", "tool_calls": [], "timing": {"prompt_tokens": 1, "completion_tokens": 1}}

    s.generate = generate
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(s))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def post(body):
        r = urllib.request.Request(f"http://127.0.0.1:{httpd.server_port}/v1/chat/completions", json.dumps(body).encode())
        try:
            with urllib.request.urlopen(r, timeout=10) as f:
                return f.status, f.read().decode()
        except urllib.error.HTTPError as err:
            return err.code, err.read().decode()

    post.server = s
    yield post
    httpd.shutdown()
    httpd.server_close()


@pytest.mark.parametrize("stream", [False, True])
def test_http_image_request(post, stream):
    post.server.vision = encoder()
    code, text = post(dict(user(part(data_url(solid("red")))), stream=stream))
    assert code == 200 and "ok" in text
    assert len(post.server.seen[0][1].images) == 1
    code, text = post(dict(user(part("http://example.com/x.png")), stream=stream))
    assert code == 400 and json.loads(text)["error"]["type"] == "invalid_request_error"
    assert len(post.server.seen) == 1  # it never reached the engine


def test_http_without_mmproj_the_request_goes_on_as_it_came(post):
    body = user(part("http://example.com/x.png"))
    assert post(body)[0] == 200
    assert post.server.seen == [(body, None)]


def test_a_long_prompt_reads_its_images_piece_by_piece():
    """Prompt pauses read a prompt in pieces (_read): each image token is read once, with its own row."""
    e = srv.Engine.__new__(srv.Engine)
    e.chunk, e.paused_prompts, e.lib, e.h = 64, [], SimpleNamespace(), 1
    got = []
    e.prefill = lambda t, pos: got.append(("text", pos, len(t)))
    e.prefill_images = lambda t, pos, lay, end: got.append(("image", pos, end - pos))
    im = images.Image(np.asarray(solid("red", (320, 320))), 32)
    toks, lay = layout_of(im, before=200, after=300)
    e._read(toks, 0, lambda: False, lay)
    assert sum(n for _, _, n in got) == len(toks)
    assert [p for _, p, _ in got] == [sum(n for _, _, n in got[:i]) for i in range(len(got))]
    i = lay.spans[0][0]
    for kind, pos, n in got:
        assert (kind == "image") == (pos < i + im.n and pos + n > i)
    assert {k for k, _, _ in got} == {"text", "image"}

