"""Router mode (server/router.py) with real processes that only pretend to hold a model."""
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))
import inkling_server as srv  # noqa: E402
import router as rt  # noqa: E402

FAKE = [sys.executable, str(ROOT / "tests/fixtures/fake_model_server.py")]


def gguf(path, arch="qwen4exp"):
    path.parent.mkdir(parents=True, exist_ok=True)
    s = lambda t: struct.pack("<Q", len(t)) + t.encode()
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + s("general.architecture") + struct.pack("<I", 8) + s(arch))
    return path


def wait_for(what, timeout=10):
    end = time.time() + timeout
    while not what():
        assert time.time() < end, "timed out"
        time.sleep(0.02)


class Setup:
    def __init__(self, tmp, monkeypatch, names=("a", "b"), min_seconds=0, **kw):
        self.log_path = tmp / "log"
        self.log_path.write_text("")
        monkeypatch.setenv("FAKE_LOG", str(self.log_path))
        models = [rt.Model(n, gguf(tmp / f"{n}.gguf"), ["--n-ctx", "77"], {"ARCANGEL_X": n.upper()}) for n in names]
        self.router = rt.Router(models, FAKE, min_seconds=min_seconds, arch_of=srv.gguf_arch, **kw)
        self.router.CLIENT_POLL = 0.05
        self.m = {m.name: m for m in models}
        self.httpd = rt.HTTPServer(("127.0.0.1", 0), rt.make_handler(self.router))
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def log(self):
        return self.log_path.read_text().split("\n")[:-1]

    def req(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        try:
            r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data), timeout=30)
            return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def chat(self, model=None, **kw):
        code, data = self.req("/v1/chat/completions", {**({"model": model} if model else {}), **kw})
        return code, json.loads(data)

    def bg(self, *a, **kw):
        out = []
        t = threading.Thread(target=lambda: out.append(self.chat(*a, **kw)))
        t.start()
        t.out = out
        return t


@pytest.fixture
def setup(tmp_path, monkeypatch):
    made = []

    def make(**kw):
        made.append(Setup(tmp_path, monkeypatch, **kw))
        return made[-1]
    yield make
    for s in made:
        s.router.shutdown()
        s.httpd.shutdown()


def test_switches_and_saves_first(setup):
    s = setup()
    assert s.chat("a") == (200, {"by": "a", "env": "A", "path": "/v1/chat/completions"})
    assert s.chat("a")[0] == 200
    assert s.chat("b")[1]["by"] == "b"
    assert s.log() == ["start a", "request a", "request a", "saved a", "start b", "request b"]
    assert (s.m["a"].state, s.m["b"].state) == ("unloaded", "loaded")
    assert s.chat()[1]["by"] == "b"  # no model named: the loaded one
    listed = {d["id"]: d for d in json.loads(s.req("/v1/models")[1])["data"]}
    assert [listed[n]["status"]["value"] for n in "ab"] == ["unloaded", "loaded"]
    assert listed["a"]["context_length"] == 77  # known from its last load
    assert json.loads(s.req("/stats")[1])["name"] == "b"


def test_unknown_and_missing_models_leave_the_loaded_one(setup):
    s = setup()
    assert s.chat()[0] == 400  # nothing loaded, no default
    s.chat("a")
    code, e = s.chat("nope")
    assert code == 404 and "a, b" in e["error"]["message"]
    os.remove(s.m["b"].path)  # its drive is not mounted
    code, e = s.chat("b")
    assert code == 404 and "mounted" in e["error"]["message"]
    assert s.req("/v1/chat/completions", [1])[0] == 400
    assert s.log() == ["start a", "request a"]


def test_running_request_finishes_before_the_switch(setup):
    s = setup()
    first = s.bg("a", sleep=0.6)
    wait_for(lambda: "request a" in s.log())
    second = s.bg("b")
    wait_for(lambda: s.m["a"].draining)
    third = s.bg("a")  # must not run before b, which waited longer
    for t in (first, second, third):
        t.join()
    assert [t.out[0][1]["by"] for t in (first, second, third)] == ["a", "b", "a"]
    assert [x for x in s.log() if x.startswith("request")] == ["request a", "request b", "request a"]


def test_stays_loaded_for_the_minimum_time(setup):
    s = setup(min_seconds=1.0)
    s.chat("a")
    ready = s.m["a"].ready_at
    other = s.bg("b")
    wait_for(lambda: s.router.waiting)
    assert s.chat("a")[1]["by"] == "a"  # still served meanwhile
    other.join()
    assert other.out[0][1]["by"] == "b"
    assert s.m["b"].ready_at - ready >= 1.0


def test_waiting_client_leaves(setup):
    """The switch it asked for is called off, and the requests held back for it run."""
    s = setup()
    first = s.bg("a", sleep=1.0)
    wait_for(lambda: "request a" in s.log())
    c = socket.create_connection(("127.0.0.1", s.port))
    body = b'{"model": "b"}'
    c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    wait_for(lambda: s.m["a"].draining)
    held = s.bg("a")
    wait_for(lambda: len(s.router.waiting) == 2)
    c.close()
    held.join()
    first.join()
    assert held.out[0][0] == 200
    assert "start b" not in s.log()


def test_streams_and_stops_when_the_client_leaves(setup):
    s = setup()
    assert s.req("/v1/chat/completions", {"model": "a", "stream": 3})[1] == b"000000010002"
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{s.port}/v1/chat/completions",
                                                      data=b'{"model": "a", "stream": 200}'))
    t0 = time.time()
    assert r.read(4) == b"0000" and time.time() - t0 < 2  # as it comes, not at the end
    r.close()
    wait_for(lambda: "client-left a" in s.log())
    wait_for(lambda: s.m["a"].active == 0)


def test_crash_and_failed_load(setup):
    s = setup()
    s.chat("a")
    code, e = s.chat("a", crash=True)
    assert code == 502 and "try again" in e["error"]["message"]
    wait_for(lambda: s.m["a"].state == "unloaded")
    assert s.chat("a")[0] == 200
    s.m["b"].argv.append("--broken")
    code, e = s.chat("b")
    assert code == 503 and "exit code 3" in e["error"]["message"]
    assert s.chat("a")[0] == 200
    listed = json.loads(s.req("/v1/models")[1])["data"]
    assert listed[1]["status"]["failed"]


def test_load_unload_endpoints(setup):
    s = setup()
    assert s.req("/models/load", {"model": "b"})[0] == 200 and s.m["b"].state == "loaded"
    assert s.req("/models/unload", {"model": "b"})[0] == 200 and s.m["b"].state == "unloaded"
    assert s.req("/models/unload", {"model": "b"})[0] == 200
    assert s.log() == ["start b", "saved b"]


def test_two_loaded_least_recently_used_goes(setup):
    s = setup(names=("a", "b", "c"), max_loaded=2)
    for n in ("a", "b", "a", "c"):
        assert s.chat(n)[1]["by"] == n
    assert [s.m[n].state for n in "abc"] == ["loaded", "unloaded", "loaded"]
    text = s.req("/metrics")[1].decode()
    for line in ('x_total{model="a"} 1', 'x_total{model="c",a="b"} 2', 'y{model="own"} 3',
                 'arcangel_router_model_loaded{model="b"} 0', 'arcangel_router_loads_total{model="a"} 1'):
        assert line in text.splitlines()
    helps = [x for x in text.splitlines() if x.startswith("# TYPE")]
    assert len(helps) == len(set(helps))


def test_presets_and_folder(tmp_path):
    d = tmp_path / "models"
    gguf(d / "big-00001-of-00002.gguf", "qwen4exp")
    gguf(d / "big-00002-of-00002.gguf", "qwen4exp")
    gguf(d / "mmproj.gguf", "clip")
    gguf(d / "x" / "small.gguf")
    gguf(d / "other.gguf", "llama")
    (tmp_path / "m.ini").write_text("[*]\nkv-bits = 8\nARCANGEL_SPEC = copy\n\n# comment\n[Big]\nmodel = models/big-00001-of-00002.gguf\n"
                                    "alias = b1, b2\nn-ctx = 1,2\nspec-copy = true\nno-spec-dflash2 = false\nARCANGEL_SPEC =\n")
    opts, base = rt.split_args(["--models-dir", str(d), "--models-preset", str(tmp_path / "m.ini"), "--temperature", "1"])
    big, small = rt.collect_models(opts, base, srv.gguf_arch)
    assert (big.name, big.aliases) == ("Big", ["b1", "b2"])
    assert big.argv[:2] == ["--temperature", "1"] and sorted(big.argv[2:]) == ["--kv-bits=8", "--n-ctx=1,2"]  # ARCANGEL_SPEC (last) and spec-copy are one setting
    assert small.name == "small" and small.argv == ["--temperature", "1", "--kv-bits=8", "--spec-copy"]
    (tmp_path / "bad.ini").write_text("[x]\nmodel = y.gguf\nport = 1\n")
    with pytest.raises(ValueError, match="set by the router"):
        rt.read_presets(tmp_path / "bad.ini")


def run_real(tmp_path, ini, *args):
    (tmp_path / "m.ini").write_text(ini)
    return subprocess.Popen([sys.executable, "-u", str(ROOT / "server/inkling_server.py"), "--models-preset", str(tmp_path / "m.ini"),
                             "--port", "0", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def test_command_line_checks_every_model(tmp_path):
    gguf(tmp_path / "a.gguf")
    p = run_real(tmp_path, "[a]\nmodel = a.gguf\nn-ctxx = 5\n")
    out = p.communicate(timeout=60)[0]
    assert p.returncode != 0 and "model a" in out and "n-ctxx" in out


def test_real_server_starts_and_reports_a_model_that_cannot_load(tmp_path):
    """The whole command line, with the real server as the model's process: no library there, so the load fails."""
    gguf(tmp_path / "a.gguf")
    p = run_real(tmp_path, "[a]\nmodel = a.gguf\nlib = /nonexistent.so\n", "--default-model", "a")
    lines = []
    try:
        for line in p.stdout:
            lines.append(line)
            if "could not be loaded" in line:
                break
        assert any("up to 1 loaded at a time: a" in x for x in lines)
        p.send_signal(signal.SIGTERM)
        assert p.wait(20) == 0
    finally:
        p.kill()


def test_model_process_ends_with_the_router(tmp_path, monkeypatch):
    """Also when the router is killed and cannot stop it."""
    log = tmp_path / "log"
    code = (f"import sys, time; sys.path.insert(0, {str(ROOT / 'server')!r}); import router as r\n"
            f"m = r.Model('a', {str(gguf(tmp_path / 'a.gguf'))!r}); R = r.Router([m], {FAKE!r}); R.acquire(m); print('up', flush=True); time.sleep(60)")
    p = subprocess.Popen([sys.executable, "-c", code], env={**os.environ, "FAKE_LOG": str(log)}, stdout=subprocess.PIPE, text=True)
    while p.stdout.readline().strip() != "up":
        assert p.poll() is None
    p.kill()
    wait_for(lambda: "orphaned a" in log.read_text())


def preset(tmp_path, text, base=()):
    (tmp_path / "p.ini").write_text(text)
    models, _ = rt.read_presets(tmp_path / "p.ini", base)
    return {m.name: m for m in models}


def test_preset_section_wins(tmp_path):
    """Over [*] and the command line, whether a setting is written as an option or as its variable."""
    m = preset(tmp_path, "[*]\n--n-ctx = 1000\nassets = shared\n[a]\nmodel = a.gguf\nARCANGEL_CTX = 2000\nARCANGEL_ASSETS = /own\n"
                         "spec-copy = false\n[b]\nmodel = b.gguf\nARCANGEL_ASSETS =\nmmproj = sub/x.gguf\nARCANGEL_OFFLOAD = once\n",
               ["--spec-copy", "--stash-ram-gb", "4", "--n-ctx", "5"])
    assert m["a"].argv == ["--stash-ram-gb", "4", "--n-ctx=2000", "--assets=/own"]
    assert m["a"].env == {"ARCANGEL_CTX": "", "ARCANGEL_ASSETS": "", "ARCANGEL_SPEC": ""}
    assert m["b"].argv == ["--spec-copy", "--stash-ram-gb", "4", "--n-ctx=1000", f"--mmproj={tmp_path}/sub/x.gguf"]
    assert m["b"].env["INK_OFFLOAD"] == "once"
    with pytest.raises(ValueError, match="set by the router"):
        preset(tmp_path, "[a]\nmodel = a\nARCANGEL_PORT = 1\n")


def test_same_file_name_in_several_folders(tmp_path):
    for d in "xyz":
        gguf(tmp_path / d / "m" / "q.gguf")
    opts, base = rt.split_args(["--models-dir", str(tmp_path)])
    assert [m.name for m in rt.collect_models(opts, base, srv.gguf_arch)] == ["q", "y/m/q", "z/m/q"]


def test_idle_model_makes_room_instead_of_a_busy_one(setup):
    s = setup(names=("a", "b", "c"), max_loaded=2)
    s.chat("a"), s.chat("b")
    slow, short = s.bg("a", sleep=3), s.bg("b", sleep=0.5)
    wait_for(lambda: s.m["a"].active and s.m["b"].active)
    t0 = time.time()
    assert s.chat("c")[0] == 200 and time.time() - t0 < 2.5
    slow.join(), short.join()
    assert s.m["a"].state == "loaded"


def test_unload_is_called_off_when_its_client_leaves(setup):
    s = setup()
    first = s.bg("a", sleep=1.0)
    wait_for(lambda: "request a" in s.log())
    c = socket.create_connection(("127.0.0.1", s.port))
    c.sendall(b"POST /models/unload HTTP/1.1\r\nContent-Length: 14\r\n\r\n{\"model\": \"a\"}")
    wait_for(lambda: s.m["a"].draining)
    c.close()
    wait_for(lambda: not s.m["a"].draining)
    first.join()
    assert s.m["a"].state == "loaded"


def test_chunked_body_is_refused(setup):
    s = setup()
    with socket.create_connection(("127.0.0.1", s.port)) as c:
        c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n")
        head = c.recv(4096)
    assert b" 411 " in head and b"Connection: close" in head


def test_run_sh_passes_the_common_settings(tmp_path):
    """arcangel.env's settings reach the router (server/run.sh with a stand-in for the venv's python)."""
    (tmp_path / "server/.venv/bin").mkdir(parents=True)
    (tmp_path / "server/run.sh").write_text((ROOT / "server/run.sh").read_text())
    py = tmp_path / "server/.venv/bin/python"
    py.write_text('#!/bin/bash\necho "$ARCANGEL_DEVICE|$ARCANGEL_MODELS_PRESET|$*"\n')
    py.chmod(0o755)
    (tmp_path / "env").write_text("ARCANGEL_MODELS_PRESET=/m.ini\nARCANGEL_DEVICE=1\nARCANGEL_CTX=99\nARCANGEL_ASSETS=/c\n")
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "ARCANGEL_CONFIG": str(tmp_path / "env"), "ONEAPI_ROOT": "/nonexistent"}
    out = subprocess.run(["bash", str(tmp_path / "server/run.sh")], env=env, capture_output=True, text=True).stdout
    assert out.startswith("1|/m.ini|") and "--n-ctx 99" in out and "--assets /c" in out and "--model " not in out
