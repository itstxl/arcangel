"""Router mode: one address for several models, one of them loaded at a time (like llama-server's router mode).

inkling_server.py started without --model comes here. Every model runs in a process of its own (inkling_server.py
--model ... on a free localhost port), started when a request names it. When there is no room (--models-max), the least
recently used model is stopped first: its running requests finish and its process ends, which gives the card's memory and the pinned RAM back. The router itself never opens the engine library.

Which model gets the card, when several are asked for: a request for a loaded model runs at once, unless a request for
another model has waited until the loaded one had its --models-min-seconds. From then on new requests for the loaded model
wait too, so that a busy model cannot keep the others out, and two busy ones do not switch at every request.
"""
import argparse
import configparser
import http.client
import json
import os
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROUTER_KEYS = ("alias", "model")  # keys of a preset that are not passed on as they are
RESERVED = {"host", "port", "name", "metrics-port", "metrics-host"}  # the router's own business
PATHS = {"model", "mmproj", "assets", "lib", "spec-dspark", "spec-dflash2"}
ENV_KEY = re.compile(r"[A-Z][A-Z0-9_]*$")
# Variables that are options too (some only server/run.sh reads). A preset may use either name: the later layer wins.
ENV_OPTIONS = {"ARCANGEL_" + k: v for k, v in {
    "MODEL": "model", "HOST": "host", "PORT": "port", "METRICS_PORT": "metrics-port", "METRICS_HOST": "metrics-host",
    "CTX": "n-ctx", "KV_BITS": "kv-bits", "REASONING": "reasoning-effort", "CHUNK": "chunk", "ASSETS": "assets",
    "STASH_RAM_GB": "stash-ram-gb", "DEVICES": "devices",
    "MMPROJ": "mmproj", "IMAGE_MAX_TOKENS": "image-max-tokens", "SPEC_K": "spec-draft-k",
    "DFLASH2": "spec-dflash2", "SPEC": "spec-copy"}.items()}
OPTION_ENV = {**{v: k for k, v in ENV_OPTIONS.items()}, "spec-dspark": "ARCANGEL_SPEC"}
SHARD = re.compile(r"-(\d{5})-of-\d{5}$")


class RouterError(Exception):
    """An answer other than a model's: HTTP status and message."""

    def __init__(self, code, message, kind="invalid_request_error"):
        super().__init__(message)
        self.code, self.kind = code, kind


class ClientGone(Exception):
    pass


def servable(arch):
    return arch in ("qwen4exp", "nemochonk") or arch.startswith("inkling")


def add_router_args(ap):
    env = os.environ.get
    ap.add_argument("--models-dir", default=env("ARCANGEL_MODELS_DIR") or None,
                    help="router mode (no --model): offer every supported GGUF in this folder and its subfolders, named after "
                         "its file; requests pick one with \"model\" (default: ARCANGEL_MODELS_DIR)")
    ap.add_argument("--models-preset", default=env("ARCANGEL_MODELS_PRESET") or None,
                    help="router mode: an INI file with a [name] section of settings for each model, see docs/usage.md "
                         "(default: ARCANGEL_MODELS_PRESET)")
    ap.add_argument("--models-max", type=int, default=int(env("ARCANGEL_MODELS_MAX") or 1),
                    help="router mode: models loaded at the same time (default: ARCANGEL_MODELS_MAX, else 1)")
    ap.add_argument("--models-min-seconds", type=float, default=float(env("ARCANGEL_MODELS_MIN_SECONDS") or 30),
                    help="router mode: a model stays loaded at least this long before it makes room for another "
                         "(default: ARCANGEL_MODELS_MIN_SECONDS, else 30)")
    ap.add_argument("--default-model", default=env("ARCANGEL_DEFAULT_MODEL") or None,
                    help="router mode: the model to load at start, and for requests that name none "
                         "(default: ARCANGEL_DEFAULT_MODEL)")


def split_args(argv):
    """(the router's settings, the other arguments, which every model gets)."""
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    add_router_args(ap)
    return ap.parse_known_args(argv)


class Model:
    """One model on offer and, while loaded, its process. The router's condition guards everything that changes."""

    def __init__(self, name, path, argv=(), env=None, aliases=()):
        self.name, self.path, self.argv, self.env = name, str(path), list(argv), dict(env or {})
        self.aliases = list(aliases)
        self.n_ctx = None
        self.state = "unloaded"  # -> loading -> loaded -> unloading -> unloaded
        self.draining = False  # to be stopped: takes no new requests
        self.active = 0  # requests running on it
        self.ready_at = self.last_used = 0.0
        self.failures, self.error = 0, None  # loads that failed so far, and the last one's message
        self.proc = self.port = self.info = None


def read_presets(path, base=()):
    """The models of an INI file. A key is a command line option without its dashes, or an environment variable in
    capitals; [*] holds defaults for every model. "true" passes an option without a value, "false" leaves it out."""
    path = Path(path)
    ini = configparser.ConfigParser(delimiters=("=",), comment_prefixes=("#", ";"), interpolation=None, default_section="*")
    ini.optionxform = str
    with open(path, encoding="utf-8") as f:
        ini.read_file(f)
    out, common = [], dict(ini.defaults())
    for name in ini.sections():
        own = {k: v for k, v in ini[name].items() if k not in common or common[k] != v}
        if not own.get("model"):
            raise ValueError(f"{path}: [{name}] has no model = /path/to/file.gguf")
        argv, env = preset_args(f"{path}: [{name}]", (common, own), base, path.parent)
        aliases = [a.strip() for a in own.get("alias", "").split(",") if a.strip()]
        out.append(Model(name, path.parent / Path(own["model"]).expanduser(), argv, env, aliases))
    return out, preset_args(f"{path}: [*]", (common,), base, path.parent)


def without(argv, option):
    """argv without --option and its value."""
    out, skip = [], False
    for i, a in enumerate(argv):
        if skip:
            skip = False
        elif a == "--" + option:
            skip = i + 1 < len(argv) and not argv[i + 1].startswith("--")
        elif not a.startswith(f"--{option}="):
            out.append(a)
    return out


def preset_args(where, layers, base=(), folder=Path(".")):
    """(arguments, environment) of settings given in layers, each winning over the ones before it and over base."""
    opts, env = {}, {}
    for layer in layers:
        for k, v in layer.items():
            if k in ROUTER_KEYS:
                continue
            opt = k.lstrip("-")
            if ENV_KEY.match(k):
                if k == "ARCANGEL_OFFLOAD":
                    k = "INK_OFFLOAD"
                opt = ENV_OPTIONS.get(k)
                if opt is None:
                    env[k] = v
                    continue
                if k == "ARCANGEL_SPEC":
                    opts["spec-copy"], opts["spec-dspark"] = str(v == "copy"), v if v.endswith(".gguf") else "false"
                    continue
                if v == "" or (k == "ARCANGEL_DFLASH2" and v.lower() in ("off", "none", "0", "no")):
                    v = "false"
            if opt in RESERVED or opt == "model":
                raise ValueError(f"{where}: {k} is set by the router" if opt != "model" else f"{where}: use model = ... for {k}")
            opts[opt] = v
    argv = list(base)
    for opt, v in opts.items():
        argv = without(argv, opt)
        if opt in OPTION_ENV:
            env[OPTION_ENV[opt]] = ""  # the argument decides, not a variable of the router's own environment
        if v.lower() == "true":
            argv.append("--" + opt)
        elif v.lower() != "false":
            argv.append(f"--{opt}={folder / Path(v).expanduser() if opt in PATHS else v}")
    return argv, env


def scan_dir(folder, arch_of):
    """(name, path) of every supported model under folder: the first file of a split one, no projectors or drafters."""
    found = []
    for p in sorted(Path(folder).expanduser().rglob("*.gguf")):
        shard = SHARD.search(p.stem)
        if (shard and int(shard.group(1)) != 1) or not servable(arch_of(p)):
            continue
        found.append((SHARD.sub("", p.stem), p))
    return found


def collect_models(opts, base, arch_of):
    """The models of --models-preset and --models-dir (which adds the files no preset names, with the [*] settings)."""
    models, common = [], (list(base), {})
    if opts.models_preset:
        models, common = read_presets(opts.models_preset, base)
    known = {os.path.realpath(m.path) for m in models}
    names = {n for m in models for n in [m.name, *m.aliases]}
    if opts.models_dir:
        if not Path(opts.models_dir).expanduser().is_dir():
            raise ValueError(f"--models-dir: {opts.models_dir} is not a folder")
        for name, path in scan_dir(opts.models_dir, arch_of):
            if os.path.realpath(path) in known:
                continue
            if name in names:  # the same file name in two folders
                name = str(path.relative_to(Path(opts.models_dir).expanduser()).with_name(name))
            names.add(name)
            models.append(Model(name, path, *common))
    seen = set()
    for n in (n for m in models for n in [m.name, *m.aliases]):
        if n in seen:
            raise ValueError(f"two models are called {n}")
        seen.add(n)
    if not models:
        raise ValueError(f"no supported model found ({opts.models_dir or opts.models_preset})")
    return models


class Router:
    LOAD_TIMEOUT = 900.0  # seconds a model may take to load
    STOP_TIMEOUT = 120.0  # seconds a model may take to exit; then it is killed
    CLIENT_POLL = 0.5  # seconds between checks that a waiting request still has its client

    def __init__(self, models, command, max_loaded=1, min_seconds=30.0, default=None, version="", arch_of=None):
        self.models, self.command = models, list(command)  # command: what starts a model's server, before its arguments
        self.max_loaded, self.min_seconds, self.version = max(1, max_loaded), min_seconds, version
        self.arch_of = arch_of
        self.by_name = {n: m for m in models for n in [m.name, *m.aliases]}
        if default and default not in self.by_name:
            raise ValueError(f"--default-model {default}: not one of {', '.join(self.by_name)}")
        self.default = self.by_name[default] if default else models[0] if len(models) == 1 else None
        self.cond = threading.Condition()
        self.waiting = []  # requests not running yet, oldest first
        self.switching = False  # one load / unload at a time
        self.closing = False
        self.started = time.time()
        self.loads = {m.name: 0 for m in models}
        self.load_failures = {m.name: 0 for m in models}
        self.load_seconds = {m.name: 0.0 for m in models}

    # ---- which model

    def find(self, name):
        """The model a request names; without a name the default, else the one that is loaded."""
        if name:
            m = self.by_name.get(name) if isinstance(name, str) else None
            if m is None:
                raise RouterError(404, f"no model {name!r} here; there are: {', '.join(m.name for m in self.models)}", "model_not_found")
            return m
        if self.default is not None:
            return self.default
        with self.cond:  # the loaded one, else the one being loaded, else the last one used
            order = {"loaded": 2, "loading": 1}
            m = max(self.models, key=lambda m: (order.get(m.state, 0), m.last_used))
            if m.state != "loading" and not m.last_used:
                raise RouterError(400, f"the request names no \"model\"; there are: {', '.join(m.name for m in self.models)}")
        return m

    def check_file(self, m):
        """Before anything is unloaded for it: a model on a drive that is not mounted must not cost the loaded one."""
        try:
            with open(m.path, "rb"):
                pass
        except OSError as e:
            raise RouterError(404, f"model {m.name}: cannot read {m.path} ({e.strerror}); is its drive mounted?", "model_not_found") from e
        if self.arch_of is not None and not servable(self.arch_of(m.path)):
            raise RouterError(400, f"model {m.name}: {m.path} is not a model ArcAngel supports")

    # ---- loading and unloading

    def acquire(self, m, gone=None):
        """Wait until model m is loaded and may take this request, loading it if needed. release() must follow."""
        ticket = (m, object())
        if m.state != "loaded":
            self.check_file(m)
        with self.cond:
            failures = m.failures
            self.waiting.append(ticket)
            try:
                while True:
                    if self.closing:
                        raise RouterError(503, "the server is shutting down", "unavailable")
                    if m.state == "loaded" and not m.draining:
                        m.active += 1
                        m.last_used = time.time()
                        return
                    if m.failures != failures:
                        raise RouterError(503, f"model {m.name} could not be loaded: {m.error}", "model_load_failed")
                    self._schedule()
                    self.cond.wait(self.CLIENT_POLL)
                    if gone is not None and gone():
                        raise ClientGone()
            finally:
                self.waiting.remove(ticket)
                if all(w[0].state == "loaded" for w in self.waiting):  # nobody waits for another model any more
                    for x in self.models:
                        x.draining = False
                self.cond.notify_all()

    def release(self, m):
        with self.cond:
            m.active -= 1
            m.last_used = time.time()
            self.cond.notify_all()

    def _schedule(self):
        """Under cond: start loading the model whose request has waited longest, or make room for it."""
        if self.switching or self.closing:
            return
        want = next((m for m, _ in self.waiting if m.state == "unloaded"), None)
        if want is None:
            return
        held = [m for m in self.models if m.state != "unloaded"]
        victim = None
        if len(held) >= self.max_loaded:
            now = time.time()
            old = [m for m in held if m.state == "loaded" and now - m.ready_at >= self.min_seconds]
            idle = [m for m in old if not m.active]
            victim = next((m for m in held if m.draining), None)
            if victim is None or (victim.active and idle):  # an idle one if there is one, else the least recently used
                if not old:
                    return
                if victim is not None:
                    victim.draining = False
                victim = min(idle or old, key=lambda m: m.last_used)
                victim.draining = True
            if victim.active:
                return
            victim.state = "unloading"
        self.switching = True
        # not in the request's thread: the load goes on when its client leaves
        threading.Thread(target=self._switch, args=(victim, want), name="switch", daemon=True).start()

    def _switch(self, victim, want):
        try:
            if victim is not None:
                self._stop(victim)
            if want is not None:
                self._start(want)
        finally:
            with self.cond:
                self.switching = False
                self.cond.notify_all()

    def _start(self, m):
        t0 = time.time()
        with self.cond:
            if self.closing:
                return
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            env = {**os.environ, "ARCANGEL_METRICS_PORT": "0", **m.env, "ARCANGEL_ROUTER_CHILD": "1"}
            cmd = [*self.command, "--model", m.path, *m.argv, "--host", "127.0.0.1", "--port", str(port),
                   "--metrics-port", "0", "--name", m.name]
            print(f"router: loading {m.name}", flush=True)
            m.state, m.port, m.info, m.error = "loading", port, None, None
            try:
                # The pipe tells the model's server that the router is gone, however it ended. A session of its own:
                # Ctrl-C reaches it through the router only.
                m.proc = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, start_new_session=True)
            except OSError as e:
                self._failed(m, str(e))
                return
            proc = m.proc
        error = None
        while True:
            if proc.poll() is not None:
                error = f"its process ended with {exit_text(proc.returncode)} (see the log)"
            elif time.time() - t0 > self.LOAD_TIMEOUT:
                error = f"not ready after {self.LOAD_TIMEOUT:.0f} s"
                self._end(m, proc, kill=True)
            else:
                try:
                    code, _ = self.ask(port, "/health", timeout=5)
                    if code == 200:
                        m.info = json.loads(self.ask(port, "/v1/models", timeout=5)[1])["data"][0]
                        break
                except (OSError, http.client.HTTPException, ValueError, LookupError):
                    pass
                time.sleep(0.1)
                continue
            with self.cond:
                self._failed(m, error)
            return
        with self.cond:
            m.state, m.draining = "loaded", False
            m.ready_at = m.last_used = time.time()
            self.loads[m.name] += 1
            self.load_seconds[m.name] = m.ready_at - t0
            self.cond.notify_all()
        print(f"router: {m.name} ready in {m.ready_at - t0:.1f} s", flush=True)
        threading.Thread(target=self._watch, args=(m, proc), name=f"watch-{m.name}", daemon=True).start()

    def _failed(self, m, error):
        """Under cond."""
        m.state, m.proc, m.port, m.draining = "unloaded", None, None, False
        m.failures, m.error = m.failures + 1, error
        self.load_failures[m.name] += 1
        print(f"router: {m.name} could not be loaded: {error}", flush=True)
        self.cond.notify_all()

    def _watch(self, m, proc):
        """A loaded model whose process ends by itself (a crash): the next request loads it again."""
        code = proc.wait()
        with self.cond:
            crashed = m.proc is proc and m.state == "loaded"
            if crashed:
                m.state = "unloading"  # until its card processes are gone too
        if crashed:
            group_gone(proc.pid)
        with self.cond:
            if crashed and m.proc is proc:
                m.state, m.proc, m.port, m.draining = "unloaded", None, None, False
                proc.stdin.close()
                print(f"router: {m.name} ended by itself with {exit_text(code)}; the next request loads it again", flush=True)
                self.cond.notify_all()

    def _stop(self, m):
        t0 = time.time()
        print(f"router: unloading {m.name}", flush=True)
        self._end(m, m.proc)
        with self.cond:
            m.state, m.proc, m.port, m.draining = "unloaded", None, None, False
            self.cond.notify_all()
        print(f"router: {m.name} unloaded in {time.time() - t0:.1f} s", flush=True)

    def _end(self, m, proc, kill=False):
        if not kill:
            proc.terminate()
            try:
                proc.wait(self.STOP_TIMEOUT)
            except subprocess.TimeoutExpired:
                print(f"router: {m.name} did not exit within {self.STOP_TIMEOUT:.0f} s; killing it", flush=True)
                kill = True
        if kill:
            proc.kill()
            proc.wait()
        proc.stdin.close()
        group_gone(proc.pid)

    def unload(self, m, wait_s=600.0, gone=None):
        """POST /models/unload: let its requests finish, then stop it. False if it stayed busy for wait_s."""
        deadline = time.time() + wait_s
        with self.cond:
            while m.state != "unloaded":
                if m.state == "loaded":
                    m.draining = True
                    if not m.active and not self.switching:
                        self.switching, m.state = True, "unloading"
                        break
                if time.time() > deadline or self.closing:
                    m.draining = False
                    self.cond.notify_all()
                    return False
                self.cond.wait(self.CLIENT_POLL)
                if gone is not None and gone():
                    m.draining = False
                    self.cond.notify_all()
                    raise ClientGone()
            else:
                return True
        self._switch(m, None)
        return True

    def shutdown(self):
        """Stop every model's process, at the same time: docker stop does not wait long."""
        with self.cond:
            self.closing = True
            procs = [(m, m.proc) for m in self.models if m.proc is not None]
            self.cond.notify_all()
        ends = [threading.Thread(target=self._end, args=mp) for mp in procs]
        for t in ends:
            t.start()
        for t in ends:
            t.join()

    # ---- what the router answers itself

    @staticmethod
    def ask(port, path, timeout=5):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        try:
            c.request("GET", path)
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def list_models(self):
        out = []
        for m in self.models:
            d = {"id": m.name, "object": "model", "created": int(self.started), "owned_by": "arcangel"}
            if m.n_ctx:
                d.update(context_length=m.n_ctx, meta={"n_ctx": m.n_ctx})
            d.update(m.info or {})  # what it said itself when it was last loaded
            d.update(id=m.name, aliases=[m.name, *m.aliases], status={"value": m.state})
            if m.error and m.state == "unloaded":
                d["status"].update(failed=True, error=m.error)
            out.append(d)
        return {"object": "list", "data": out}

    def metrics(self):
        """The router's own metrics and those of every loaded model, with a "model" label."""
        g = "arcangel_router_"
        fams = {}

        def add(name, kind, text, samples):
            fams[name] = [f"# HELP {name} {text}", f"# TYPE {name} {kind}", *samples]

        with self.cond:
            models = [(m.name, int(m.state == "loaded"), m.port if m.state == "loaded" else None) for m in self.models]
            waiting = len(self.waiting)
        lab = {n: f'{{model="{label_text(n)}"}}' for n, _, _ in models}
        add(g + "model_loaded", "gauge", "1 while the model is loaded.", [f"{g}model_loaded{lab[n]} {v}" for n, v, _ in models])
        add(g + "requests_waiting", "gauge", "Requests waiting for their model to be loaded.", [f"{g}requests_waiting {waiting}"])
        for name, kind, text, d in (("loads_total", "counter", "Times the model was loaded.", self.loads),
                                    ("load_failures_total", "counter", "Times loading the model failed.", self.load_failures),
                                    ("last_load_seconds", "gauge", "How long the model's last load took.", self.load_seconds)):
            add(g + name, kind, text, [f"{g}{name}{lab[n]} {d[n]:g}" for n, _, _ in models])
        for n, _, port in models:
            if port is None:
                continue
            try:
                code, data = self.ask(port, "/metrics")
            except (OSError, http.client.HTTPException):
                continue
            if code == 200:
                merge_metrics(fams, data.decode("utf-8", "replace"), n)
        return "\n".join(line for f in fams.values() for line in f) + "\n"


def group_gone(pgid, timeout=10.0):
    """Wait for the processes a model's server started (one a card, with --devices): they hold the cards' memory and end a
    moment after it. What is left then is killed."""
    end, killed = time.time() + timeout, False
    while True:
        try:
            while os.waitpid(-pgid, os.WNOHANG)[0]:  # in a container they become ours to reap
                pass
        except ChildProcessError:
            pass
        try:
            os.killpg(pgid, signal.SIGKILL if time.time() > end and not killed else 0)
        except (ProcessLookupError, PermissionError):
            return
        if time.time() > end:
            if killed and time.time() > end + 5:
                return
            killed = True
        time.sleep(0.05)


def exit_text(code):
    return f"signal {-code}" if code < 0 else f"exit code {code}"


def label_text(s):
    return s.replace("\\", r"\\").replace('"', r"\"").replace("\n", r"\n")


def merge_metrics(fams, text, model):
    """Add one model's exposition to fams (family -> lines): a family of several models must be in one piece."""
    fam, tag = None, f'model="{label_text(model)}"'
    for line in text.splitlines():
        if line.startswith("# "):
            _, _, name, *_ = line.split(" ", 3)
            if name != fam:
                fam, fresh = name, name not in fams
                fams.setdefault(name, [])
            if fresh:
                fams[name].append(line)
        elif line:
            name = re.match(r"[A-Za-z0-9_:]+", line).group()
            rest = line[len(name):]
            if not rest.startswith("{"):
                rest = f"{{{tag}}}{rest}"
            elif not re.search(r'[{,]model="', rest):
                rest = f"{{{tag}{'' if rest[1] == '}' else ','}{rest[1:]}"
            fams.setdefault(fam or name, []).append(name + rest)


def make_handler(router, metrics_only=False):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *a):
            pass

        def gone(self):
            """The client closed the connection (readable with no data = EOF)."""
            try:
                r, _, _ = select.select([self.connection], [], [], 0)
                return bool(r) and self.connection.recv(1, socket.MSG_PEEK) == b""
            except OSError:
                return True

        def _send(self, code, data, kind="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj).encode())

        def _error(self, e):
            self._json(e.code, {"error": {"message": str(e), "type": e.kind}})

        def do_GET(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            if path == "/metrics":
                return self._send(200, router.metrics().encode(), "text/plain; version=0.0.4; charset=utf-8")
            loaded = [m for m in router.models if m.state == "loaded"]
            if path == "/health":
                return self._json(200, {"status": "ok", "version": router.version, "router": True, "loaded": [m.name for m in loaded]})
            if not metrics_only and path in ("/v1/models", "/models"):
                return self._json(200, router.list_models())
            if not metrics_only and path == "/stats":  # the model used last; nothing is loaded for it
                out = {"router": True, "version": router.version, "loaded": [m.name for m in loaded]}
                if not loaded:
                    out.update(busy=bool(router.waiting), last_at=None)
                if loaded:
                    try:
                        out = {**json.loads(router.ask(max(loaded, key=lambda m: m.last_used).port, "/stats")[1]), **out}
                    except (OSError, http.client.HTTPException, ValueError, TypeError):
                        pass  # it ended just now
                return self._json(200, out)
            self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            if self.headers.get("Transfer-Encoding"):
                self.close_connection = True
                return self._json(411, {"error": {"message": "send the body with a Content-Length, not chunked"}})
            data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if metrics_only or path not in ("/v1/chat/completions", "/tokenize", "/v1/tokenize", "/models/load", "/models/unload"):
                return self._json(404, {"error": {"message": "not found"}})
            try:
                body = json.loads(data or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("not an object")
            except ValueError as e:
                return self._json(400, {"error": {"message": f"bad JSON: {e}"}})
            try:
                m = router.find(body.get("model"))
                if path == "/models/unload":
                    if not router.unload(m, gone=self.gone):
                        raise RouterError(503, f"model {m.name} is still busy", "unavailable")
                    return self._json(200, {"success": True})
                router.acquire(m, self.gone)
                try:
                    if path == "/models/load":
                        return self._json(200, {"success": True})
                    self._forward(m, path, data)
                finally:
                    router.release(m)
            except RouterError as e:
                self._error(e)
            except ClientGone:
                self.close_connection = True

        def _forward(self, m, path, data):
            """Pass the request on and the answer back byte for byte, as it comes. When the client leaves, the model's
            server sees its connection closed and stops generating."""
            sent = False
            try:
                up = socket.create_connection(("127.0.0.1", m.port), timeout=10)
            except (OSError, TypeError) as e:  # it ended just now
                raise RouterError(502, f"model {m.name} does not answer ({e}); try again", "model_crashed") from e
            self.close_connection = True  # the end of the answer is the end of the connection
            with up:
                try:
                    up.settimeout(None)
                    up.sendall(f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                               f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n".encode() + data)
                    head, watch = b"", [up, self.connection]
                    while True:
                        ready, _, _ = select.select(watch, [], [])
                        if self.connection in ready:
                            if self.gone():
                                return
                            watch = [up]  # more data from the client (a pipelined request): not served
                        if up not in ready:
                            continue
                        part = up.recv(65536)
                        if not part:
                            break
                        if not sent:
                            head += part
                            if b"\r\n\r\n" not in head:
                                continue
                            part, sent = head.replace(b"\r\n", b"\r\nConnection: close\r\n", 1), True
                        self._to_client(part)
                except OSError:
                    if sent:
                        return
            if not sent:
                raise RouterError(502, f"model {m.name} ended while it worked on the request; try again", "model_crashed")

        def _to_client(self, data):
            try:
                self.wfile.write(data)
                self.wfile.flush()
            except OSError as e:
                raise ClientGone() from e

    return Handler


class HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
            return  # a client hung up
        super().handle_error(request, client_address)


def exit_with_router():
    """In a model's server: stop as on SIGTERM when the router is gone (its end of our stdin closes)."""
    def run():
        try:
            while os.read(0, 4096):
                pass
        except OSError:
            pass
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=run, name="router-watch", daemon=True).start()


def main(opts, base, parse, arch_of, version, command):
    """opts, base: split_args' result. parse(argv, where): the server's own argument check, which exits with a message."""
    try:
        if opts.models_max < 1:
            raise ValueError("--models-max: 1 or more")
        own = parse(["--model", "-", *base], "router")  # host, port and the metrics listener
        models = collect_models(opts, base, arch_of)
        for m in models:
            before = dict(os.environ)
            os.environ.update(m.env)  # what its process will see
            try:
                args = parse(["--model", m.path, *m.argv], f"model {m.name}")
            finally:
                os.environ.clear()
                os.environ.update(before)
            m.n_ctx = max(args.n_ctxs)
        router = Router(models, command, opts.models_max, opts.models_min_seconds, opts.default_model, version, arch_of)
    except (ValueError, OSError, configparser.Error) as e:
        sys.exit(f"router: {e}")

    def on_term(signum, frame):
        def run():
            print("router: shutting down", flush=True)
            router.shutdown()
            os._exit(0)
        if not router.closing:
            threading.Thread(target=run, name="shutdown", daemon=True).start()

    httpd = HTTPServer((own.host, own.port), make_handler(router))
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    print(f"ArcAngel {version}: router, up to {router.max_loaded} loaded at a time: {', '.join(m.name for m in models)}", flush=True)
    print(f"listening on http://{own.host}:{own.port}", flush=True)
    if own.metrics_port:
        mhost = own.metrics_host or own.host
        threading.Thread(target=HTTPServer((mhost, own.metrics_port), make_handler(router, metrics_only=True)).serve_forever,
                         name="metrics", daemon=True).start()
        print(f"metrics on http://{mhost}:{own.metrics_port}/metrics", flush=True)
    if opts.default_model:
        def warm():
            try:
                router.acquire(router.default)
                router.release(router.default)
            except RouterError as e:
                print(f"router: {e}", flush=True)
        threading.Thread(target=warm, name="warm", daemon=True).start()
    httpd.serve_forever()
