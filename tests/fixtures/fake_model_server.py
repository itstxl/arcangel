"""Stands in for inkling_server.py --model ... in tests/test_router.py: the same endpoints, no engine."""
import argparse
import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
for a in ("--model", "--name", "--host", "--port", "--metrics-port", "--n-ctx"):
    ap.add_argument(a)
ap.add_argument("--broken", action="store_true")
args = ap.parse_args()


def log(event):
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(f"{event} {args.name}\n")


if args.broken:
    sys.exit(3)
log("start")


def stop(*_):
    log("saved")
    os._exit(0)


signal.signal(signal.SIGTERM, stop)


def watch():
    while os.read(0, 100):
        pass
    log("orphaned")
    os._exit(0)


threading.Thread(target=watch, daemon=True).start()


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def reply(self, data):
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({"/health": b"{}",
                    "/v1/models": json.dumps({"data": [{"id": args.name, "context_length": int(args.n_ctx or 1)}]}).encode(),
                    "/stats": json.dumps({"name": args.name}).encode(),
                    "/metrics": b"# HELP x_total X.\n# TYPE x_total counter\nx_total 1\nx_total{a=\"b\"} 2\n"
                                b"# HELP y Y.\n# TYPE y gauge\ny{model=\"own\"} 3\n"}[self.path])

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body.get("crash"):
            os._exit(139)
        log("request")
        if not body.get("stream"):
            time.sleep(body.get("sleep", 0))
            return self.reply(json.dumps({"by": args.name, "env": os.environ.get("ARCANGEL_X"), "path": self.path}).encode())
        self.send_response(200)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            for i in range(body["stream"]):
                self.wfile.write(b"4\r\n%04d\r\n" % i)
                self.wfile.flush()
                time.sleep(0.05)
            self.wfile.write(b"0\r\n\r\n")
        except OSError:
            log("client-left")


ThreadingHTTPServer((args.host, int(args.port)), H).serve_forever()
