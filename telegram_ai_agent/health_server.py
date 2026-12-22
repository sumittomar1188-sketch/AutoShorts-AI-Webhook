"""Minimal dependency-free liveness/readiness HTTP endpoint for containers."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import http.client
import logging
import os
import threading
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)
_ready = threading.Event()


def mark_ready(value: bool) -> None:
    if value:
        _ready.set()
    else:
        _ready.clear()


def is_ready() -> bool:
    return _ready.is_set()


class HealthServer:
    def __init__(self, port: int, *, host: str = "0.0.0.0", oauth_callback_port: int = 8765):
        self._ready = _ready
        self._server = ThreadingHTTPServer((host, port), self._handler_type(oauth_callback_port))
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, name="health-http", daemon=True)

    @staticmethod
    def configured_port() -> int:
        raw = os.environ.get("X_ZOHO_CATALYST_LISTEN_PORT") or os.environ.get("PORT") or "9000"
        try:
            port = int(raw)
        except ValueError:
            raise ValueError("HTTP health port must be an integer") from None
        if not 1 <= port <= 65535:
            raise ValueError("HTTP health port must be between 1 and 65535")
        return port

    def _handler_type(self, oauth_callback_port: int):
        ready = self._ready

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/health/live":
                    status, payload = 200, b"live\n"
                elif self.path == "/health/ready":
                    status, payload = (200, b"ready\n") if ready.is_set() else (503, b"not-ready\n")
                elif urlsplit(self.path).path == "/youtube/oauth/callback":
                    self._proxy_oauth_callback()
                    return
                else:
                    status, payload = 404, b"not-found\n"
                self.send_response(status)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)

            def _proxy_oauth_callback(self):
                # The only destination is loopback and the port is deployment config.
                # Access codes/state are forwarded without logging or reflecting them.
                connection = http.client.HTTPConnection("127.0.0.1", oauth_callback_port, timeout=8)
                try:
                    connection.request("GET", self.path, headers={"Connection": "close"})
                    response = connection.getresponse()
                    body = response.read(65536)
                    status = response.status
                    content_type = response.getheader("Content-Type", "text/plain; charset=utf-8")
                except Exception as exc:
                    logger.warning("OAuth callback proxy could not reach local handler",
                                   extra={"exception_class": type(exc).__name__})
                    status, body, content_type = 503, b"OAuth callback is temporarily unavailable.\n", "text/plain; charset=utf-8"
                finally:
                    connection.close()
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, _format, *_args):
                return

        return Handler

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    def start(self) -> None:
        self._thread.start()
        logger.info("Container health listener started", extra={"listen_port": self.port})

    def close(self) -> None:
        self._ready.clear()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)
        if self._thread.is_alive():
            raise RuntimeError("Health listener did not stop within the deadline")
