from http.server import BaseHTTPRequestHandler, HTTPServer
import threading
from urllib.request import urlopen
from urllib.error import HTTPError

import pytest

from telegram_ai_agent.health_server import HealthServer, mark_ready


def test_health_listener_exposes_only_live_and_ready_state():
    mark_ready(False)
    server = HealthServer(0, host="127.0.0.1")
    server.start()
    try:
        base = f"http://127.0.0.1:{server.port}"
        assert urlopen(base + "/health/live", timeout=2).status == 200
        with pytest.raises(HTTPError) as not_ready:
            urlopen(base + "/health/ready", timeout=2)
        assert not_ready.value.code == 503
        mark_ready(True)
        assert urlopen(base + "/health/ready", timeout=2).read() == b"ready\n"
        with pytest.raises(HTTPError) as not_found:
            urlopen(base + "/anything", timeout=2)
        assert not_found.value.code == 404
    finally:
        server.close()
        mark_ready(False)


def test_oauth_callback_route_proxies_only_to_configured_loopback_handler():
    received = []

    class Callback(BaseHTTPRequestHandler):
        def do_GET(self):
            received.append(self.path)
            body = b"callback handled"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            return

    callback = HTTPServer(("127.0.0.1", 0), Callback)
    thread = threading.Thread(target=callback.serve_forever, daemon=True)
    thread.start()
    server = HealthServer(0, host="127.0.0.1", oauth_callback_port=callback.server_port)
    server.start()
    try:
        response = urlopen(
            f"http://127.0.0.1:{server.port}/youtube/oauth/callback?code=synthetic&state=opaque",
            timeout=2,
        )
        assert response.read() == b"callback handled"
        assert received == ["/youtube/oauth/callback?code=synthetic&state=opaque"]
    finally:
        server.close()
        callback.shutdown()
        callback.server_close()
        thread.join(timeout=2)
