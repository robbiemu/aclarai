"""A local POST endpoint. Only authenticated wake-ups reach the inbox."""

from __future__ import annotations

import re
import socketserver
import threading
from collections.abc import Callable
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
from typing import cast

from .onboarding import SetupError


class _Server(socketserver.TCPServer):
    allow_reuse_address = True
    request_queue_size = 32
    deliver: Callable[[bytes, str], None]

    def handle_error(self, request, client_address):
        # Do not print exceptions, request lines, headers or client metadata.
        pass


class _Handler(BaseHTTPRequestHandler):
    timeout = 3

    def log_message(self, *args):
        pass

    def _reply(self, code: int) -> None:
        self.close_connection = True
        self.send_response_only(code)
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def send_error(self, code, message=None, explain=None):
        del message, explain
        self._reply(code)

    def do_POST(self) -> None:
        if self.path != "/hindsight":
            self._reply(404)
            return
        lengths = self.headers.get_all("Content-Length", [])
        signatures = self.headers.get_all("X-Hindsight-Signature-V2", [])
        if (
            "Transfer-Encoding" in self.headers
            or "Content-Encoding" in self.headers
            or len(lengths) != 1
            or not re.fullmatch("[0-9]{1,5}", lengths[0])
            or not 0 < int(lengths[0]) <= 65536
        ):
            self._reply(400)
            return
        if len(signatures) != 1:
            self._reply(401)
            return
        body = self.rfile.read(int(lengths[0]))
        if len(body) != int(lengths[0]):
            self._reply(400)
            return
        try:
            cast(_Server, self.server).deliver(body, signatures[0])
        except PermissionError:
            self._reply(401)
            return
        except ValueError:
            self._reply(400)
            return
        except Exception:
            # Let the sender retry if private storage is unavailable.
            self._reply(503)
            return
        self._reply(204)


@contextmanager
def listen(port: int, deliver: Callable[[bytes, str], None]):
    """Keep ingestion responsive while the foreground consumer reconciles."""
    try:
        server = _Server(("127.0.0.1", port), _Handler)
    except OSError as exc:
        raise SetupError("cannot_bind_local_webhook_port") from exc
    with server:
        server.deliver = deliver
        thread = threading.Thread(
            target=server.serve_forever, args=(0.1,), name="aclarai-webhook"
        )
        thread.start()
        try:
            yield server.server_address[1]
        finally:
            server.shutdown()
            thread.join()
