"""How the caller gets a seat when no join token was pasted: it asks the app for one.

An app that uses LiveKit already has an endpoint its own front end calls to start
a session. Point the caller at it and every call starts a fresh session, which is
what running several callers in a row needs. A pasted token opens one session only.
"""

import http.client
import ipaddress
import json
import os
import socket
import urllib.request
from urllib.parse import urlparse

TOKEN_KEYS = ("token", "participantToken", "participant_token")
URL_KEYS = ("url", "serverUrl", "server_url", "livekitUrl", "livekit_url", "wsUrl", "ws_url")


def find(data, keys: tuple[str, ...]) -> str:
    """The first text value stored under one of these names, however deep the reply nests it."""
    todo = [data]
    while todo:
        item = todo.pop(0)
        if isinstance(item, dict):
            for key in keys:
                if isinstance(item.get(key), str) and item[key]:
                    return item[key]
            todo.extend(item.values())
        elif isinstance(item, list):
            todo.extend(item)
    return ""


def check(endpoint: str, hosted: bool | None = None) -> None:
    """Refuse addresses a public deployment must never be pointed at."""
    parts = urlparse(endpoint)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("The session endpoint should be an http or https address.")
    hosted = bool(os.environ.get("K_SERVICE")) if hosted is None else hosted
    if not hosted:
        return  # on your own machine, localhost is the point
    if parts.scheme != "https":
        raise ValueError("On the hosted site the session endpoint has to be https.")
    for info in socket.getaddrinfo(parts.hostname, parts.port or 443):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise ValueError("The hosted site only calls public addresses. Run Test Caller locally to reach a private one.")


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def fetch_seat(endpoint: str, auth: str = "", url: str = "") -> tuple[str, str]:
    """Ask the app for a fresh session. Returns the LiveKit address and a join token."""
    check(endpoint)
    headers = {"content-type": "application/json", "accept": "application/json"}
    if auth:
        headers["authorization"] = auth
    request = urllib.request.Request(endpoint, data=b"{}", headers=headers, method="POST")
    with urllib.request.build_opener(_NoRedirects).open(request, timeout=45) as reply:
        try:
            raw = reply.read(1_000_000)
        except http.client.IncompleteRead as cut:  # a reply with no length can end early through a proxy
            raw = cut.partial
    try:
        data = json.loads(raw)
    except ValueError:
        raise ValueError("The session endpoint replied, but not with JSON.") from None
    token, url = find(data, TOKEN_KEYS), find(data, URL_KEYS) or url
    if not token:
        raise ValueError("The session endpoint replied, but there was no join token in the reply.")
    if not url.startswith(("wss://", "ws://")):
        raise ValueError("The session endpoint gave no LiveKit address. Fill in the LiveKit URL as well.")
    return url, token
