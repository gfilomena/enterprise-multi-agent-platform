"""SSRF guard. Every URL an agent wants to fetch (and every redirect hop) must pass
`assert_public_url` first. Pure and resolver-injectable so it is fully testable.

Known limit: validating then connecting is racy under DNS rebinding. A real fetch tool
must connect to the IP returned by the same resolution it validated.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable, Sequence
from urllib.parse import urlsplit

Resolver = Callable[[str], Sequence[str]]
ALLOWED_SCHEMES = frozenset({"http", "https"})
ALLOWED_PORTS = frozenset({None, 80, 443})


class UnsafeUrlError(ValueError):
    """The URL points somewhere an agent must never reach."""


def system_resolver(host: str) -> Sequence[str]:
    return [str(info[4][0]) for info in socket.getaddrinfo(host, None)]


def _check_ip(raw: str) -> None:
    addr = ipaddress.ip_address(raw)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped  # ::ffff:127.0.0.1 must not slip through
    if not addr.is_global:  # private, loopback, link-local (cloud metadata), reserved...
        raise UnsafeUrlError(f"address {raw} is not publicly routable")


def assert_public_url(url: str, resolver: Resolver = system_resolver) -> str:
    parts = urlsplit(url)
    if parts.scheme not in ALLOWED_SCHEMES:
        raise UnsafeUrlError(f"scheme {parts.scheme!r} is not allowed")
    if parts.username is not None or parts.password is not None:
        raise UnsafeUrlError("credentials in URL are not allowed")
    host = parts.hostname
    if not host:
        raise UnsafeUrlError("URL has no host")
    if parts.port not in ALLOWED_PORTS:
        raise UnsafeUrlError(f"port {parts.port} is not allowed")
    try:
        ips: Sequence[str] = [str(ipaddress.ip_address(host))]
    except ValueError:
        ips = resolver(host)
    if not ips:
        raise UnsafeUrlError(f"host {host!r} did not resolve")
    for ip in ips:  # ALL records must be public, a single private one is enough to reject
        _check_ip(ip)
    return url
