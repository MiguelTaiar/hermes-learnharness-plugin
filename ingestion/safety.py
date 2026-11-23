"""SSRF safety guard with optional Hermes tools.url_safety delegation."""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable, Sequence
from urllib.parse import urlsplit

import httpx

from .errors import UnsafeUrlError

_BLOCKED_HOSTNAMES = frozenset(
    {
        "metadata.google.internal",
        "metadata.goog",
        "localhost",
    }
)
_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
_IPV4_TRANSLATED_NETWORK = ipaddress.ip_network("::ffff:0:0:0/96")
_ALWAYS_BLOCKED_NETWORKS = (
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("::ffff:169.254.0.0/112"),
    ipaddress.ip_network("100.100.100.200/32"),
    ipaddress.ip_network("fd00:ec2::254/128"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("fc00::/7"),
)


def _unwrap_ipv4(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> ipaddress.IPv4Address | None:
    if isinstance(ip, ipaddress.IPv4Address):
        return ip
    if ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    if ip in _IPV4_TRANSLATED_NETWORK:
        return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return None


def _check_ip_safe(raw_ip: str) -> str | None:
    """Return a block reason if raw_ip is unsafe/non-global, else None."""
    try:
        ip = ipaddress.ip_address(raw_ip.split("%", 1)[0])
    except ValueError:
        return f"unparseable IP address {raw_ip!r}"

    for net in _ALWAYS_BLOCKED_NETWORKS:
        if ip.version == net.version and ip in net:
            return f"blocked internal/metadata network ({net})"

    v4 = _unwrap_ipv4(ip)
    if v4 is not None:
        if v4 in _CGNAT_NETWORK:
            return "CGNAT address (100.64.0.0/10)"
        if (
            v4.is_loopback
            or v4.is_private
            or v4.is_link_local
            or v4.is_multicast
            or v4.is_reserved
            or v4.is_unspecified
            or not v4.is_global
        ):
            return f"non-public IPv4 address ({v4})"
        return None

    if (
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    ):
        return f"non-public IPv6 address ({ip})"
    return None


def _default_dns_resolve(hostname: str) -> list[str]:
    infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    return [str(info[4][0]) for info in infos if info[4]]


def assert_safe_url(
    url: str,
    *,
    resolver: Callable[[str], Sequence[str]] | None = None,
) -> str:
    """Validate URL scheme, hostname, and resolved IPs against SSRF; return URL or raise UnsafeUrlError."""
    try:
        parsed = urlsplit(url.strip())
    except ValueError as exc:
        raise UnsafeUrlError(f"Malformed URL: {exc}") from exc

    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise UnsafeUrlError(f"Unsupported URL scheme {scheme!r}; only http and https are allowed.")

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise UnsafeUrlError("URL is missing a hostname.")

    if (
        hostname in _BLOCKED_HOSTNAMES
        or hostname.endswith(".localhost")
        or hostname.endswith(".local")
    ):
        raise UnsafeUrlError(f"Blocked internal hostname: {hostname}")

    # Literal IP check (always enforced regardless of Hermes config)
    try:
        ipaddress.ip_address(hostname.split("%", 1)[0])
        is_literal_ip = True
    except ValueError:
        is_literal_ip = False

    if is_literal_ip:
        reason = _check_ip_safe(hostname)
        if reason is not None:
            raise UnsafeUrlError(f"Blocked URL to {reason}: {hostname}")

    # Delegate to Hermes's public URL safety gate when running inside Hermes (and no test resolver is injected)
    if resolver is None:
        try:
            from tools.url_safety import is_safe_url as hermes_is_safe_url  # type: ignore[import-not-found]
        except ImportError:
            hermes_is_safe_url = None
        if hermes_is_safe_url is not None:
            if not hermes_is_safe_url(url):
                raise UnsafeUrlError(f"Blocked unsafe URL by Hermes URL safety policy: {hostname}")
            return url

    if not is_literal_ip:
        resolve_fn = resolver or _default_dns_resolve
        try:
            ips = list(resolve_fn(hostname))
        except OSError as exc:
            raise UnsafeUrlError(f"DNS resolution failed for {hostname}: {exc}") from exc
        if not ips:
            raise UnsafeUrlError(f"DNS resolution returned no addresses for {hostname}")
        for raw_ip in ips:
            reason = _check_ip_safe(raw_ip)
            if reason is not None:
                raise UnsafeUrlError(f"Blocked URL resolving to {reason}: {hostname} -> {raw_ip}")

    return url


def is_safe_url(
    url: str,
    *,
    resolver: Callable[[str], Sequence[str]] | None = None,
) -> bool:
    """Boolean wrapper around assert_safe_url()."""
    try:
        assert_safe_url(url, resolver=resolver)
        return True
    except UnsafeUrlError:
        return False


def create_http_client(*, timeout: float = 15.0) -> httpx.Client:
    """Create an httpx.Client using Hermes's SSRF-safe client when available."""
    try:
        from tools.url_safety import create_ssrf_safe_client  # type: ignore[import-not-found]
    except ImportError:
        create_ssrf_safe_client = None

    if create_ssrf_safe_client is not None:
        return create_ssrf_safe_client(timeout=timeout, follow_redirects=False)

    return httpx.Client(
        timeout=timeout,
        follow_redirects=False,
        headers={"User-Agent": "Mozilla/5.0 (compatible; LearnHarnessPlugin/0.1)"},
    )
