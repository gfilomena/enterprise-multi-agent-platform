import pytest

from emap.tools.url_guard import UnsafeUrlError, assert_public_url

DNS = {
    "example.com": ["93.184.216.34"],
    "localhost": ["127.0.0.1"],
    "internal.corp": ["10.1.2.3"],
    "rebind.evil": ["93.184.216.34", "169.254.169.254"],
    "empty.invalid": [],
}


def resolver(host: str) -> list[str]:
    return DNS[host]


def test_public_url_is_allowed() -> None:
    assert assert_public_url("https://example.com/page?q=1", resolver)
    assert assert_public_url("http://93.184.216.34/", resolver)


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/x",
        "gopher://example.com",
        "https://user:pw@example.com/",
        "https://example.com:22/",
        "http://localhost/admin",
        "http://127.0.0.1/",
        "http://10.0.0.5/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",  # cloud metadata endpoint
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",  # IPv4-mapped IPv6 bypass attempt
        "http://100.64.0.1/",  # carrier-grade NAT range
        "http://internal.corp/",
        "http://rebind.evil/",  # one private record among public ones is enough
        "http://empty.invalid/",
        "http:///nohost",
    ],
)
def test_unsafe_urls_are_rejected(url: str) -> None:
    with pytest.raises(UnsafeUrlError):
        assert_public_url(url, resolver)
