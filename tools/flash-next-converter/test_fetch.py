"""A part of a checkpoint's file arrives whole over connections that fail or go slow."""
import threading

import httpx
import pytest

import fetch

DATA = bytes(range(256)) * 64            # 16 KiB


def source(handler):
    s = fetch.Source.__new__(fetch.Source)
    s.base, s._local, s._urls, s._url_lock = "https://hub/", threading.local(), {"f": "https://cdn/f"}, threading.Lock()
    s._local.s = httpx.Client(transport=httpx.MockTransport(handler))
    s._cdn = lambda f, refresh=False: "https://cdn/f"
    return s


def part(request):
    a, b = request.headers["Range"].removeprefix("bytes=").split("-")
    return int(a), int(b) + 1


def test_a_slow_connection_is_dropped_and_the_next_goes_on_from_where_it_stopped(monkeypatch):
    clock = iter(range(0, 10 ** 6, fetch.STALL_S + 1))           # every reading finds a window past
    monkeypatch.setattr(fetch.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    asked = []

    def handler(request):
        a, b = part(request)
        asked.append((a, b))
        slow = len(asked) == 1

        def body():
            yield DATA[a:a + 1000] if slow else DATA[a:b]
            if slow:
                yield b"\0" * 10 ** 9                             # never read: the connection is dropped first
        return httpx.Response(206, content=body())

    assert source(handler)._range("f", 100, 9000) == DATA[100:9000]
    assert asked == [(100, 9000), (1100, 9000)]


def test_a_part_that_never_comes_is_an_error_not_a_wait(monkeypatch):
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    with pytest.raises(IOError, match="range f 0-10"):
        source(lambda request: httpx.Response(503))._range("f", 0, 10)
