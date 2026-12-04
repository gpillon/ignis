"""Checkpoint tensors fetched straight into RAM with HTTP range requests, at a pinned revision.

Ported from the compression study's fetcher (`real/fetch.py`): each safetensors header
is read once (cached as JSON in the work tree), then a tensor's byte range is pulled with
parallel range requests on the CDN URL the hub redirects to. Nothing touches a disk but
the small caches. The study fetched `main`; this fetches the revision the converter is
pinned to, and the index comes from that revision too.
"""
import hashlib
import json
import os
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import torch

from checkpoint import FLASH_NEXT

REPO, REVISION = FLASH_NEXT.repo, FLASH_NEXT.revision
PART = 8 << 20
WORKERS = 48             # small parts on many connections: each server gives a connection about 1 MB/s
STALL_S, STALL_BYTES = 10, 1 << 20      # a connection that gives less than this in that time is dropped: the host
                                        # often gives all 48 together no more than 7 MB/s
UNKNOWN_SPEED = 20e6                    # bytes/s, of a server not measured yet or not lately: tried early
SPEED_TTL_S, RESOLVE_S = 600, 60
DT = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16, "I64": torch.int64,
      "I32": torch.int32, "U8": torch.uint8, "BOOL": torch.bool}


def addresses(host):
    return sorted({a[4][0] for a in socket.getaddrinfo(host, 443, socket.AF_INET, socket.SOCK_STREAM)})


class Servers:
    """The addresses a host answers from. One can give a thousandth of what the next one does, for hours, and the
    name alone keeps leading back to it: every connection goes to the one that is fastest for what it already serves."""

    def __init__(self, resolve=addresses):
        self.resolve, self._lock = resolve, threading.Lock()
        self._known, self._asked, self._speed, self._busy = {}, {}, {}, {}

    def pick(self, host):
        now = time.monotonic()
        with self._lock:
            if host not in self._known or now - self._asked[host] > RESOLVE_S:
                self._asked[host] = now
                try:
                    self._known[host] = sorted({*self._known.get(host, ()), *self.resolve(host)})
                except OSError:
                    self._known.setdefault(host, [])

            def rate(ip):
                speed, at = self._speed.get(ip, (UNKNOWN_SPEED, now))
                return (speed if now - at <= SPEED_TTL_S else UNKNOWN_SPEED) / (1 + self._busy.get(ip, 0))
            ip = max(self._known[host], key=rate, default=host)
            self._busy[ip] = self._busy.get(ip, 0) + 1
            return ip

    def done(self, ip, got, seconds):
        with self._lock:
            self._busy[ip] -= 1
            self._speed[ip] = (got / max(seconds, 1e-3), time.monotonic())


class LocalFiles:
    """Files of the revision that somebody downloaded beside the run. One is used only when it is whole: its size and
    SHA-256 are the ones the hub gives for it; a file still being written is looked at again when it changes."""

    def __init__(self, folder, stated, log=print):
        self.folder, self.stated, self.log = folder, stated, log     # stated(file) -> (size, sha256)
        self._lock, self._seen, self._whole, self._expect = threading.Lock(), {}, {}, {}

    def path(self, f):
        path = os.path.join(self.folder, f)
        with self._lock:
            if f in self._whole:
                return self._whole[f]
            try:
                st = os.stat(path)
            except OSError:
                return None
            if self._seen.get(f) == (st.st_size, st.st_mtime_ns):
                return None
            if f not in self._expect:
                try:
                    self._expect[f] = self.stated(f)
                except Exception:                           # the download goes on without the file
                    return None
            size, sha = self._expect[f]
            if st.st_size != size:
                return None
            self._seen[f] = (st.st_size, st.st_mtime_ns)
            h = hashlib.sha256()
            with open(path, "rb") as r:
                while chunk := r.read(8 << 20):
                    h.update(chunk)
            if h.hexdigest() != sha:
                self.log(f"local file {f}: not the revision's bytes, downloading instead")
                return None
            self.log(f"local file {f}: whole, used instead of the download")
            self._whole[f] = path
            return path


class Source:
    def __init__(self, cache_dir, repo=REPO, revision=REVISION, log=print, weights_dir=None):
        self.base = f"https://huggingface.co/{repo}/resolve/{revision}/"
        self.cache_dir = cache_dir
        self.log = log
        self._local = threading.local()
        self._urls = {}
        self._url_lock = threading.Lock()
        self._pool = ThreadPoolExecutor(WORKERS)
        self.servers = Servers()
        self.local = LocalFiles(weights_dir, self._stated, log) if weights_dir else None
        os.makedirs(cache_dir, exist_ok=True)
        self.index = self._json_cached("model.safetensors.index.json")["weight_map"]
        self.headers = self._headers()

    # -------------------------------------------------------------- HTTP
    def _session(self):
        s = getattr(self._local, "s", None)
        if s is None:
            s = self._local.s = httpx.Client(timeout=120, follow_redirects=True)
        return s

    def _stated(self, f):
        """The size and SHA-256 the hub gives for a file of the revision."""
        h = httpx.head(self.base + f, follow_redirects=False, timeout=60).headers
        return int(h["x-linked-size"]), h["x-linked-etag"].strip('"')

    def _cdn(self, f, refresh=False):
        with self._url_lock:
            if f in self._urls and not refresh:
                return self._urls[f]
        r = httpx.head(self.base + f, follow_redirects=False, timeout=60)
        loc = r.headers.get("Location") or r.headers.get("location")
        url = loc if loc else self.base + f
        if url.startswith("/"):
            url = "https://huggingface.co" + url
        with self._url_lock:
            self._urls[f] = url
        return url

    def _range(self, f, start, end):
        """Bytes [start, end) of file f. A connection that fails or goes slow is dropped, and the next, on a
        fresh URL, goes on from where it stopped; ten in a row that give nothing are an error."""
        path = self.local and self.local.path(f)
        if path:
            with open(path, "rb") as r:
                r.seek(start)
                data = r.read(end - start)
            if len(data) == end - start:
                return data
        got, last, misses, first = bytearray(), None, 0, True
        while misses < 10:
            had = len(got)
            try:
                self._pull(f, start + had, end, got, refresh=not first)
            except Exception as e:  # network errors of any kind: retry with backoff
                last = e
            if len(got) >= end - start:
                return bytes(got[:end - start])
            first = False
            misses = misses + 1 if len(got) == had else 0
            time.sleep(2 + 3 * misses)
        raise IOError(f"range {f} {start}-{end}: {last!r}")

    def _pull(self, f, start, end, out, refresh):
        """Appends what one connection gives of bytes [start, end), and drops it when it goes slow."""
        url = httpx.URL(self._cdn(f, refresh=refresh))
        host = url.host
        ip, began, had = self.servers.pick(host), time.monotonic(), len(out)
        try:                                              # the name stays in the certificate check and the request
            with self._session().stream("GET", url.copy_with(host=ip), extensions={"sni_hostname": host},
                                        headers={"Host": host, "Range": f"bytes={start}-{end - 1}"}) as r:
                if r.status_code != 206:
                    raise IOError(f"status {r.status_code}")
                since, mark = time.monotonic(), len(out)
                for chunk in r.iter_bytes():
                    out += chunk
                    now = time.monotonic()
                    if now - since > STALL_S:
                        if len(out) - mark < STALL_BYTES:
                            return
                        since, mark = now, len(out)
        finally:
            self.servers.done(ip, len(out) - had, time.monotonic() - began)

    def file_bytes(self, f):
        """A whole small file of the revision (config, tokenizer, index)."""
        for attempt in range(10):
            try:
                r = self._session().get(self.base + f)
                if r.status_code == 200:
                    return r.content
                raise IOError(f"{f}: status {r.status_code}")
            except Exception as e:
                last = e
                time.sleep(2 + 3 * attempt)
        raise IOError(f"{f}: {last!r}")

    def _json_cached(self, f):
        path = os.path.join(self.cache_dir, f)
        if not os.path.exists(path):
            raw = self.file_bytes(f)
            with open(path + ".tmp", "wb") as out:
                out.write(raw)
            os.replace(path + ".tmp", path)
        return json.load(open(path))

    def _headers(self):
        path = os.path.join(self.cache_dir, "headers.json")
        if os.path.exists(path):
            return json.load(open(path))

        def one(f):
            n = int.from_bytes(self._range(f, 0, 8), "little")
            h = json.loads(self._range(f, 8, 8 + n))
            h.pop("__metadata__", None)
            return f, {"base": 8 + n, "t": h}
        out = dict(self._pool.map(one, sorted(set(self.index.values()))))
        with open(path + ".tmp", "w") as f:
            json.dump(out, f)
        os.replace(path + ".tmp", path)
        return out

    # -------------------------------------------------------------- tensors
    def meta(self, name):
        return self.headers[self.index[name]]["t"][name]

    def size(self, name):
        a, b = self.meta(name)["data_offsets"]
        return b - a

    def get(self, name):
        """One tensor, fetched with parallel range requests; it keeps its bytearray (no copy)."""
        f = self.index[name]
        meta = self.meta(name)
        s0, s1 = meta["data_offsets"]
        base = self.headers[f]["base"]
        buf = bytearray(s1 - s0)
        parts = [(a, min(a + PART, s1)) for a in range(s0, s1, PART)]

        def one(p):
            a, b = p
            buf[a - s0:b - s0] = self._range(f, base + a, base + b)
        list(self._pool.map(one, parts))
        if not len(buf):
            return torch.empty(meta["shape"], dtype=DT[meta["dtype"]])
        return torch.frombuffer(buf, dtype=DT[meta["dtype"]]).reshape(meta["shape"])

    def names(self, prefix, skip=()):
        return [k for k in self.index if k.startswith(prefix) and not k[len(prefix):].startswith(skip)]

    def load(self, prefix, skip=()):
        """{suffix: tensor} for every tensor under prefix; big tensors one after another
        (each already parallel), small ones after."""
        out = {}
        for k in sorted(self.names(prefix, skip), key=lambda k: -self.size(k)):
            out[k[len(prefix):]] = self.get(k)
        return out


class Prefetch:
    """Loads layer L+1's tensors on a thread while layer L computes (depth 1 or 0)."""

    def __init__(self, load_layer, depth=1):
        self.load_layer = load_layer
        self.depth = depth
        self.res, self.th, self.err = {}, {}, {}

    def start(self, L):
        if L in self.th:
            return

        def run():
            try:
                self.res[L] = self.load_layer(L)
            except BaseException as e:
                self.err[L] = e
        self.th[L] = threading.Thread(target=run, daemon=True)
        self.th[L].start()

    def get(self, L, n_layers):
        self.start(L)
        self.th.pop(L).join()
        if L in self.err:
            raise self.err.pop(L)
        out = self.res.pop(L)
        if self.depth and L + 1 < n_layers:
            self.start(L + 1)
        return out
