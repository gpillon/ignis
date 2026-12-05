"""The checkpoint's files that somebody downloaded beside a run, held to the hub's own size and SHA-256.

A module of its own: `tools/flash-next-vision` uses it beside the 27B converter's, whose `checkpoint.py` is another.
"""
import hashlib
import os
import threading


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
