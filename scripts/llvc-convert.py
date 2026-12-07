#!/usr/bin/env python3
"""Convert an LLVC checkpoint (G_*.pth) to the flat .llvc file Safyre Voice reads.

Standard library only (no torch). Format, little-endian:
  b"LLVC0001", u32 tensor count, then per tensor:
  u16 name length, name (utf-8), u8 ndim, u32 dims..., f32 data (row-major).
Only the 'model' state dict is written.

usage: llvc-convert.py IN.pth OUT.llvc [--list]
"""
import pickle
import struct
import sys
import zipfile

DTYPES = {"FloatStorage": ("f", 4)}


class Storage:
    def __init__(self, kind, key):
        self.kind, self.key = kind, key


def rebuild_tensor(storage, offset, size, stride, *_):
    return ("tensor", storage, offset, tuple(size), tuple(stride))


class Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return rebuild_tensor
        if module == "torch" and name.endswith("Storage"):
            return name
        if module == "collections" and name == "OrderedDict":
            import collections
            return collections.OrderedDict
        # Anything else (optimizer classes etc.) becomes an inert placeholder.
        return lambda *a, **k: None

    def persistent_load(self, pid):
        # ('storage', storage_type, key, location, numel)
        return Storage(pid[1], pid[2])


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    z = zipfile.ZipFile(src)
    pkl = next(n for n in z.namelist() if n.endswith("/data.pkl"))
    prefix = pkl[: -len("data.pkl")]
    ckpt = Unpickler(z.open(pkl)).load()
    state = ckpt["model"]
    out = []
    for name, t in state.items():
        _, st, offset, size, stride = t
        if st.kind not in DTYPES:
            sys.exit(f"{name}: unsupported storage {st.kind}")
        raw = z.read(prefix + "data/" + st.key)
        n = 1
        for d in size:
            n *= d
        # Expect contiguous row-major tensors.
        exp, acc = [], 1
        for d in reversed(size):
            exp.append(acc)
            acc *= d
        if n > 1 and tuple(reversed(exp)) != stride:
            sys.exit(f"{name}: non-contiguous stride {stride}")
        data = raw[offset * 4:(offset + n) * 4]
        out.append((name, size, data))
        if "--list" in sys.argv:
            print(name, size)
    with open(dst, "wb") as f:
        f.write(b"LLVC0001")
        f.write(struct.pack("<I", len(out)))
        for name, size, data in out:
            nb = name.encode()
            f.write(struct.pack("<H", len(nb)) + nb)
            f.write(struct.pack("<B", len(size)))
            for d in size:
                f.write(struct.pack("<I", d))
            f.write(data)
    print(f"wrote {len(out)} tensors to {dst}")


if __name__ == "__main__":
    main()
