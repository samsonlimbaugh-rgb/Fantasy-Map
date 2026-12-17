"""Read and write Paradox binary .mesh files ("@@b@": objects as [name, properties as !name type count data).
  python tools/map/pdxmesh.py file.mesh     (prints the structure)
"""
import struct
def parse(d):
    assert d[:4] == b"@@b@"
    i = 4; items = []
    while i < len(d):
        c = d[i:i+1]
        if c == b"!":
            n = d[i+1]; name = d[i+2:i+2+n].decode(); i += 2 + n
            t = d[i:i+1]; cnt = struct.unpack_from("<i", d, i+1)[0]; i += 5
            if t == b"i": val = list(struct.unpack_from(f"<{cnt}i", d, i)); i += 4*cnt
            elif t == b"f": val = list(struct.unpack_from(f"<{cnt}f", d, i)); i += 4*cnt
            elif t == b"s":
                val = []
                for _ in range(cnt):
                    L = struct.unpack_from("<i", d, i)[0]; i += 4
                    val.append(d[i:i+L]); i += L
            else: raise ValueError(f"type {t} at {i}")
            items.append(("prop", name, t.decode(), val))
        elif c == b"[":
            depth = 0
            while d[i:i+1] == b"[": depth += 1; i += 1
            j = d.index(b"\0", i); name = d[i:j].decode(); i = j + 1
            items.append(("obj", depth, name))
        else: raise ValueError(f"byte {c} at {i}")
    return items
def write(items):
    out = bytearray(b"@@b@")
    for it in items:
        if it[0] == "obj":
            out += b"[" * it[1] + it[2].encode() + b"\0"
        else:
            _, name, t, val = it
            out += b"!" + bytes([len(name)]) + name.encode() + t.encode() + struct.pack("<i", len(val))
            if t == "i": out += struct.pack(f"<{len(val)}i", *val)
            elif t == "f": out += struct.pack(f"<{len(val)}f", *val)
            else:
                for s in val: out += struct.pack("<i", len(s)) + s
    return bytes(out)
if __name__ == "__main__":
    import sys
    d = open(sys.argv[1], "rb").read()
    items = parse(d)
    assert write(items) == d, "round trip differs"
    for it in items:
        if it[0] == "obj": print("  " * (it[1]-1) + "[" + it[2])
        else: print("      ", it[1], it[2], len(it[3]), it[3][:6] if it[2] != "s" else it[3])
