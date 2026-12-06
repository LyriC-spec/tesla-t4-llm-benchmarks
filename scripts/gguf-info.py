import struct, sys, os, glob

def read_gguf_meta(path, wanted):
    f = open(path, "rb")
    magic = f.read(4)
    if magic != b"GGUF": return {}
    ver, = struct.unpack("<I", f.read(4))
    n_tensors, = struct.unpack("<Q", f.read(8))
    n_kv, = struct.unpack("<Q", f.read(8))
    def rd_str():
        n, = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8", "replace")
    def rd_val(t):
        if   t == 0:  return struct.unpack("<B", f.read(1))[0]
        elif t == 1:  return struct.unpack("<b", f.read(1))[0]
        elif t == 2:  return struct.unpack("<H", f.read(2))[0]
        elif t == 3:  return struct.unpack("<h", f.read(2))[0]
        elif t == 4:  return struct.unpack("<I", f.read(4))[0]
        elif t == 5:  return struct.unpack("<i", f.read(4))[0]
        elif t == 6:  return struct.unpack("<f", f.read(4))[0]
        elif t == 7:  return struct.unpack("<?", f.read(1))[0]
        elif t == 8:  return rd_str()
        elif t == 9:
            et, = struct.unpack("<I", f.read(4))
            n,  = struct.unpack("<Q", f.read(8))
            return [rd_val(et) for _ in range(n)]
        elif t == 10: return struct.unpack("<Q", f.read(8))[0]
        elif t == 11: return struct.unpack("<q", f.read(8))[0]
        elif t == 12: return struct.unpack("<d", f.read(8))[0]
        raise ValueError("Typ %d" % t)
    out = {}
    for _ in range(n_kv):
        k = rd_str()
        t, = struct.unpack("<I", f.read(4))
        v = rd_val(t)
        if any(w in k for w in wanted):
            out[k] = v if not isinstance(v, list) else "[%d Eintraege]" % len(v)
    f.close()
    return out

WANTED = ("context_length", "embedding_length", "block_count", "expert_count",
          "attention.head_count", "rope.freq_base", "general.architecture",
          "general.size_label")
print("  %-38s %14s %10s %8s" % ("File", "native context", "Layers", "Experts"))
print("  %-38s %14s %10s %8s" % ("-"*38, "-"*14, "-"*10, "-"*8))
MODELS = os.environ.get("MODELS", "./models")
for p in sorted(glob.glob(os.path.join(MODELS, "*.gguf"))):
    m = read_gguf_meta(p, WANTED)
    ctx = next((v for k,v in m.items() if "context_length" in k), "?")
    lay = next((v for k,v in m.items() if "block_count" in k), "?")
    exp = next((v for k,v in m.items() if "expert_count" in k), "-")
    arch= m.get("general.architecture","?")
    print("  %-38s %14s %10s %8s   %s" % (os.path.basename(p)[:38], ctx, lay, exp, arch))
