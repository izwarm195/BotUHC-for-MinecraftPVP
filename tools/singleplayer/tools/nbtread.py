import gzip, struct, sys, json

class Reader:
    def __init__(self, b):
        self.b = b; self.i = 0
    def u1(self): v = self.b[self.i]; self.i += 1; return v
    def i1(self): v = struct.unpack_from('>b', self.b, self.i)[0]; self.i += 1; return v
    def u2(self): v = struct.unpack_from('>H', self.b, self.i)[0]; self.i += 2; return v
    def i2(self): v = struct.unpack_from('>h', self.b, self.i)[0]; self.i += 2; return v
    def i4(self): v = struct.unpack_from('>i', self.b, self.i)[0]; self.i += 4; return v
    def i8(self): v = struct.unpack_from('>q', self.b, self.i)[0]; self.i += 8; return v
    def f4(self): v = struct.unpack_from('>f', self.b, self.i)[0]; self.i += 4; return v
    def f8(self): v = struct.unpack_from('>d', self.b, self.i)[0]; self.i += 8; return v
    def s(self):
        n = self.u2(); v = self.b[self.i:self.i+n].decode('utf-8', 'replace'); self.i += n; return v
    def payload(self, t):
        if t == 1: return self.i1()
        if t == 2: return self.i2()
        if t == 3: return self.i4()
        if t == 4: return self.i8()
        if t == 5: return self.f4()
        if t == 6: return self.f8()
        if t == 7:
            n = self.i4(); v = self.b[self.i:self.i+n]; self.i += n; return v
        if t == 8: return self.s()
        if t == 9:
            et = self.u1(); n = self.i4()
            return [self.payload(et) for _ in range(n)]
        if t == 10:
            d = {}
            while True:
                tt = self.u1()
                if tt == 0: break
                name = self.s()
                d[name] = self.payload(tt)
            return d
        if t == 11:
            n = self.i4(); v = list(struct.unpack_from('>%di' % n, self.b, self.i)); self.i += 4*n; return v
        if t == 12:
            n = self.i4(); v = list(struct.unpack_from('>%dq' % n, self.b, self.i)); self.i += 8*n; return v
        raise ValueError('tag %d' % t)

def read_nbt_bytes(data):
    r = Reader(data)
    t = r.u1()
    name = r.s()
    return r.payload(t)

def read_gz(path):
    with gzip.open(path, 'rb') as f:
        return read_nbt_bytes(f.read())

def read_region_chunk(path, cx, cz):
    with open(path, 'rb') as f:
        hdr = f.read(8192)
        idx = (cx & 31) + (cz & 31) * 32
        loc = struct.unpack_from('>I', hdr, idx*4)[0]
        off = (loc >> 8) * 4096; cnt = loc & 0xff
        if off == 0: return None
        f.seek(off)
        length = struct.unpack('>I', f.read(4))[0]
        comp = f.read(1)[0]
        raw = f.read(length-1)
    if comp == 1: raw = gzip.decompress(raw)
    elif comp == 2: raw = __import__('zlib').decompress(raw)
    elif comp == 3: pass
    else: raise ValueError('comp %d' % comp)
    return read_nbt_bytes(raw)

if __name__ == '__main__':
    p = sys.argv[1]
    d = read_gz(p)
    def prune(o, depth=0):
        if isinstance(o, bytes): return '<bytes %d>' % len(o)
        if isinstance(o, dict):
            if depth > 3: return {k: type(v).__name__ for k, v in o.items()}
            return {k: prune(v, depth+1) for k, v in o.items()}
        if isinstance(o, list):
            if len(o) > 20: return '<list %d>' % len(o)
            return [prune(x, depth+1) for x in o]
        return o
    print(json.dumps(prune(d), ensure_ascii=False, indent=1)[:6000])
