import sys, math, json
sys.path.insert(0, r'D:/.minecraft/.research/BotUHC-for-MinecraftPVP/singleplayer/tools')
from nbtread import read_region_chunk

SAVE = r'D:/.minecraft/versions/1.21.11-Fabric/saves/Bot'
import os
def chunk_for(x, z):
    cx, cz = x >> 4, z >> 4
    rx, rz = cx >> 5, cz >> 5
    path = os.path.join(SAVE, 'region', 'r.%d.%d.mca' % (rx, rz))
    return read_region_chunk(path, cx, cz), cx, cz

def section_blocks(sec, cy):
    bs = sec.get('block_states')
    if not bs: return None
    pal = bs.get('palette', [])
    data = bs.get('data')
    n = len(pal)
    if n == 1 or data is None:
        return [pal[0].get('Name') for _ in range(4096)]
    bits = max(4, (n - 1).bit_length())
    per = 64 // bits
    mask = (1 << bits) - 1
    out = []
    idx = 0
    for v in data:
        v &= (1 << 64) - 1
        for k in range(per):
            if idx >= 4096: break
            out.append(pal[(v >> (k*bits)) & mask].get('Name'))
            idx += 1
        if idx >= 4096: break
    return out

def get_blocks(x0, x1, y0, y1, z0, z1):
    res = {}
    for x in range(x0, x1+1):
        for z in range(z0, z1+1):
            pass
    cache = {}
    for cx in range(x0>>4, (x1>>4)+1):
        for cz in range(z0>>4, (z1>>4)+1):
            key = (cx, cz)
            if key not in cache:
                cache[key] = chunk_for(cx*16, cz*16)
    for cx in range(x0>>4, (x1>>4)+1):
        for cz in range(z0>>4, (z1>>4)+1):
            root, _, _ = cache[(cx, cz)]
            if root is None: continue
            secs = root.get('sections') or root.get('sections')
            for sec in secs:
                cy = sec.get('Y')
                ys = cy*16
                if ys+15 < y0 or ys > y1: continue
                blocks = section_blocks(sec, cy)
                if blocks is None: continue
                for yy in range(max(y0, ys), min(y1, ys+15)+1):
                    ly = yy - ys
                    for zz in range(max(z0, cz*16), min(z1, cz*16+15)+1):
                        lz = zz - cz*16
                        for xx in range(max(x0, cx*16), min(x1, cx*16+15)+1):
                            lx = xx - cx*16
                            res[(xx, yy, zz)] = blocks[(ly*16 + lz)*16 + lx]
    return res

if __name__ == '__main__':
    x0,x1,y0,y1,z0,z1 = map(int, sys.argv[1:7])
    b = get_blocks(x0,x1,y0,y1,z0,z1)
    from collections import Counter
    print(len(b), Counter(b.values()).most_common(30))
