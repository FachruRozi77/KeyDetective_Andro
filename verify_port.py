import sys, hashlib
sys.path.insert(0, '.')
from pyaddr import mul, P, h160
bad = 0; n = {}
def chk(kind, ok, info=""):
    global bad
    n[kind] = n.get(kind, 0) + 1
    if not ok:
        bad += 1
        if bad < 10: print("FAIL", kind, info)
backend = "?"; ended = False
for line in sys.stdin:
    f = line.split()
    if not f: continue
    t = f[0]
    if t == "BACKEND": backend = f[1]
    elif t == "H160":
        m = bytes.fromhex(f[1]); chk("sha256", hashlib.sha256(m).hexdigest() == f[2], f[1])
        chk("ripemd160(sha256)", h160(m).hex() == f[3], f[1])
    elif t == "PUB":
        k = int(f[1], 16); x, y = mul(k)
        chk("secp256k1 k*G", (x, y) == (int(f[2], 16), int(f[3], 16)), f[1])
    elif t == "MOD":
        a, b, m, s, inv = [int(v, 16) for v in f[1:6]]
        chk("ModMulK1", m == a * b % P); chk("ModSquareK1", s == a * a % P)
        chk("ModInv", (a == 0) or (inv * a % P == 1), hex(a))
    elif t == "GINV":
        a, i = int(f[1], 16), int(f[2], 16); chk("IntGroup.ModInv", a * i % P == 1)
    elif t == "DIV":
        a, b, q, r = [int(v, 16) for v in f[1:5]]
        chk("Int::Div", q == a // b and r == a % b, hex(a))
    elif t == "END": ended = True
print("backend:", backend)
for k, v in n.items(): print(f"  {k:22s} {v:4d} checked")
print("RESULT:", "ALL PASS" if (bad == 0 and ended) else f"{bad} FAILURES (ended={ended})")
sys.exit(0 if bad == 0 and ended else 1)
