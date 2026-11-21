// Known-answer / differential test for the AArch64 (NEON) port.
// Prints machine-readable lines; verify_port.py checks them against Python's
// hashlib + a pure-python secp256k1, so nothing here trusts the code under test.
//
//   build:  see Makefile (make test)         run:  ./test_arm_port | python3 verify_port.py
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include "arch_hash.h"
#include "SECP256K1.h"
#include "Int.h"
#include "IntGroup.h"
#include "Random.h"

static std::string hex(const uint8_t* p, size_t n) {
    static const char* d = "0123456789abcdef"; std::string s;
    for (size_t i = 0; i < n; ++i) { s += d[p[i] >> 4]; s += d[p[i] & 15]; }
    return s;
}
static std::string h64(Int& v) {
    std::string h = v.GetBase16();
    for (auto& c : h) c = (char)tolower(c);
    if (h.size() < 64) h.insert(0, 64 - h.size(), '0');
    return h;
}
static uint64_t lcg = 0x9E3779B97F4A7C15ULL;
static uint8_t rb() { lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL; return (uint8_t)(lcg >> 56); }

int main() {
    printf("BACKEND %s\n", kd_simd_name());

    // ---- SHA256(33 bytes) + RIPEMD160(32 bytes) in batches of 8 --------------
    for (int round = 0; round < 40; ++round) {
        uint8_t msg[8][33];
        alignas(16) uint8_t shaIn[8][64], shaOut[8][32], ripIn[8][64], ripOut[8][20];
        const uint8_t* in[8]; unsigned char* out[8]; unsigned char* rin[8];
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 33; ++j) msg[i][j] = rb();
            msg[i][0] = 2 + (rb() & 1);
            memset(shaIn[i], 0, 64); memcpy(shaIn[i], msg[i], 33); shaIn[i][33] = 0x80;
            shaIn[i][62] = (33 * 8) >> 8; shaIn[i][63] = (33 * 8) & 0xFF;
            in[i] = shaIn[i]; out[i] = shaOut[i];
        }
        kd_sha256_8B(in, out);
        for (int i = 0; i < 8; ++i) {
            memset(ripIn[i], 0, 64); memcpy(ripIn[i], shaOut[i], 32); ripIn[i][32] = 0x80;
            ripIn[i][62] = 1; ripIn[i][63] = 0;
            rin[i] = ripIn[i]; out[i] = ripOut[i];
        }
        kd_ripemd160_8x32(rin, out);
        for (int i = 0; i < 8; ++i)
            printf("H160 %s %s %s\n", hex(msg[i], 33).c_str(), hex(shaOut[i], 32).c_str(), hex(ripOut[i], 20).c_str());
    }

    // ---- elliptic curve: pubkey = k*G --------------------------------------
    Secp256K1 secp; secp.Init();
    rseed(12345);
    for (int t = 0; t < 40; ++t) {
        Int k;
        if (t < 8) k.SetInt32(t + 1);                 // tiny keys (puzzle-like)
        else if (t < 16) { k.SetInt32(1); k.ShiftL(8 * (t - 7) * 3 + 5); k.AddOne(); } // sparse high keys (shift never a multiple of 64: see note in README)
        else k.Rand(256);
        Point P = secp.ComputePublicKey(&k);
        printf("PUB %s %s %s\n", h64(k).c_str(), h64(P.x).c_str(), h64(P.y).c_str());
    }

    // ---- Int arithmetic: ModMulK1, ModSquareK1, ModInv, group inverse ------
    for (int t = 0; t < 200; ++t) {
        Int a, b, m, s, inv;
        a.Rand(256); b.Rand(256);
        Int P_; P_.SetBase16((char*)"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F");
        a.Mod(&P_); b.Mod(&P_);
        m.ModMulK1(&a, &b);
        s.ModSquareK1(&a);
        inv.Set(&a); inv.ModInv();
        printf("MOD %s %s %s %s %s\n", h64(a).c_str(), h64(b).c_str(), h64(m).c_str(), h64(s).c_str(), h64(inv).c_str());
    }
    {
        const int N = 64;
        std::vector<Int> v(N), o(N);
        for (int i = 0; i < N; ++i) { v[i].Rand(255); v[i].AddOne(); o[i].Set(&v[i]); }
        IntGroup g(N); g.Set(v.data()); g.ModInv();
        for (int i = 0; i < N; ++i) printf("GINV %s %s\n", h64(o[i]).c_str(), h64(v[i]).c_str());
    }

    // ---- bit tricks used by Div / shifts ------------------------------------
    for (int t = 0; t < 100; ++t) {
        Int a, b, q, r;
        a.Rand(256); b.Rand(1 + (rb() % 200));
        if (b.IsZero()) b.SetInt32(7);
        q.Set(&a); q.Div(&b, &r);
        printf("DIV %s %s %s %s\n", h64(a).c_str(), h64(b).c_str(), h64(q).c_str(), h64(r).c_str());
    }
    printf("END\n");
    return 0;
}
