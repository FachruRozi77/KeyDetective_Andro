/*MIT License

Copyright (c) 2025 CryptI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.*/
#include "sha256_neon.h"
#include <arm_neon.h>
#include <string.h>
#include <stdint.h>

namespace {

alignas(16) const uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
};

alignas(16) const uint32_t H0[8] = {
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
};

#if defined(__ARM_FEATURE_SHA2) && !defined(KD_NO_ARM_SHA2)
#define KD_SHA256_HW 1
#endif

#ifdef KD_SHA256_HW
// ---------------------------------------------------------------------------
// ARMv8 Cryptographic Extension: one 64-byte block per call, 16 x (4 rounds).
// ---------------------------------------------------------------------------
inline void sha256_block_hw(const uint8_t* data, uint8_t* out)
{
    uint32x4_t s0 = vld1q_u32(H0);        // a b c d
    uint32x4_t s1 = vld1q_u32(H0 + 4);    // e f g h
    const uint32x4_t s0_save = s0;
    const uint32x4_t s1_save = s1;

    uint32x4_t w[16];
    for (int i = 0; i < 4; ++i)
        w[i] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 16 * i)));
    for (int i = 4; i < 16; ++i)
        w[i] = vsha256su1q_u32(vsha256su0q_u32(w[i - 4], w[i - 3]), w[i - 2], w[i - 1]);

    for (int i = 0; i < 16; ++i) {
        const uint32x4_t wk  = vaddq_u32(w[i], vld1q_u32(K + 4 * i));
        const uint32x4_t tmp = s0;
        s0 = vsha256hq_u32(s0, s1, wk);
        s1 = vsha256h2q_u32(s1, tmp, wk);
    }

    s0 = vaddq_u32(s0, s0_save);
    s1 = vaddq_u32(s1, s1_save);

    vst1q_u8(out,      vrev32q_u8(vreinterpretq_u8_u32(s0)));
    vst1q_u8(out + 16, vrev32q_u8(vreinterpretq_u8_u32(s1)));
}
#else
// ---------------------------------------------------------------------------
// Portable NEON: 4 messages in parallel, one per 32-bit lane.
// ---------------------------------------------------------------------------
#define ROR(x, n)  vorrq_u32(vshrq_n_u32((x), (n)), vshlq_n_u32((x), 32 - (n)))
#define SHR(x, n)  vshrq_n_u32((x), (n))
#define Ch(x, y, z)  vbslq_u32((x), (y), (z))                         // (x&y) ^ (~x&z)
#define Maj(x, y, z) vbslq_u32(veorq_u32((x), (y)), (z), (y))         // (x&y)|(x&z)|(y&z)
#define S0(x) veorq_u32(ROR(x, 2),  veorq_u32(ROR(x, 13), ROR(x, 22)))
#define S1(x) veorq_u32(ROR(x, 6),  veorq_u32(ROR(x, 11), ROR(x, 25)))
#define s0(x) veorq_u32(ROR(x, 7),  veorq_u32(ROR(x, 18), SHR(x, 3)))
#define s1(x) veorq_u32(ROR(x, 17), veorq_u32(ROR(x, 19), SHR(x, 10)))

// 4x4 transpose of 32-bit lanes
inline void transpose4(uint32x4_t& r0, uint32x4_t& r1, uint32x4_t& r2, uint32x4_t& r3)
{
    const uint32x4_t t0 = vtrn1q_u32(r0, r1);
    const uint32x4_t t1 = vtrn2q_u32(r0, r1);
    const uint32x4_t t2 = vtrn1q_u32(r2, r3);
    const uint32x4_t t3 = vtrn2q_u32(r2, r3);
    r0 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
    r1 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
    r2 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
    r3 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
}

// hash[i] receives the 32-byte digest of data[i]
void sha256_4way(const uint8_t* const data[4], unsigned char* const hash[4])
{
    uint32x4_t W[64];

    // Message schedule W[0..15]: load big-endian words, transpose so lane i = message i
    for (int t = 0; t < 4; ++t) {
        uint32x4_t r0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data[0] + 16 * t)));
        uint32x4_t r1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data[1] + 16 * t)));
        uint32x4_t r2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data[2] + 16 * t)));
        uint32x4_t r3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data[3] + 16 * t)));
        transpose4(r0, r1, r2, r3);
        W[4 * t + 0] = r0; W[4 * t + 1] = r1; W[4 * t + 2] = r2; W[4 * t + 3] = r3;
    }
    for (int t = 16; t < 64; ++t)
        W[t] = vaddq_u32(vaddq_u32(s1(W[t - 2]), W[t - 7]),
                         vaddq_u32(s0(W[t - 15]), W[t - 16]));

    uint32x4_t a = vdupq_n_u32(H0[0]), b = vdupq_n_u32(H0[1]), c = vdupq_n_u32(H0[2]), d = vdupq_n_u32(H0[3]);
    uint32x4_t e = vdupq_n_u32(H0[4]), f = vdupq_n_u32(H0[5]), g = vdupq_n_u32(H0[6]), h = vdupq_n_u32(H0[7]);

    for (int t = 0; t < 64; ++t) {
        const uint32x4_t T1 = vaddq_u32(vaddq_u32(vaddq_u32(h, S1(e)), vaddq_u32(Ch(e, f, g), vdupq_n_u32(K[t]))), W[t]);
        const uint32x4_t T2 = vaddq_u32(S0(a), Maj(a, b, c));
        h = g; g = f; f = e;
        e = vaddq_u32(d, T1);
        d = c; c = b; b = a;
        a = vaddq_u32(T1, T2);
    }

    uint32x4_t st[8] = {
        vaddq_u32(a, vdupq_n_u32(H0[0])), vaddq_u32(b, vdupq_n_u32(H0[1])),
        vaddq_u32(c, vdupq_n_u32(H0[2])), vaddq_u32(d, vdupq_n_u32(H0[3])),
        vaddq_u32(e, vdupq_n_u32(H0[4])), vaddq_u32(f, vdupq_n_u32(H0[5])),
        vaddq_u32(g, vdupq_n_u32(H0[6])), vaddq_u32(h, vdupq_n_u32(H0[7]))
    };

    // st[j] lane i = word j of digest i. Transpose back (two 4x4 blocks) and store big-endian.
    transpose4(st[0], st[1], st[2], st[3]);   // st[0..3] = digest words 0..3 of messages 0..3 (row = message)
    transpose4(st[4], st[5], st[6], st[7]);   // st[4..7] = digest words 4..7 of messages 0..3
    for (int i = 0; i < 4; ++i) {
        vst1q_u8(hash[i],      vrev32q_u8(vreinterpretq_u8_u32(st[i])));
        vst1q_u8(hash[i] + 16, vrev32q_u8(vreinterpretq_u8_u32(st[4 + i])));
    }
}
#endif // KD_SHA256_HW

} // anonymous namespace

const char* sha256neon_impl_name()
{
#ifdef KD_SHA256_HW
    return "arm-sha2";
#else
    return "neon-4way";
#endif
}

void sha256neon_8B(
    const uint8_t* data0, const uint8_t* data1, const uint8_t* data2, const uint8_t* data3,
    const uint8_t* data4, const uint8_t* data5, const uint8_t* data6, const uint8_t* data7,
    unsigned char* hash0, unsigned char* hash1, unsigned char* hash2, unsigned char* hash3,
    unsigned char* hash4, unsigned char* hash5, unsigned char* hash6, unsigned char* hash7)
{
    const uint8_t* const in[8]  = { data0, data1, data2, data3, data4, data5, data6, data7 };
    unsigned char* const out[8] = { hash0, hash1, hash2, hash3, hash4, hash5, hash6, hash7 };

#ifdef KD_SHA256_HW
    for (int i = 0; i < 8; ++i)
        sha256_block_hw(in[i], out[i]);
#else
    // Outputs are written only after all inputs of a group are consumed, so the
    // caller may alias hash pointers (p2pkh_decoder passes the same buffer 8 times).
    sha256_4way(in,     out);
    sha256_4way(in + 4, out + 4);
#endif
}
