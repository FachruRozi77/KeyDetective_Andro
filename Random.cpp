/*
 * This file is part of the VanitySearch distribution (https://github.com/JeanLucPons/VanitySearch).
 * Copyright (c) 2019 Jean Luc PONS.
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, version 3.
 *
 * This program is distributed in the hope that it will be useful, but
 * WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program. If not, see <http://www.gnu.org/licenses/>.
*/

// ---------------------------------------------------------------------------
// This is the original Mersenne Twister generator again (the CSPRNG swap
// from a previous round has been reverted, as asked).
//
// `localState` below is shared, mutable, global state with no locking of
// its own -- every thread that calls rseed()/rndl()/rnd() touches the same
// struct. That's fine as long as every caller that can run concurrently
// agrees on ONE lock around it. The bug this project actually hit wasn't
// in this file: it was in keydetective.cpp, where the per-thread rseed()
// call and the Rand() draw were each wrapped in an `omp critical` block,
// but under two DIFFERENTLY NAMED sections (`random_seed` vs
// `random_gen`). Different names don't exclude each other, so one thread
// could be mid-reseed (rewriting `key[624]`) while another was mid-draw
// (reading `key[pos++]`) at the same time -- a real data race on this
// struct, not something visible from reading this file in isolation.
//
// The fix is in keydetective.cpp: both call sites now share a single
// critical-section name (`random_state`), so OpenMP actually serializes
// every access to `localState` against every other access. Nothing here
// needed to change for that -- it's purely a call-site synchronization
// fix -- but the comment belongs here too, since the next person editing
// this file needs to know every caller MUST go through that same lock
// name, not introduce a third one.
// ---------------------------------------------------------------------------

#include "Random.h"
#include <cstdint>
#include <cstddef>

#define RK_STATE_LEN 624

typedef struct rk_state_ {
  uint32_t key[RK_STATE_LEN];
  int pos;
} rk_state;

static rk_state localState;

#define MATRIX_A   0x9908b0dfUL
#define UPPER_MASK 0x80000000UL
#define LOWER_MASK 0x7fffffffUL

// Seed from a single 32-bit value -- CPython's init_genrand(), used
// internally by init_by_array() (always with the fixed constant
// 19650218, never directly with the user's seed).
static void init_genrand(rk_state *st, uint32_t s)
{
    st->key[0] = s;
    for (int mti = 1; mti < RK_STATE_LEN; mti++) {
        st->key[mti] = (uint32_t)(1812433253UL * (st->key[mti-1] ^ (st->key[mti-1] >> 30)) + (uint32_t)mti);
    }
    st->pos = RK_STATE_LEN;
}

// CPython's init_by_array(): this, not init_genrand(), is what
// random.seed(int) actually calls. Seeding with a bare scalar via
// init_genrand(seed) -- which is what the previous version of this file
// did -- produces a COMPLETELY different state than Python for the same
// seed value. This is the actual algorithm CPython's _randommodule.c uses.
static void init_by_array(rk_state *st, uint32_t init_key[], size_t key_length)
{
    init_genrand(st, 19650218UL);
    size_t i = 1, j = 0;
    size_t k = (RK_STATE_LEN > key_length ? RK_STATE_LEN : key_length);
    for (; k; k--) {
        st->key[i] = (uint32_t)((st->key[i] ^ ((st->key[i-1] ^ (st->key[i-1] >> 30)) * 1664525UL))
                     + init_key[j] + (uint32_t)j);
        i++; j++;
        if (i >= RK_STATE_LEN) { st->key[0] = st->key[RK_STATE_LEN-1]; i = 1; }
        if (j >= key_length) j = 0;
    }
    for (k = RK_STATE_LEN - 1; k; k--) {
        st->key[i] = (uint32_t)((st->key[i] ^ ((st->key[i-1] ^ (st->key[i-1] >> 30)) * 1566083941UL)) - (uint32_t)i);
        i++;
        if (i >= RK_STATE_LEN) { st->key[0] = st->key[RK_STATE_LEN-1]; i = 1; }
    }
    st->key[0] = 0x80000000UL;
    st->pos = RK_STATE_LEN;
}

// Standard MT19937 extraction + tempering -- unchanged from before, and
// already bit-identical to CPython's genrand_uint32(); the only thing
// that was ever wrong was how the state got seeded, not this part.
static uint32_t genrand_uint32(rk_state *st)
{
    uint32_t y;
    if (st->pos == RK_STATE_LEN) {
        int i;
        for (i = 0; i < RK_STATE_LEN - 397; i++) {
            y = (st->key[i] & UPPER_MASK) | (st->key[i+1] & LOWER_MASK);
            st->key[i] = st->key[i+397] ^ (y >> 1) ^ (-(int32_t)(y & 1) & MATRIX_A);
        }
        for (; i < RK_STATE_LEN - 1; i++) {
            y = (st->key[i] & UPPER_MASK) | (st->key[i+1] & LOWER_MASK);
            st->key[i] = st->key[i + (397 - RK_STATE_LEN)] ^ (y >> 1) ^ (-(int32_t)(y & 1) & MATRIX_A);
        }
        y = (st->key[RK_STATE_LEN-1] & UPPER_MASK) | (st->key[0] & LOWER_MASK);
        st->key[RK_STATE_LEN-1] = st->key[396] ^ (y >> 1) ^ (-(int32_t)(y & 1) & MATRIX_A);
        st->pos = 0;
    }
    y = st->key[st->pos++];
    y ^= (y >> 11);
    y ^= (y << 7)  & 0x9d2c5680UL;
    y ^= (y << 15) & 0xefc60000UL;
    y ^= (y >> 18);
    return y;
}

// Matches CPython's random.seed(int): decompose the (non-negative) seed
// into little-endian 32-bit words -- at least one word, even for seed==0
// -- and feed that key array to init_by_array(), exactly as
// Modules/_randommodule.c's random_seed() does for a Python int argument.
void rseed(unsigned long seed)
{
    uint64_t s = (uint64_t)seed;
    uint32_t key[2];
    size_t keyLen;
    uint32_t lo = (uint32_t)(s & 0xffffffffULL);
    uint32_t hi = (uint32_t)((s >> 32) & 0xffffffffULL);
    if (hi != 0) { key[0] = lo; key[1] = hi; keyLen = 2; }
    else         { key[0] = lo;              keyLen = 1; } // also covers seed==0
    init_by_array(&localState, key, keyLen);
}

unsigned long rndl()
{
    return (unsigned long)genrand_uint32(&localState);
}

// Matches CPython's random_random() exactly: same two draws, same shifts,
// same combination formula.
double rnd()
{
    uint32_t a = genrand_uint32(&localState) >> 5;
    uint32_t b = genrand_uint32(&localState) >> 6;
    return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
}
