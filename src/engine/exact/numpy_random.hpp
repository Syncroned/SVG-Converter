// Exact replication of numpy's random infrastructure needed by the pipeline:
//   SeedSequence(int) -> PCG64 seeding -> Generator.choice(n, size, replace=False)
// All algorithms ported verbatim from numpy 2.x sources (bit_generator.pyx,
// pcg64.h/c, distributions.c, _generator.pyx).
#pragma once

#include <cstdint>
#include <vector>

namespace nprng {

// constants from numpy/random/bit_generator.pyx
static constexpr uint32_t INIT_A = 0x43b0d7e5;
static constexpr uint32_t MULT_A = 0x931e8875;
static constexpr uint32_t INIT_B = 0x8b51f9dd;
static constexpr uint32_t MULT_B = 0x58f38ded;
static constexpr uint32_t MIX_MULT_L = 0xca01f9dd;
static constexpr uint32_t MIX_MULT_R = 0x4973f715;
static constexpr int XSHIFT = 16;

inline uint32_t hashmix(uint32_t value, uint32_t& hash_const) {
    value ^= hash_const;
    hash_const *= MULT_A;
    value *= hash_const;
    value ^= value >> XSHIFT;
    return value;
}

inline uint32_t mix(uint32_t x, uint32_t y) {
    uint32_t result = MIX_MULT_L * x - MIX_MULT_R * y;
    result ^= result >> XSHIFT;
    return result;
}

// entropy for a plain python int seed: little-endian uint32 limbs
inline std::vector<uint32_t> int_to_uint32_array(uint64_t n) {
    std::vector<uint32_t> arr;
    if (n == 0) arr.push_back(0);
    while (n > 0) {
        arr.push_back((uint32_t)(n & 0xffffffffu));
        n >>= 32;
    }
    return arr;
}

struct SeedSequence {
    std::vector<uint32_t> pool; // size 4

    explicit SeedSequence(uint64_t entropy) {
        std::vector<uint32_t> entropy_array = int_to_uint32_array(entropy);
        pool.assign(4, 0);
        mix_entropy(pool, entropy_array);
    }

    static void mix_entropy(std::vector<uint32_t>& mixer, const std::vector<uint32_t>& entropy_array) {
        uint32_t hash_const = INIT_A;
        for (size_t i = 0; i < mixer.size(); i++) {
            if (i < entropy_array.size())
                mixer[i] = hashmix(entropy_array[i], hash_const);
            else
                mixer[i] = hashmix(0, hash_const);
        }
        for (size_t i_src = 0; i_src < mixer.size(); i_src++)
            for (size_t i_dst = 0; i_dst < mixer.size(); i_dst++)
                if (i_src != i_dst)
                    mixer[i_dst] = mix(mixer[i_dst], hashmix(mixer[i_src], hash_const));
        for (size_t i_src = mixer.size(); i_src < entropy_array.size(); i_src++)
            for (size_t i_dst = 0; i_dst < mixer.size(); i_dst++)
                mixer[i_dst] = mix(mixer[i_dst], hashmix(entropy_array[i_src], hash_const));
    }

    // n_words in uint32 units; dtype uint64 consumes pairs little-endian
    std::vector<uint32_t> generate_state32(int n_words) {
        uint32_t hash_const = INIT_B;
        std::vector<uint32_t> state(n_words);
        for (int i_dst = 0; i_dst < n_words; i_dst++) {
            uint32_t data_val = pool[i_dst % 4]; // cycle(self.pool)
            data_val ^= hash_const;
            hash_const *= MULT_B;
            data_val *= hash_const;
            data_val ^= data_val >> XSHIFT;
            state[i_dst] = data_val;
        }
        return state;
    }

    std::vector<uint64_t> generate_state64(int n_words) {
        std::vector<uint32_t> s = generate_state32(n_words * 2);
        std::vector<uint64_t> out(n_words);
        for (int i = 0; i < n_words; i++)
            out[i] = (uint64_t)s[2 * i] | ((uint64_t)s[2 * i + 1] << 32);
        return out;
    }
};

// portable 64x64 -> 128 multiply: gcc/clang have __uint128_t; MSVC uses
// the _umul128 intrinsic. Integer results identical either way.
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
static inline uint64_t gr_umul128(uint64_t a, uint64_t b, uint64_t* hi) {
    return _umul128(a, b, hi);
}
#else
static inline uint64_t gr_umul128(uint64_t a, uint64_t b, uint64_t* hi) {
    __uint128_t m = (__uint128_t)a * b;
    *hi = (uint64_t)(m >> 64);
    return (uint64_t)m;
}
#endif

// 128-bit arithmetic emulated in hi/lo parts so MSVC can compile it; all
// operations are mod-2^128 integer arithmetic, bit-identical on any compiler.
struct PCG64 {
    uint64_t state_hi = 0, state_lo = 0;
    uint64_t inc_hi = 0, inc_lo = 0;
    int has_uint32 = 0;
    uint32_t uinteger = 0;

    void seed(uint64_t seed64[2], uint64_t inc64[2]) {
        // pcg_setseq_128_srandom_r
        state_hi = 0;
        state_lo = 0;
        uint64_t inc_high = inc64[0];
        uint64_t inc_low = inc64[1];
        inc_high = inc_high << 1u;
        inc_high |= inc_low >> 63u;
        inc_low = (inc_low << 1u) | 1u;
        inc_hi = inc_high;
        inc_lo = inc_low;
        step();
        uint64_t lo = state_lo + seed64[1];
        state_hi = state_hi + seed64[0] + (lo < state_lo ? 1ULL : 0ULL);
        state_lo = lo;
        step();
    }

    void step() {
        // state = state * mult + inc (mod 2^128); the cross terms contribute
        // only their low 64 bits to the high half since everything is mod 2^128
        const uint64_t mh = 2549297995355413924ULL, ml = 4865540595714422341ULL;
        uint64_t hipl;
        uint64_t lopl = gr_umul128(state_lo, ml, &hipl);
        uint64_t nlo = lopl;
        uint64_t nhi = hipl + state_hi * ml + state_lo * mh;
        uint64_t lo2 = nlo + inc_lo;
        nhi = nhi + inc_hi + (lo2 < nlo ? 1ULL : 0ULL);
        state_lo = lo2;
        state_hi = nhi;
    }

    static uint64_t rotr64(uint64_t value, unsigned rot) {
        return (value >> rot) | (value << ((-rot) & 63));
    }

    uint64_t next64() {
        step();
        return rotr64(state_hi ^ state_lo, (unsigned)(state_hi >> 58u));
    }

    uint32_t next32() {
        if (has_uint32) {
            has_uint32 = 0;
            return uinteger;
        }
        uint64_t next = next64();
        has_uint32 = 1;
        uinteger = (uint32_t)(next >> 32);
        return (uint32_t)(next & 0xffffffff);
    }
};

// ---------- bounded integers (Lemire, distributions.c) ----------
// numpy wheels are built with __SIZEOF_INT128__: use the 128-bit path.
inline uint64_t bounded_lemire_uint64(PCG64& g, uint64_t rng) {
    const uint64_t rng_excl = rng + 1;
    uint64_t hi = 0;
    uint64_t leftover = gr_umul128(g.next64(), rng_excl, &hi);
    if (leftover < rng_excl) {
        const uint64_t threshold = (UINT64_MAX - rng) % rng_excl;
        while (leftover < threshold) {
            leftover = gr_umul128(g.next64(), rng_excl, &hi);
        }
    }
    return hi;
}

inline uint32_t bounded_lemire_uint32(PCG64& g, uint32_t rng) {
    // buffered_bounded_lemire_uint32 with no buffering benefit for 64-bit
    // bitgen? numpy uses next_uint32 which IS buffered in pcg64 - replicate.
    const uint32_t rng_excl = rng + 1;
    uint64_t m = (uint64_t)g.next32() * rng_excl;
    uint32_t leftover = (uint32_t)m;
    if (leftover < rng_excl) {
        const uint32_t threshold = (uint32_t)((UINT32_MAX - rng) % rng_excl);
        while (leftover < threshold) {
            m = (uint64_t)g.next32() * rng_excl;
            leftover = (uint32_t)m;
        }
    }
    return (uint32_t)(m >> 32);
}

// random_bounded_uint64(bitgen, off, rng, mask=0, use_masked=false)
inline uint64_t random_bounded_uint64(PCG64& g, uint64_t off, uint64_t rng) {
    if (rng == 0) return off;
    if (rng <= 0xFFFFFFFFUL) {
        if (rng == 0xFFFFFFFFUL) return off + (uint64_t)g.next32();
        return off + bounded_lemire_uint32(g, (uint32_t)rng);
    }
    if (rng == 0xFFFFFFFFFFFFFFFFULL) return off + g.next64();
    return off + bounded_lemire_uint64(g, rng);
}

inline uint64_t gen_mask(uint64_t v) {
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    v |= v >> 32;
    return v;
}

// ---------- Generator.choice(pop_size, size, replace=False, shuffle=True) ----------
// for scalar int seed. Returns the selected indices.
inline std::vector<int64_t> choice_no_replace(uint64_t seed, int64_t pop_size, int64_t size) {
    SeedSequence ss(seed);
    std::vector<uint64_t> st = ss.generate_state64(4);
    PCG64 g;
    uint64_t seedv[2] = {st[0], st[1]};
    uint64_t incv[2] = {st[2], st[3]};
    g.seed(seedv, incv);

    std::vector<int64_t> idx;
    const int64_t cutoff = 50; // shuffle=true
    if (pop_size > 10000 && size > (pop_size / cutoff)) {
        // tail shuffle path: full arange, shuffle down to pop_size - size, take tail
        idx.resize(pop_size);
        for (int64_t i = 0; i < pop_size; i++) idx[i] = i;
        int64_t first = std::max(pop_size - size, (int64_t)1);
        // _shuffle_int: for i in reversed(range(first, pop_size)): swap with j in [0, i]
        for (int64_t i = pop_size - 1; i >= first; i--) {
            int64_t j = (int64_t)random_bounded_uint64(g, 0, (uint64_t)i);
            int64_t tmp = idx[j];
            idx[j] = idx[i];
            idx[i] = tmp;
        }
        idx.erase(idx.begin(), idx.begin() + (pop_size - size));
    } else {
        // Floyd's algorithm
        idx.assign(size, 0);
        uint64_t set_size = (uint64_t)(1.2 * (double)size);
        uint64_t mask = gen_mask(set_size);
        uint64_t hsize = mask + 1;
        std::vector<uint64_t> hash_set(hsize, (uint64_t)-1);
        for (int64_t j = pop_size - size; j < pop_size; j++) {
            uint64_t val = random_bounded_uint64(g, 0, (uint64_t)j);
            uint64_t loc = val & mask;
            while (hash_set[loc] != (uint64_t)-1 && hash_set[loc] != val)
                loc = (loc + 1) & mask;
            if (hash_set[loc] == (uint64_t)-1) {
                hash_set[loc] = val;
                idx[j - pop_size + size] = (int64_t)val;
            } else {
                loc = (uint64_t)j & mask;
                while (hash_set[loc] != (uint64_t)-1)
                    loc = (loc + 1) & mask;
                hash_set[loc] = (uint64_t)j;
                idx[j - pop_size + size] = j;
            }
        }
        // final shuffle: _shuffle_int(size, 1)
        for (int64_t i = size - 1; i >= 1; i--) {
            int64_t j = (int64_t)random_bounded_uint64(g, 0, (uint64_t)i);
            int64_t tmp = idx[j];
            idx[j] = idx[i];
            idx[i] = tmp;
        }
    }
    return idx;
}

} // namespace nprng
