#pragma once

// CPython set-of-int emulation: exact reproduction of setobject.c probing,
// dummy slots, resize timing and iteration order. Python set iteration order
// is observable behavior in upstream vectorfit (choose()'s swap phase scans
// `for k in keep`), so bit-exact replication requires the real hash-table
// state machine, not a sorted container.

#include <cstddef>
#include <cstdint>
#include <vector>
#include <cmath>

namespace gr {

class PySetI64 {
public:
    PySetI64() : table_(8), mask_(7) {}

    bool contains(int64_t key) const {
        size_t dummy;
        return lookup(key, dummy);
    }

    // returns true if newly inserted
    bool add(int64_t key) {
        size_t hash = (size_t)key;  // small non-negative ints hash to themselves
        size_t i = hash & mask_;
        size_t perturb = hash;
        int64_t freeslot = -1;
        size_t landing = 0;
        bool found = false;
        while (!found) {
            size_t idx = i;
            int probes = (i + LINEAR_PROBES <= mask_) ? LINEAR_PROBES : 0;
            do {
                Entry& e = table_[idx];
                if (e.state == EMPTY) { landing = idx; found = true; break; }
                if ((int64_t)e.hash == (int64_t)hash && e.state == FULL && e.key == key) return false;
                if (e.state == DUMMY) {
                    freeslot = (int64_t)idx;  // CPython overwrites: LAST dummy in chain wins
                }
                idx++;
            } while (probes--);
            if (found) break;
            perturb >>= PERTURB_SHIFT;
            i = (i * 5 + 1 + perturb) & mask_;
        }
        size_t idx = landing;
        if (freeslot >= 0) {
            table_[freeslot].key = key;
            table_[freeslot].hash = hash;
            table_[freeslot].state = FULL;
            used_++;
            return true;
        }
        table_[idx].key = key;
        table_[idx].hash = hash;
        table_[idx].state = FULL;
        fill_++;
        used_++;
        if ((size_t)fill_ * 5 >= mask_ * 3) resize(used_ > 50000 ? used_ * 2 : used_ * 4);
        return true;
    }

    // returns true if present and removed
    bool discard(int64_t key) {
        size_t slot;
        if (!lookup(key, slot)) return false;
        table_[slot].state = DUMMY;
        table_[slot].hash = (size_t)-1;
        used_--;
        return true;
    }

    // python iteration order: ascending slot scan, full entries only
    std::vector<int64_t> iteration_order() const {
        std::vector<int64_t> out;
        out.reserve((size_t)used_);
        for (const Entry& e : table_)
            if (e.state == FULL) out.push_back(e.key);
        return out;
    }

    int64_t size() const { return used_; }

private:
    static constexpr int LINEAR_PROBES = 9;
    static constexpr int PERTURB_SHIFT = 5;
    enum State : uint8_t { EMPTY = 0, FULL = 1, DUMMY = 2 };
    struct Entry {
        int64_t key = 0;
        size_t hash = 0;
        State state = EMPTY;
    };
    std::vector<Entry> table_;
    size_t mask_;
    int64_t fill_ = 0, used_ = 0;

    bool lookup(int64_t key, size_t& slot) const {
        size_t hash = (size_t)key;
        size_t i = hash & mask_;
        size_t perturb = hash;
        while (true) {
            size_t idx = i;
            int probes = (i + LINEAR_PROBES <= mask_) ? LINEAR_PROBES : 0;
            do {
                const Entry& e = table_[idx];
                if (e.state == EMPTY) return false;
                if ((int64_t)e.hash == (int64_t)hash && e.state == FULL && e.key == key) {
                    slot = idx;
                    return true;
                }
                idx++;
            } while (probes--);
            perturb >>= PERTURB_SHIFT;
            i = (i * 5 + 1 + perturb) & mask_;
        }
    }

    void insert_clean(std::vector<Entry>& table, size_t mask, int64_t key, size_t hash) {
        size_t i = hash & mask;
        size_t perturb = hash;
        while (true) {
            if (table[i].state == EMPTY) {
                table[i].key = key;
                table[i].hash = hash;
                table[i].state = FULL;
                return;
            }
            if (i + LINEAR_PROBES <= mask) {
                bool found = false;
                for (int j = 0; j < LINEAR_PROBES; j++) {
                    if (table[i + 1 + j].state == EMPTY) {
                        table[i + 1 + j].key = key;
                        table[i + 1 + j].hash = hash;
                        table[i + 1 + j].state = FULL;
                        return;
                    }
                }
                (void)found;
            }
            perturb >>= PERTURB_SHIFT;
            i = (i * 5 + 1 + perturb) & mask;
        }
    }

    void resize(int64_t minused) {
        size_t newsize = 8;
        while (newsize <= (size_t)minused) newsize <<= 1;
        std::vector<Entry> newtable(newsize);
        size_t newmask = newsize - 1;
        // reinsert in ascending slot order, skipping dummies
        for (const Entry& e : table_)
            if (e.state == FULL) insert_clean(newtable, newmask, e.key, e.hash);
        table_ = std::move(newtable);
        mask_ = newmask;
        fill_ = used_;
    }
};

// CPython float hash (Python/pyhash.c _Py_HashDouble): exact integer/modular
// arithmetic, frexp loop, exponent fold. Returns the signed Py_hash_t bit
// pattern as uint64 for table probing.
inline uint64_t pyhash_f64(double v) {
    constexpr uint64_t MODULUS = (uint64_t)2305843009213693951ULL;  // 2**61 - 1
    constexpr int BITS = 61;
    int e;
    double m = frexp(v, &e);
    int sign = 1;
    if (m < 0) {
        sign = -1;
        m = -m;
    }
    uint64_t x = 0;
    while (m) {
        x = ((x << 28) & MODULUS) | (x >> (BITS - 28));
        m *= 268435456.0;  // 2**28
        e -= 28;
        uint64_t y = (uint64_t)m;
        m -= (double)y;
        x += y;
        if (x >= MODULUS) x -= MODULUS;
    }
    e = e >= 0 ? e % BITS : BITS - 1 - ((-1 - e) % BITS);
    x = ((x << e) & MODULUS) | (x >> (BITS - e));
    if (sign < 0) x = (uint64_t)(-(int64_t)x);
    if ((int64_t)x == -1) x = (uint64_t)(int64_t)-2;
    return x;
}

// CPython set-of-float emulation: same state machine as PySetI64 but keyed by
// double with pyhash_f64 hashing. Key equality is bitwise - python float
// equality matches bitwise equality except for -0.0/+0.0 (equal in python,
// distinct bits) and nan (never equal). vectorfit angles never produce those,
// but handle -0.0 by canonicalizing on insert/lookup.
class PySetF64 {
public:
    PySetF64() : table_(8), mask_(7) {}

    bool add(double key) {
        key = canon(key);
        uint64_t hash = pyhash_f64(key);
        size_t i = (size_t)(hash & mask_);
        uint64_t perturb = hash;
        int64_t freeslot = -1;
        size_t landing = 0;
        bool found = false;
        while (!found) {
            size_t idx = i;
            int probes = (i + LINEAR_PROBES <= mask_) ? LINEAR_PROBES : 0;
            do {
                Entry& e = table_[idx];
                if (e.state == EMPTY) { landing = idx; found = true; break; }
                if (e.hash == hash && e.state == FULL && e.key == key) return false;
                if (e.state == DUMMY) freeslot = (int64_t)idx;
                idx++;
            } while (probes--);
            if (found) break;
            perturb >>= PERTURB_SHIFT;
            i = (size_t)((i * 5 + 1 + perturb) & mask_);
        }
        size_t idx = landing;
        if (freeslot >= 0) {
            table_[freeslot].key = key;
            table_[freeslot].hash = hash;
            table_[freeslot].state = FULL;
            used_++;
            return true;
        }
        table_[idx].key = key;
        table_[idx].hash = hash;
        table_[idx].state = FULL;
        fill_++;
        used_++;
        if ((size_t)fill_ * 5 >= mask_ * 3) resize(used_ > 50000 ? used_ * 2 : used_ * 4);
        return true;
    }

    std::vector<double> iteration_order() const {
        std::vector<double> out;
        out.reserve((size_t)used_);
        for (const Entry& e : table_)
            if (e.state == FULL) out.push_back(e.key);
        return out;
    }

    int64_t size() const { return used_; }

private:
    static constexpr int LINEAR_PROBES = 9;
    static constexpr int PERTURB_SHIFT = 5;
    enum State : uint8_t { EMPTY = 0, FULL = 1, DUMMY = 2 };
    struct Entry {
        double key = 0;
        uint64_t hash = 0;
        State state = EMPTY;
    };
    std::vector<Entry> table_;
    size_t mask_;
    int64_t fill_ = 0, used_ = 0;

    static double canon(double v) { return v == 0.0 ? 0.0 : v; }  // -0.0 -> +0.0

    void insert_clean(std::vector<Entry>& table, size_t mask, double key, uint64_t hash) {
        size_t i = (size_t)(hash & mask);
        uint64_t perturb = hash;
        while (true) {
            if (table[i].state == EMPTY) {
                table[i].key = key;
                table[i].hash = hash;
                table[i].state = FULL;
                return;
            }
            if (i + LINEAR_PROBES <= mask) {
                for (int j = 0; j < LINEAR_PROBES; j++) {
                    if (table[i + 1 + j].state == EMPTY) {
                        table[i + 1 + j].key = key;
                        table[i + 1 + j].hash = hash;
                        table[i + 1 + j].state = FULL;
                        return;
                    }
                }
            }
            perturb >>= PERTURB_SHIFT;
            i = (size_t)((i * 5 + 1 + perturb) & mask);
        }
    }

    void resize(int64_t minused) {
        size_t newsize = 8;
        while (newsize <= (size_t)minused) newsize <<= 1;
        std::vector<Entry> newtable(newsize);
        size_t newmask = newsize - 1;
        for (const Entry& e : table_)
            if (e.state == FULL) insert_clean(newtable, newmask, e.key, e.hash);
        table_ = std::move(newtable);
        mask_ = newmask;
        fill_ = used_;
    }
};

}  // namespace gr
