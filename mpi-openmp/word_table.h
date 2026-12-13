#ifndef BPE_WORD_TABLE_H_
#define BPE_WORD_TABLE_H_
// Hash tables used by the distributed pipeline: WordTable counts words, and
// KeyIndex maps a 64-bit pair key to a small integer id. Both are open
// addressing with linear probing, which avoids std::unordered_map's one heap
// node per entry -- the word count touches every word of the corpus, so the
// per-lookup cost dominates Task 1.

#include <cstdint>
#include <cstring>
#include <vector>

namespace bpe {

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

inline u64 mix64(u64 x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

// Hash of a word's bytes, eight bytes at a time. Every rank runs the same
// binary, so every rank computes the same hash -- which is what lets ranks
// agree on a word's owner without talking to each other.
inline u64 hash_word(const u8* p, u32 len) {
    u64 h = 0x9E3779B97F4A7C15ULL ^ (static_cast<u64>(len) * 0xbf58476d1ce4e5b9ULL);
    while (len >= 8) {
        u64 v;
        std::memcpy(&v, p, 8);
        h = (h ^ v) * 0x94d049bb133111ebULL;
        h ^= h >> 29;
        p += 8;
        len -= 8;
    }
    if (len != 0) {
        u64 v = 0;
        std::memcpy(&v, p, len);
        h = (h ^ v) * 0x94d049bb133111ebULL;
        h ^= h >> 29;
    }
    return mix64(h);
}

struct WordEntry {
    u64 hash = 0;
    const u8* bytes = nullptr;  // nullptr marks an empty slot
    u32 len = 0;
    u64 count = 0;
};

// word -> count. The table does not own the bytes: they live in the buffer the
// words were read from, which must outlive the table.
class WordTable {
   public:
    explicit WordTable(std::size_t expected = 1024) { reset(expected); }

    void reset(std::size_t expected) {
        std::size_t capacity = 1024;
        while (capacity < expected * 2) {
            capacity <<= 1;
        }
        slots_.assign(capacity, WordEntry{});
        mask_ = capacity - 1;
        used_ = 0;
    }

    void add(u64 hash, const u8* bytes, u32 len, u64 count) {
        std::size_t i = hash & mask_;
        for (;;) {
            WordEntry& slot = slots_[i];
            if (slot.bytes == nullptr) { // empty slot = new word
                slot = WordEntry{hash, bytes, len, count};
                if (++used_ * 10 > slots_.size() * 7) {
                    grow();
                }
                return;
            }
            if (slot.hash == hash && slot.len == len &&
                std::memcmp(slot.bytes, bytes, len) == 0) { // same word add count
                slot.count += count;
                return;
            }
            i = (i + 1) & mask_; // another word check next slot
        }
    }

    std::size_t size() const { return used_; }

    // Visits every occupied slot.
    template <typename F>
    void for_each(F&& f) const {
        for (const WordEntry& slot : slots_) {
            if (slot.bytes != nullptr) {
                f(slot);
            }
        }
    }

    void release() {
        std::vector<WordEntry>().swap(slots_);
        used_ = 0;
        mask_ = 0;
    }

   private:
    void grow() {
        std::vector<WordEntry> old;
        old.swap(slots_);
        slots_.assign(old.size() * 2, WordEntry{});
        mask_ = slots_.size() - 1;
        for (const WordEntry& slot : old) {
            if (slot.bytes != nullptr) {
                std::size_t i = slot.hash & mask_;
                while (slots_[i].bytes != nullptr) {
                    i = (i + 1) & mask_;
                }
                slots_[i] = slot;
            }
        }
    }

    std::vector<WordEntry> slots_;
    std::size_t mask_ = 0;
    std::size_t used_ = 0;
};

// pair key -> id. Key 0 never occurs (token ids start at 1), so it marks an
// empty slot.
class KeyIndex {
   public:
    static constexpr u32 kMissing = 0xFFFFFFFFu;

    explicit KeyIndex(std::size_t expected = 1024) { reset(expected); }

    void reset(std::size_t expected) {
        std::size_t capacity = 1024;
        while (capacity < expected * 2) {
            capacity <<= 1;
        }
        keys_.assign(capacity, 0);
        values_.assign(capacity, kMissing);
        mask_ = capacity - 1;
        used_ = 0;
    }

    u32 find(u64 key) const {
        std::size_t i = mix64(key) & mask_;
        for (;;) {
            if (keys_[i] == key) {
                return values_[i];
            }
            if (keys_[i] == 0) {
                return kMissing;
            }
            i = (i + 1) & mask_;
        }
    }

    // Starts loading the slot `key` probes first, so that a find() issued a
    // few keys later does not wait on main memory.
    void prefetch(u64 key) const {
        __builtin_prefetch(&keys_[mix64(key) & mask_]);
    }

    // Inserts a key that is not present yet.
    void insert(u64 key, u32 value) {
        std::size_t i = mix64(key) & mask_;
        while (keys_[i] != 0) {
            i = (i + 1) & mask_;
        }
        keys_[i] = key;
        values_[i] = value;
        if (++used_ * 10 > keys_.size() * 7) {
            grow();
        }
    }

   private:
    void grow() {
        std::vector<u64> old_keys;
        std::vector<u32> old_values;
        old_keys.swap(keys_);
        old_values.swap(values_);
        keys_.assign(old_keys.size() * 2, 0);
        values_.assign(old_keys.size() * 2, kMissing);
        mask_ = keys_.size() - 1;
        for (std::size_t j = 0; j < old_keys.size(); ++j) {
            if (old_keys[j] != 0) {
                std::size_t i = mix64(old_keys[j]) & mask_;
                while (keys_[i] != 0) {
                    i = (i + 1) & mask_;
                }
                keys_[i] = old_keys[j];
                values_[i] = old_values[j];
            }
        }
    }

    std::vector<u64> keys_;
    std::vector<u32> values_;
    std::size_t mask_ = 0;
    std::size_t used_ = 0;
};

}  // namespace bpe

#endif
