#include "bpe.h"
#include "absl/log/log.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>
#include <omp.h>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>

namespace bpe {
namespace {

std::int64_t elapsed_ms(const std::chrono::steady_clock::time_point& start,
                        const std::chrono::steady_clock::time_point& end) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(end - start)
        .count();
}

constexpr std::uint64_t kOnes = ~0ULL / 255;
std::uint64_t hasless_any(std::uint64_t x, unsigned limit) {
    return (x - kOnes * limit) & ~x & (kOnes * 128);
}
std::uint64_t haszero(std::uint64_t x) { return hasless_any(x, 1); }

struct ChunkedHash {
    const Byte* end;
    std::size_t operator()(const Byte* s) const {
        std::size_t h = 1469598103934665603ULL;
        const Byte* p = s;
        while (p + 8 <= end) {
            std::uint64_t c;
            std::memcpy(&c, p, 8);
            const std::uint64_t z = haszero(c);
            if (z) {
                const std::size_t n = __builtin_ctzll(z) >> 3;
                h ^= (c & ((1ULL << (8 * n)) - 1)) * 0x100000001b3ULL;
                h ^= static_cast<std::size_t>(n + 1) * 0x100000001b3ULL;
                return h;
            }
            h = (h ^ c) * 0x100000001b3ULL;
            p += 8;
        }
        const Byte* q = p;
        while (*q) {
            ++q;
        }
        const std::size_t n = static_cast<std::size_t>(q - p);
        std::uint64_t c = 0;
        std::memcpy(&c, p, n);
        h ^= (c & ((1ULL << (8 * n)) - 1)) * 0x100000001b3ULL;
        h ^= static_cast<std::size_t>(n + 1) * 0x100000001b3ULL;
        return h;
    }
};

struct ChunkedEq {
    const Byte* end;
    bool operator()(const Byte* a, const Byte* b) const {
        if (a == b) {
            return true;
        }
        const Byte* pa = a;
        const Byte* pb = b;
        while (pa + 8 <= end && pb + 8 <= end) {
            std::uint64_t ca, cb;
            std::memcpy(&ca, pa, 8);
            std::memcpy(&cb, pb, 8);
            const std::uint64_t z = haszero(ca) | haszero(cb);
            if (z) {
                const std::size_t p = __builtin_ctzll(z) >> 3;
                const std::uint64_t mask =
                    (p == 7) ? ~std::uint64_t{0}
                             : ((std::uint64_t{1} << (8 * (p + 1))) - 1);
                return ((ca ^ cb) & mask) == 0;
            }
            if (ca != cb) {
                return false;
            }
            pa += 8;
            pb += 8;
        }
        while (*pa && *pa == *pb) {
            ++pa;
            ++pb;
        }
        return *pa == *pb;
    }
};

using WordMap = std::unordered_map<const Byte*, std::size_t, ChunkedHash, ChunkedEq>;

using PairKey = std::uint64_t;

inline PairKey make_key(std::uint32_t left, std::uint32_t right) {
    return (static_cast<std::uint64_t>(left) << 32) | static_cast<std::uint64_t>(right);
}

inline std::uint32_t key_left(PairKey key) { return static_cast<std::uint32_t>(key >> 32); }
inline std::uint32_t key_right(PairKey key) { return static_cast<std::uint32_t>(key & 0xFFFFFFFF); }

struct FastHash {
    std::size_t operator()(std::uint64_t k) const {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53ULL;
        k ^= k >> 33;
        return static_cast<std::size_t>(k);
    }
};

// Each pair lives in exactly one shard, so one thread per shard can mutate
// the shards concurrently without sharing any unordered_map.
constexpr int kNumShards = 64;

// Top bits pick the shard; the low bits stay free for bucket selection inside it.
inline int shard_of(PairKey key) { return static_cast<int>(FastHash{}(key) >> 58); }

struct PairInfo {
    std::uint64_t weighted_count = 0;
    // Append-only superset of the words containing this pair; stale entries
    // are pruned lazily in pop_best_from_heap.
    std::vector<std::uint32_t> word_indices;
};

using PairMap = std::unordered_map<PairKey, PairInfo, FastHash>;
using ShardedPairs = std::vector<PairMap>;

struct BestPair {
    bool found = false;
    PairKey key = 0;
    std::uint64_t count = 0;
};

struct QueueEntry {
    std::uint64_t count;
    PairKey key;
};

// Lexicographic (unsigned byte) comparison of a1+a2 against b1+b2 without
// materialising either concatenation. Returns <0, 0 or >0 like strcmp.
int compare_concat(const std::string& a1, const std::string& a2,
                   const std::string& b1, const std::string& b2) {
    const std::size_t la = a1.size() + a2.size();
    const std::size_t lb = b1.size() + b2.size();
    const std::size_t n = std::min(la, lb);
    for (std::size_t i = 0; i < n; ++i) {
        const unsigned char ca = static_cast<unsigned char>(i < a1.size() ? a1[i] : a2[i - a1.size()]);
        const unsigned char cb = static_cast<unsigned char>(i < b1.size() ? b1[i] : b2[i - b1.size()]);
        if (ca != cb) {
            return ca < cb ? -1 : 1;
        }
    }
    return (la < lb) ? -1 : (la > lb ? 1 : 0);
}

// Max-heap on count; ties go to the lexicographically smallest merged string.
struct QueueCompare {
    const std::vector<std::string>* id_to_str;

    bool operator()(const QueueEntry& a, const QueueEntry& b) const {
        if (a.count != b.count) {
            return a.count < b.count;
        }
        const std::vector<std::string>& s = *id_to_str;
        return compare_concat(s[key_left(a.key)], s[key_right(a.key)],
                              s[key_left(b.key)], s[key_right(b.key)]) > 0;
    }
};

using PairHeap = std::priority_queue<QueueEntry, std::vector<QueueEntry>, QueueCompare>;

struct DllWord {
    std::vector<std::uint32_t> tokens;
    std::vector<std::int32_t> prev;
    std::vector<std::int32_t> next;
    std::int32_t head = 0;
    std::uint64_t freq = 0;
};

constexpr std::uint32_t kNoWord = static_cast<std::uint32_t>(-1);

struct PairDelta {
    PairKey key;
    std::int64_t freq_diff;
    std::uint32_t add_w;
};

// Must match the separator set of the reference split_words in corpus.cpp.
inline bool is_separator(Byte b) {
    return b == 0x20 || b == 0x09 || b == 0x0A || b == 0x0D || b == 0x00;
}

std::vector<Word> parallel_split_words(std::vector<Byte>& input) {
    input.push_back(Byte('\0'));
    const std::size_t n = input.size();
    const int num_chunks = omp_get_max_threads();

    // Chunk boundaries are moved forward onto separator bytes so no word
    // straddles two chunks. Computed serially: this pass only reads.
    std::vector<std::size_t> bounds(num_chunks + 1, n);
    bounds[0] = 0;
    for (int c = 1; c < num_chunks; ++c) {
        std::size_t b = std::max(bounds[c - 1], n / num_chunks * c);
        while (b < n && !is_separator(input[b])) {
            ++b;
        }
        bounds[c] = b;
    }

    // Each chunk NULs every separator inside its own range, which also
    // terminates the last word of the previous chunk (its terminator is the
    // first byte of this range). No thread writes outside its range.
    std::vector<std::vector<Word>> local(num_chunks);
    Byte* const data = input.data();
    #pragma omp parallel for schedule(static, 1)
    for (int c = 0; c < num_chunks; ++c) {
        const std::size_t lo = bounds[c];
        const std::size_t hi = bounds[c + 1];
        std::vector<Word>& out = local[c];
        out.reserve((hi - lo) / 6 + 1);
        std::size_t i = lo;
        while (i < hi) {
            while (i < hi && is_separator(data[i])) {
                data[i] = Byte('\0');
                ++i;
            }
            if (i == hi) {
                break;
            }
            out.push_back(Word{data + i});
            // Skip ordinary word bytes eight at a time. A hit only means
            // "possibly whitespace"; the exact separator test below keeps
            // bytes such as 0x01 valid inside a word.
            while (i + 8 <= hi) {
                std::uint64_t chunk;
                std::memcpy(&chunk, data + i, 8);
                if (hasless_any(chunk, 0x21) != 0) {
                    break;
                }
                i += 8;
            }
            while (i < hi && !is_separator(data[i])) {
                ++i;
            }
        }
    }

    std::vector<std::size_t> offsets(num_chunks + 1, 0);
    for (int c = 0; c < num_chunks; ++c) {
        offsets[c + 1] = offsets[c] + local[c].size();
    }
    std::vector<Word> words(offsets[num_chunks]);
    #pragma omp parallel for schedule(static, 1)
    for (int c = 0; c < num_chunks; ++c) {
        std::copy(local[c].begin(), local[c].end(), words.begin() + offsets[c]);
    }
    return words;
}

}  // namespace

void merge_parallel(std::vector<WordMap>& thread_counts, WordMap& merged) {
    #pragma omp parallel
    {
        int thread_id = omp_get_thread_num();
        for (int stride = 1; stride < thread_counts.size(); stride *= 2) {
            if (thread_id % (2 * stride) == 0 && thread_id + stride < thread_counts.size()) {
                WordMap& counts = thread_counts[thread_id];
                WordMap& other = thread_counts[thread_id + stride];
                counts.reserve(counts.size() + other.size());
                for (const auto& [key, count] : other) {
                    counts[key] += count;
                }
            }
            #pragma omp barrier
        }
    }
    merged = std::move(thread_counts[0]);
}

void parallel_task1(std::vector<Byte>& input, Results& results) {
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    const std::vector<Word> words = parallel_split_words(input);
    const std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
    LOG(INFO) << "split words: " << elapsed_ms(t0, t1) << " ms";

    results.word_counts.clear();
    results.char_splits.clear();
    const std::chrono::steady_clock::time_point t_wc0 = std::chrono::steady_clock::now();
    if (words.empty()) {
        LOG(INFO) << "word count: 0 ms; char split: 0 ms";
        return;
    }

    const Byte* end = words.back().bytes;
    while (*end) {
        ++end;
    }
    ++end;

    const int num_threads = omp_get_max_threads();
    std::vector<WordMap> thread_counts(num_threads, WordMap(0, ChunkedHash{end}, ChunkedEq{end}));

    #pragma omp parallel
    {
        int thread_id = omp_get_thread_num();
        WordMap& counts = thread_counts[thread_id];
        const std::size_t share =
            (words.size() + static_cast<std::size_t>(num_threads) - 1) /
            static_cast<std::size_t>(num_threads);
        counts.reserve(share / 2 + 256);

        #pragma omp for schedule(static)
        for (std::size_t i = 0; i < words.size(); ++i) {
            ++counts[words[i].bytes];
        }
    }

    WordMap merged;
    const std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
    merge_parallel(thread_counts, merged);
    const std::chrono::steady_clock::time_point t3 = std::chrono::steady_clock::now();
    LOG(INFO) << "word count: " << elapsed_ms(t_wc0, t2) << " ms; merge: " << elapsed_ms(t2, t3) << " ms";

    std::vector<std::pair<const Byte*, std::size_t>> vector_merged;
    vector_merged.reserve(merged.size());
    for (const auto& [key, count] : merged) {
        vector_merged.push_back({key, count});
    }

    const std::size_t n = vector_merged.size();
    results.word_counts.resize(n);
    results.char_splits.resize(n);

    const std::chrono::steady_clock::time_point t4 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < n; ++i) {
        const Byte* word = vector_merged[i].first;
        const std::size_t count = vector_merged[i].second;
        const std::size_t len = std::strlen(reinterpret_cast<const char*>(word));
        std::vector<Byte> bytes(word, word + len);
        results.word_counts[i] = WordCount{bytes, count};
        results.char_splits[i] = CharSplit{std::move(bytes), count};
    }
    const std::chrono::steady_clock::time_point t5 = std::chrono::steady_clock::now();
    LOG(INFO) << "char split fill: " << elapsed_ms(t4, t5) << " ms";
}

ShardedPairs count_pairs_parallel(const std::vector<DllWord>& words) {
    const int num_threads = omp_get_max_threads();
    std::vector<ShardedPairs> thread_maps(num_threads, ShardedPairs(kNumShards));

    #pragma omp parallel
    {
        ShardedPairs& local = thread_maps[omp_get_thread_num()];

        #pragma omp for schedule(static)
        for (std::size_t w = 0; w < words.size(); ++w) {
            const DllWord& wd = words[w];
            const std::uint32_t w32 = static_cast<std::uint32_t>(w);
            std::int32_t curr = wd.head;
            while (curr != -1) {
                const std::int32_t nxt = wd.next[curr];
                if (nxt != -1) {
                    const PairKey key = make_key(wd.tokens[curr], wd.tokens[nxt]);
                    PairInfo& info = local[shard_of(key)][key];
                    info.weighted_count += wd.freq;
                    if (info.word_indices.empty() || info.word_indices.back() != w32) {
                        info.word_indices.push_back(w32);
                    }
                }
                curr = nxt;
            }
        }
    }

    // Shard s of every thread map is read and freed only by the thread that
    // merges shard s, so the merge runs in parallel across shards.
    ShardedPairs shards(kNumShards);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int s = 0; s < kNumShards; ++s) {
        std::size_t total = 0;
        for (int t = 0; t < num_threads; ++t) {
            total += thread_maps[t][s].size();
        }
        PairMap& merged = shards[s];
        merged.reserve(total);
        for (int t = 0; t < num_threads; ++t) {
            for (const auto& [key, info] : thread_maps[t][s]) {
                PairInfo& merged_info = merged[key];
                merged_info.weighted_count += info.weighted_count;
                merged_info.word_indices.insert(merged_info.word_indices.end(),
                                                info.word_indices.begin(),
                                                info.word_indices.end());
            }
            PairMap().swap(thread_maps[t][s]);
        }
    }
    return shards;
}

std::unordered_map<std::uint32_t, std::uint64_t> tally_final_tokens(const std::vector<DllWord>& words) {
    const int num_threads = omp_get_max_threads();
    std::vector<std::unordered_map<std::uint32_t, std::uint64_t>> thread_tallies(num_threads);

    #pragma omp parallel
    {
        auto& local = thread_tallies[omp_get_thread_num()];

        #pragma omp for schedule(static)
        for (std::size_t w = 0; w < words.size(); ++w) {
            const DllWord& wd = words[w];
            std::int32_t curr = wd.head;
            while (curr != -1) {
                local[wd.tokens[curr]] += wd.freq;
                curr = wd.next[curr];
            }
        }
    }

    for (std::size_t i = 1; i < thread_tallies.size(); ++i) {
        for (const auto& [token, count] : thread_tallies[i]) {
            thread_tallies[0][token] += count;
        }
    }
    return thread_tallies[0];
}

bool word_contains_pair(const DllWord& wd, std::uint32_t left, std::uint32_t right) {
    std::int32_t curr = wd.head;
    while (curr != -1) {
        const std::int32_t nxt = wd.next[curr];
        if (nxt != -1 && wd.tokens[curr] == left && wd.tokens[nxt] == right) {
            return true;
        }
        curr = nxt;
    }
    return false;
}

BestPair pop_best_from_heap(PairHeap& heap, ShardedPairs& shards, const std::vector<DllWord>& words) {
    while (!heap.empty()) {
        const QueueEntry top = heap.top();
        heap.pop();

        PairMap& shard = shards[shard_of(top.key)];
        auto it = shard.find(top.key);
        if (it == shard.end()) {
            continue;
        }
        PairInfo& info = it->second;

        if (info.word_indices.size() < 2) {
            continue;
        }

        if (top.count != info.weighted_count) {
            if (info.weighted_count > 0) {
                heap.push(QueueEntry{info.weighted_count, top.key});
            }
            continue;
        }
        if (top.count == 0) {
            continue;
        }

        // Confirm the pair still occurs in >= 2 distinct words, pruning stale
        // indices (swap-and-pop) as they are discovered.
        const std::uint32_t left = key_left(top.key);
        const std::uint32_t right = key_right(top.key);
        std::uint32_t valid_words = 0;
        std::size_t i = 0;
        while (i < info.word_indices.size()) {
            if (word_contains_pair(words[info.word_indices[i]], left, right)) {
                ++i;
                if (++valid_words >= 2) {
                    break;
                }
            } else {
                info.word_indices[i] = info.word_indices.back();
                info.word_indices.pop_back();
            }
        }
        if (valid_words < 2) {
            continue;
        }
        return BestPair{true, top.key, top.count};
    }
    return BestPair{false, 0, 0};
}


namespace fast2 {


using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr u32 no_position = std::numeric_limits<u32>::max();
constexpr u32 byte_value_count = 256;

u64 pack_pair(u32 left, u32 right) {
    return (static_cast<u64>(left) << 32) | static_cast<u64>(right);
}

u32 pair_left(u64 key) { return static_cast<u32>(key >> 32); }

u32 pair_right(u64 key) { return static_cast<u32>(key); }

u64 text_fingerprint(const std::string& left, const std::string& right) {
    u64 fingerprint = 0;
    std::size_t i = 0;
    const std::size_t n = std::min<std::size_t>(left.size(), 8);
    for (; i < n; ++i) {
        fingerprint |= static_cast<u64>(static_cast<u8>(left[i]))
                       << (8 * (7 - i));
    }
    const std::size_t m = std::min<std::size_t>(right.size(), 8 - i);
    for (std::size_t j = 0; j < m; ++j, ++i) {
        fingerprint |= static_cast<u64>(static_cast<u8>(right[j]))
                       << (8 * (7 - i));
    }
    return fingerprint;
}

struct pair_state {
    u64 key = 0;
    u64 count = 0;
    u32 word_count = 0;
    std::vector<u32> positions;
    u32 last_word = no_position;
    u32 last_group = no_position;
    u64 fingerprint = 0;
};

struct queue_entry {
    u64 count = 0;
    u64 fingerprint = 0;
    u32 state = 0;
};

struct task2_state;

struct queue_compare {
    const task2_state* state = nullptr;

    bool operator()(const queue_entry& left, const queue_entry& right) const;
};

struct queue_heap {
    std::vector<queue_entry> data;
    queue_compare comp;

    bool empty() const { return data.empty(); }

    const queue_entry& top() const { return data.front(); }

    void push(queue_entry entry) {
        data.push_back(entry);
        sift_up(data.size() - 1);
    }

    void pop() {
        data[0] = std::move(data.back());
        data.pop_back();
        if (!data.empty()) {
            sift_down(0);
        }
    }

   private:
    static std::size_t parent(std::size_t i) { return (i - 1) / 4; }
    static std::size_t first_child(std::size_t i) { return 4 * i + 1; }

    void sift_up(std::size_t i) {
        while (i > 0) {
            const std::size_t p = parent(i);
            if (!comp(data[p], data[i])) {
                break;
            }
            std::swap(data[p], data[i]);
            i = p;
        }
    }

    void sift_down(std::size_t i) {
        for (;;) {
            const std::size_t fc = first_child(i);
            if (fc >= data.size()) {
                break;
            }
            std::size_t best = fc;
            const std::size_t end = std::min(fc + 4, data.size());
            for (std::size_t c = fc + 1; c < end; ++c) {
                if (comp(data[best], data[c])) {
                    best = c;
                }
            }
            if (!comp(data[i], data[best])) {
                break;
            }
            std::swap(data[i], data[best]);
            i = best;
        }
    }
};

struct task2_state {
    std::vector<u64> word_frequencies;
    std::vector<u32> token;
    std::vector<u32> previous;
    std::vector<u32> next;
    std::vector<u32> word_of;
    std::vector<u32> edge_group;
    std::vector<u8> alive;
    std::vector<u64> token_count;
    std::vector<std::string> vocabulary;
    std::vector<pair_state> pair_states;
    std::vector<u32> group_state;
    std::vector<u32> group_count;
    std::vector<u32> left_stamp;
    std::vector<u32> left_state;
    std::vector<u32> right_stamp;
    std::vector<u32> right_state;
    u32 same_stamp = no_position;
    u32 same_state = no_position;
    std::vector<u32> born_states;
    // dead groups are reused; a dead group's group_count holds the next index
    u32 free_head = no_position;
};

bool queue_compare::operator()(const queue_entry& left,
                               const queue_entry& right) const {
    if (left.count != right.count) {
        return left.count < right.count;
    }
    if (left.fingerprint != right.fingerprint) {
        return left.fingerprint > right.fingerprint;
    }
    const pair_state& a = state->pair_states[left.state];
    const pair_state& b = state->pair_states[right.state];
    const std::string left_text = state->vocabulary[pair_left(a.key)] +
                                  state->vocabulary[pair_right(a.key)];
    const std::string right_text = state->vocabulary[pair_left(b.key)] +
                                   state->vocabulary[pair_right(b.key)];
    return std::strcmp(left_text.c_str(), right_text.c_str()) > 0;
}

bool is_live(const task2_state& state, u32 position) {
    return position != no_position && state.alive[position] != 0;
}

u32 create_pair_state(task2_state& state, u64 key) {
    const u32 state_id = static_cast<u32>(state.pair_states.size());
    state.pair_states.push_back(pair_state{});
    pair_state& pair = state.pair_states.back();
    pair.key = key;
    pair.fingerprint = text_fingerprint(state.vocabulary[pair_left(key)],
                                        state.vocabulary[pair_right(key)]);
    state.born_states.push_back(state_id);
    return state_id;
}

u32 get_left_pair_state(task2_state& state, u32 left, u32 merged) {
    if (left == merged) {
        if (state.same_stamp != merged) {
            state.same_stamp = merged;
            state.same_state =
                create_pair_state(state, pack_pair(merged, merged));
        }
        return state.same_state;
    }
    if (state.left_stamp[left] != merged) {
        state.left_stamp[left] = merged;
        state.left_state[left] =
            create_pair_state(state, pack_pair(left, merged));
    }
    return state.left_state[left];
}

u32 get_right_pair_state(task2_state& state, u32 merged, u32 right) {
    if (right == merged) {
        if (state.same_stamp != merged) {
            state.same_stamp = merged;
            state.same_state =
                create_pair_state(state, pack_pair(merged, merged));
        }
        return state.same_state;
    }
    if (state.right_stamp[right] != merged) {
        state.right_stamp[right] = merged;
        state.right_state[right] =
            create_pair_state(state, pack_pair(merged, right));
    }
    return state.right_state[right];
}

u32 get_word_group(task2_state& state, u32 state_id, u32 word) {
    pair_state& pair = state.pair_states[state_id];
    if (pair.last_word == word) {
        return pair.last_group;
    }
    u32 group;
    if (state.free_head != no_position) {
        group = state.free_head;
        state.free_head = state.group_count[group];
        state.group_count[group] = 0;
        state.group_state[group] = state_id;
    } else {
        group = static_cast<u32>(state.group_state.size());
        state.group_state.push_back(state_id);
        state.group_count.push_back(0);
    }
    pair.last_word = word;
    pair.last_group = group;
    return group;
}

void remove_edge(task2_state& state, u32 start, u64 frequency) {
    const u32 group = state.edge_group[start];
    if (group == no_position || state.group_count[group] == 0) {
        std::abort();
    }
    pair_state& pair = state.pair_states[state.group_state[group]];
    --state.group_count[group];
    if (pair.count < frequency) {
        std::abort();
    }
    pair.count -= frequency;
    if (state.group_count[group] == 0) {
        if (pair.word_count == 0) {
            std::abort();
        }
        --pair.word_count;
        if (pair.last_group == group) {
            pair.last_group = no_position;
            pair.last_word = no_position;
        }
        state.group_count[group] = state.free_head;
        state.free_head = group;
    }
    state.edge_group[start] = no_position;
}

void add_edge(task2_state& state, u32 start, u32 state_id, u32 word,
              u64 frequency) {
    const u32 group = get_word_group(state, state_id, word);
    pair_state& pair = state.pair_states[state_id];
    if (state.group_count[group]++ == 0) {
        ++pair.word_count;
    }
    pair.count += frequency;
    pair.positions.push_back(start);
    state.edge_group[start] = group;
}

bool pair_is_at(const task2_state& state, u32 position, u32 left, u32 right) {
    if (!is_live(state, position) || state.token[position] != left) {
        return false;
    }
    const u32 next_position = state.next[position];
    return is_live(state, next_position) && state.token[next_position] == right;
}

void push_born_states(task2_state& state, queue_heap& queue) {
    for (u32 state_id : state.born_states) {
        const pair_state& pair = state.pair_states[state_id];
        if (pair.word_count >= 2 && pair.count != 0) {
            queue.push(queue_entry{pair.count, pair.fingerprint, state_id});
        }
    }
    state.born_states.clear();
}

u32 pop_best_state(task2_state& state, queue_heap& queue) {
    while (!queue.empty()) {
        const queue_entry entry = queue.top();
        queue.pop();
        const pair_state& pair = state.pair_states[entry.state];
        if (pair.word_count < 2 || pair.count == 0) {
            continue;
        }
        if (entry.count != pair.count) {
            queue.push(queue_entry{pair.count, pair.fingerprint, entry.state});
            continue;
        }
        return entry.state;
    }
    return no_position;
}

void build_state(const std::vector<CharSplit>& splits, task2_state& state) {
    if (splits.size() >= no_position) {
        throw std::length_error("too many distinct words");
    }

    state.vocabulary.resize(byte_value_count);
    state.token_count.assign(byte_value_count, 0);
    for (u32 value = 1; value < byte_value_count; ++value) {
        state.vocabulary[value].assign(1, static_cast<char>(value));
    }

    state.word_frequencies.reserve(splits.size());
    std::size_t slot_count = 0;
    for (const CharSplit& split : splits) {
        slot_count += split.chars.size() + 1;
    }
    if (slot_count >= no_position) {
        throw std::length_error("input has too many byte positions");
    }
    state.token.reserve(slot_count);
    state.previous.reserve(slot_count);
    state.next.reserve(slot_count);
    state.word_of.reserve(slot_count);
    state.edge_group.reserve(slot_count);
    state.alive.reserve(slot_count);
    state.group_state.reserve(slot_count);
    state.group_count.reserve(slot_count);

    std::vector<u32> initial_state(byte_value_count * byte_value_count,
                                   no_position);
    for (u32 word = 0; word < splits.size(); ++word) {
        const CharSplit& split = splits[word];
        state.word_frequencies.push_back(split.count);
        const u32 first = static_cast<u32>(state.token.size());

        for (std::size_t index = 0; index < split.chars.size(); ++index) {
            const u32 position = static_cast<u32>(state.token.size());
            const u32 value = split.chars[index];
            if (value == 0) {
                throw std::invalid_argument("word contains a NUL byte");
            }
            state.token.push_back(value);
            state.previous.push_back(index == 0 ? no_position : position - 1);
            state.next.push_back(position + 1);
            state.word_of.push_back(word);
            state.edge_group.push_back(no_position);
            state.alive.push_back(1);
            state.token_count[value] += split.count;
        }

        const u32 sentinel = static_cast<u32>(state.token.size());
        state.token.push_back(0);
        state.previous.push_back(split.chars.empty() ? no_position
                                                     : sentinel - 1);
        state.next.push_back(no_position);
        state.word_of.push_back(word);
        state.edge_group.push_back(no_position);
        state.alive.push_back(0);

        if (split.chars.empty()) {
            continue;
        }
        for (u32 position = first; is_live(state, position);
             position = state.next[position]) {
            const u32 next_position = state.next[position];
            if (!is_live(state, next_position)) {
                break;
            }
            const u32 left = state.token[position];
            const u32 right = state.token[next_position];
            u32& state_id = initial_state[left * byte_value_count + right];
            if (state_id == no_position) {
                state_id = create_pair_state(state, pack_pair(left, right));
            }

            pair_state& pair = state.pair_states[state_id];
            u32 group = no_position;
            if (pair.last_word == word) {
                group = pair.last_group;
            } else {
                group = static_cast<u32>(state.group_state.size());
                state.group_state.push_back(state_id);
                state.group_count.push_back(0);
                pair.last_word = word;
                pair.last_group = group;
                ++pair.word_count;
            }
            ++state.group_count[group];
            pair.count += split.count;
            pair.positions.push_back(position);
            state.edge_group[position] = group;
        }
    }

    state.born_states.clear();
    const std::size_t cache_size = state.vocabulary.size() + 1024;
    state.left_stamp.assign(cache_size, no_position);
    state.left_state.assign(cache_size, no_position);
    state.right_stamp.assign(cache_size, no_position);
    state.right_state.assign(cache_size, no_position);
}

void run_merge_loop(task2_state& state) {
    queue_heap queue;
    queue.comp.state = &state;
    for (u32 state_id = 0; state_id < state.pair_states.size(); ++state_id) {
        const pair_state& pair = state.pair_states[state_id];
        if (pair.word_count >= 2) {
            queue.push(queue_entry{pair.count, pair.fingerprint, state_id});
        }
    }

    struct removed_edge {
        u32 state_id;
        u64 frequency;
    };
    struct dead_group {
        u32 group;
        u32 state_id;
    };
    struct new_edge {
        u32 start;
        u32 word;
    };
    struct word_group {
        std::size_t begin;
        std::size_t end;
    };
    struct thread_batch {
        std::vector<removed_edge> removed;
        std::vector<dead_group> dead;
        std::vector<new_edge> added;
        std::vector<u32> scratch;
        u64 merged_frequency = 0;
    };

    const int num_threads = omp_get_max_threads();
    std::vector<thread_batch> batches(static_cast<std::size_t>(num_threads));
    std::vector<word_group> groups;

    for (;;) {
        const u32 best_state = pop_best_state(state, queue);
        if (best_state == no_position) {
            break;
        }

        const u64 best_key = state.pair_states[best_state].key;
        std::vector<u32> positions =
            std::move(state.pair_states[best_state].positions);
        const u32 left_token = pair_left(best_key);
        const u32 right_token = pair_right(best_key);
        const u32 merged_token = static_cast<u32>(state.vocabulary.size());

        std::string merged_text;
        merged_text.reserve(state.vocabulary[left_token].size() +
                            state.vocabulary[right_token].size());
        merged_text.append(state.vocabulary[left_token]);
        merged_text.append(state.vocabulary[right_token]);
        state.vocabulary.push_back(std::move(merged_text));
        state.token_count.push_back(0);
        if (state.left_stamp.size() <= merged_token) {
            const std::size_t new_size = std::max<std::size_t>(
                state.left_stamp.size() * 2, merged_token + 1024);
            state.left_stamp.resize(new_size, no_position);
            state.left_state.resize(new_size, no_position);
            state.right_stamp.resize(new_size, no_position);
            state.right_state.resize(new_size, no_position);
        }

        // Most BPE rounds are tiny. Keep the original low-overhead sequential
        // path unless there is enough independent word-level work to amortize
        // an OpenMP team launch and a reduction pass.
        const bool maybe_parallel =
            num_threads > 1 && positions.size() >= 2048;

        groups.clear();
        if (maybe_parallel) {
            for (std::size_t begin = 0; begin < positions.size();) {
                const u32 word = state.word_of[positions[begin]];
                std::size_t end = begin + 1;
                while (end < positions.size() &&
                       state.word_of[positions[end]] == word) {
                    ++end;
                }
                groups.push_back(word_group{begin, end});
                begin = end;
            }
        }

        const bool use_parallel = maybe_parallel &&
            groups.size() >= std::max<std::size_t>(256,
                16 * static_cast<std::size_t>(num_threads));

        if (!use_parallel) {
            u32 current_word = no_position;
            u64 frequency = 0;
            for (u32 position : positions) {
                if (!pair_is_at(state, position, left_token, right_token)) {
                    continue;
                }
                const u32 right_position = state.next[position];
                const u32 word = state.word_of[position];
                if (word != current_word) {
                    current_word = word;
                    frequency = state.word_frequencies[word];
                }
                const u32 left_position = state.previous[position];
                const u32 after_position = state.next[right_position];

                if (is_live(state, left_position)) {
                    remove_edge(state, left_position, frequency);
                }
                remove_edge(state, position, frequency);
                if (is_live(state, after_position)) {
                    remove_edge(state, right_position, frequency);
                }

                state.token_count[left_token] -= frequency;
                state.token_count[right_token] -= frequency;
                state.token_count[merged_token] += frequency;
                state.token[position] = merged_token;
                state.alive[right_position] = 0;
                state.next[position] = after_position;
                if (after_position != no_position) {
                    state.previous[after_position] = position;
                }
                state.previous[right_position] = no_position;
                state.next[right_position] = no_position;
                state.edge_group[right_position] = no_position;

                if (is_live(state, left_position)) {
                    const u32 state_id = get_left_pair_state(
                        state, state.token[left_position], merged_token);
                    add_edge(state, left_position, state_id, word, frequency);
                }
                if (is_live(state, after_position)) {
                    const u32 state_id = get_right_pair_state(
                        state, merged_token, state.token[after_position]);
                    add_edge(state, position, state_id, word, frequency);
                }
            }
            push_born_states(state, queue);
            continue;
        }

        const std::size_t estimated =
            positions.size() / static_cast<std::size_t>(num_threads) + 32;
        for (thread_batch& batch : batches) {
            batch.removed.clear();
            batch.dead.clear();
            batch.added.clear();
            batch.scratch.clear();
            batch.merged_frequency = 0;
            if (batch.removed.capacity() < estimated * 3) {
                batch.removed.reserve(estimated * 3);
            }
            if (batch.added.capacity() < estimated * 2) {
                batch.added.reserve(estimated * 2);
            }
        }

        #pragma omp parallel for schedule(static)
        for (std::size_t g = 0; g < groups.size(); ++g) {
            thread_batch& batch = batches[omp_get_thread_num()];
            batch.scratch.clear();

            const word_group group = groups[g];
            const u32 word = state.word_of[positions[group.begin]];
            const u64 frequency = state.word_frequencies[word];

            auto remove_edge_parallel = [&](u32 start) {
                const u32 group_id = state.edge_group[start];
                if (group_id == no_position) {
                    return;
                }
                const u32 state_id = state.group_state[group_id];
                if (state.group_count[group_id] == 0) {
                    std::abort();
                }
                --state.group_count[group_id];
                batch.removed.push_back(removed_edge{state_id, frequency});
                if (state.group_count[group_id] == 0) {
                    batch.dead.push_back(dead_group{group_id, state_id});
                }
                state.edge_group[start] = no_position;
            };

            for (std::size_t i = group.begin; i < group.end; ++i) {
                const u32 position = positions[i];
                if (!pair_is_at(state, position, left_token, right_token)) {
                    continue;
                }

                const u32 right_position = state.next[position];
                const u32 left_position = state.previous[position];
                const u32 after_position = state.next[right_position];

                if (is_live(state, left_position)) {
                    remove_edge_parallel(left_position);
                    batch.scratch.push_back(left_position);
                }
                remove_edge_parallel(position);
                batch.scratch.push_back(position);
                if (is_live(state, after_position)) {
                    remove_edge_parallel(right_position);
                }

                batch.merged_frequency += frequency;
                state.token[position] = merged_token;
                state.alive[right_position] = 0;
                state.next[position] = after_position;
                if (after_position != no_position) {
                    state.previous[after_position] = position;
                }
                state.previous[right_position] = no_position;
                state.next[right_position] = no_position;
                state.edge_group[right_position] = no_position;
            }

            std::sort(batch.scratch.begin(), batch.scratch.end());
            batch.scratch.erase(
                std::unique(batch.scratch.begin(), batch.scratch.end()),
                batch.scratch.end());
            for (u32 start : batch.scratch) {
                if (!is_live(state, start)) {
                    continue;
                }
                const u32 next_position = state.next[start];
                if (!is_live(state, next_position)) {
                    continue;
                }
                if (state.edge_group[start] != no_position) {
                    continue;
                }
                // Every newly exposed edge must include this round's fresh token.
                if (state.token[start] != merged_token &&
                    state.token[next_position] != merged_token) {
                    continue;
                }
                batch.added.push_back(new_edge{start, word});
            }
        }

        u64 total_merged_frequency = 0;
        for (thread_batch& batch : batches) {
            total_merged_frequency += batch.merged_frequency;
            for (const removed_edge& d : batch.removed) {
                pair_state& pair = state.pair_states[d.state_id];
                if (pair.count < d.frequency) {
                    std::abort();
                }
                pair.count -= d.frequency;
            }
            for (const dead_group& dead : batch.dead) {
                pair_state& pair = state.pair_states[dead.state_id];
                if (pair.word_count == 0) {
                    std::abort();
                }
                --pair.word_count;
                if (pair.last_group == dead.group) {
                    pair.last_group = no_position;
                    pair.last_word = no_position;
                }
                state.group_count[dead.group] = state.free_head;
                state.free_head = dead.group;
            }
        }

        state.token_count[left_token] -= total_merged_frequency;
        state.token_count[right_token] -= total_merged_frequency;
        state.token_count[merged_token] += total_merged_frequency;

        // Static scheduling gives each thread a contiguous run of word groups.
        // Reducing thread logs in thread-id order therefore preserves the same
        // word/position order used by the sequential positions lists.
        for (thread_batch& batch : batches) {
            for (const new_edge& edge : batch.added) {
                const u32 start = edge.start;
                const u32 next_position = state.next[start];
                if (!is_live(state, start) || !is_live(state, next_position) ||
                    state.edge_group[start] != no_position) {
                    continue;
                }
                const u32 left = state.token[start];
                const u32 right = state.token[next_position];
                u32 state_id;
                if (right == merged_token) {
                    state_id = get_left_pair_state(state, left, merged_token);
                } else if (left == merged_token) {
                    state_id = get_right_pair_state(state, merged_token, right);
                } else {
                    continue;
                }
                add_edge(state, start, state_id, edge.word,
                         state.word_frequencies[edge.word]);
            }
        }
        push_born_states(state, queue);
    }
}
void finalize_results(const task2_state& state, Results& results) {
    std::vector<u32> live_tokens;
    live_tokens.reserve(state.token_count.size());
    for (u32 token_id = 1; token_id < state.token_count.size(); ++token_id) {
        if (state.token_count[token_id] != 0) {
            live_tokens.push_back(token_id);
        }
    }
    std::sort(live_tokens.begin(), live_tokens.end(),
              [&state](u32 left, u32 right) {
                  if (state.token_count[left] != state.token_count[right]) {
                      return state.token_count[left] > state.token_count[right];
                  }
                  return std::strcmp(state.vocabulary[left].c_str(),
                                     state.vocabulary[right].c_str()) < 0;
              });

    results.tokens.clear();
    results.tokens.reserve(live_tokens.size());
    for (u32 token_id : live_tokens) {
        const std::string& text = state.vocabulary[token_id];
        results.tokens.push_back(
            TokenCount{std::vector<Byte>(text.begin(), text.end()),
                       static_cast<std::size_t>(state.token_count[token_id])});
    }
}

}  // namespace fast2

void parallel_task2(const std::vector<CharSplit>& splits, Results& results) {
    fast2::task2_state state;
    fast2::build_state(splits, state);
    fast2::run_merge_loop(state);
    fast2::finalize_results(state, results);
}

}  // namespace bpe
