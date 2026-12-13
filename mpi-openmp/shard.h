#ifndef BPE_SHARD_H_
#define BPE_SHARD_H_
// One shard of the distributed Task 2: the words owned by one OpenMP thread of
// one rank, with everything needed to merge pairs inside them.
//
// The merge machinery is the reference's (src/task2.cpp): words as linked lists
// of token slots, a positions list per pair, and per-(pair, word) groups that
// keep the distinct-word count exact. What changes is ownership: a shard never
// decides which pairs to merge and keeps no global counts. It merges the pairs
// it is told to, and records how its merges changed each pair's count and
// distinct-word count as a delta. The deltas of all shards, summed, are the
// global change -- valid because every distinct word lives in exactly one
// shard.
//
// Shards share nothing while merging, so the threads of a rank run them in
// parallel with no locks.

#include "word_table.h"

#include <cstdint>
#include <vector>

namespace bpe {

// "No position / no id" in the u32 arrays below.
constexpr u32 kNone = 0xFFFFFFFFu;

// How one pair's global count and distinct-word count change.
struct PairDelta {
    u64 key;
    std::int64_t count;
    std::int64_t words;
};

inline u64 pack_pair(u32 left, u32 right) {
    return (static_cast<u64>(left) << 32) | static_cast<u64>(right);
}

inline u32 pair_left(u64 key) { return static_cast<u32>(key >> 32); }

inline u32 pair_right(u64 key) { return static_cast<u32>(key); }

class Shard {
   public:
    // Lays out the words (bytes + global frequency) and counts their initial
    // pairs; the initial counts are reported by the first collect_deltas.
    void build(const WordTable& words);

    // Makes room for token ids below `vocabulary_size` (call before merging
    // tokens created this round).
    void ensure_vocabulary(std::size_t vocabulary_size);

    // Merges every occurrence of `key` in this shard into `merged_token`.
    void merge(u64 key, u32 merged_token);

    // Appends the deltas accumulated since the last call and clears them.
    void collect_deltas(std::vector<PairDelta>& out);

    // Weighted occurrences of every token in this shard's words.
    const std::vector<u64>& token_count() const { return token_count_; }

    std::size_t word_count() const { return word_frequencies_.size(); }

   private:
    struct LocalPair {
        u64 key = 0;
        std::vector<u32> positions;
        u32 last_word = kNone;
        u32 last_group = kNone;
        std::int64_t delta_count = 0;
        std::int64_t delta_words = 0;
        bool touched = false;
    };

    bool is_live(u32 position) const;
    bool pair_is_at(u32 position, u32 left, u32 right) const;
    u32 create_pair_state(u64 key);
    u32 get_left_pair_state(u32 left, u32 merged);
    u32 get_right_pair_state(u32 merged, u32 right);
    u32 get_word_group(u32 state_id, u32 word);
    void touch(u32 state_id);
    void remove_edge(u32 start, u64 frequency);
    void add_edge(u32 start, u32 state_id, u32 word, u64 frequency);

    std::vector<u64> word_frequencies_;
    std::vector<u32> token_;
    std::vector<u32> previous_;
    std::vector<u32> next_;
    std::vector<u32> word_of_;
    std::vector<u32> edge_group_;
    std::vector<u8> alive_;
    std::vector<u64> token_count_;
    std::vector<LocalPair> pair_states_;
    KeyIndex key_to_state_;
    std::vector<u32> group_state_;
    std::vector<u32> group_count_;
    u32 free_head_ = kNone;  // dead groups are reused; see get_word_group
    std::vector<u32> left_stamp_;
    std::vector<u32> left_state_;
    std::vector<u32> right_stamp_;
    std::vector<u32> right_state_;
    u32 same_stamp_ = kNone;
    u32 same_state_ = kNone;
    std::vector<u32> touched_;
};

}  // namespace bpe

#endif
