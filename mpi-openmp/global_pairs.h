#ifndef BPE_GLOBAL_PAIRS_H_
#define BPE_GLOBAL_PAIRS_H_
// The global pair counts of Task 2, partitioned: every pair is owned by one
// shard (one OpenMP thread of one rank), chosen by hashing its key, and only
// that shard's PairPartition holds the pair's corpus-wide count and
// distinct-word count. Each round, every shard's count changes are routed to
// the owners, so applying them is spread over all threads of all ranks.
//
// Selecting a round's pairs is spread the same way. Each partition offers its
// own best pairs as candidates, in priority order; all candidates are
// allgathered, and every rank merges the lists identically into the round's
// 256. This finds the true global top 256: a pair's full count lives at its
// owner, so any pair in the global top 256 is also in its owner's top 256.
// The order is total -- count, then strcmp of the merged text, then the pair
// key -- so every rank derives the same 256 and all ranks stop in the same
// round, when every list is empty.

#include "shard.h"

#include <cstdint>
#include <string>
#include <vector>

namespace bpe {

// A pair offered for selection.
struct Candidate {
    u64 count;
    u64 fingerprint;  // first 8 bytes of the merged text, see text_fingerprint
    u64 key;
};

// True when `a` must be merged before `b` (the reference's priority order).
bool candidate_before(const Candidate& a, const Candidate& b,
                      const std::vector<std::string>& vocabulary);

class PairPartition {
   public:
    explicit PairPartition(const std::vector<std::string>* vocabulary);

    // Adds count changes for pairs this partition owns.
    void apply(const PairDelta* deltas, std::size_t n);

    // Call after the round's deltas are applied: queues the pairs that may have
    // become selectable.
    void finish_apply();

    // This partition's best eligible pairs (in at least two distinct words,
    // count > 0), at most `budget` of them, best first. They leave the heap
    // until restore() puts back the ones the round did not take.
    void candidates(std::size_t budget, std::vector<Candidate>& out);

    // The round took the first `taken` candidates; the rest stay selectable.
    void restore(std::size_t taken);

    std::size_t pair_count() const { return keys_.size(); }

   private:
    struct HeapEntry {
        u64 count;
        u64 fingerprint;
        u32 id;
    };

    bool lower_priority(const HeapEntry& a, const HeapEntry& b) const;
    void push(HeapEntry entry);
    HeapEntry pop();
    bool eligible(u32 id) const;

    const std::vector<std::string>* vocabulary_;
    KeyIndex index_;
    std::vector<u64> keys_;
    std::vector<u64> counts_;
    std::vector<std::int64_t> words_;
    std::vector<u64> fingerprints_;
    std::vector<u32> offered_stamp_;
    std::vector<u8> pending_flag_;
    std::vector<u32> pending_;
    std::vector<u32> offered_;  // ids of the last candidates(), in order
    std::vector<HeapEntry> heap_;
    u32 round_ = 0;
};

}  // namespace bpe

#endif
