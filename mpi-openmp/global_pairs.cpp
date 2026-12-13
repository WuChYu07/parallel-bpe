#include "global_pairs.h"

#include <algorithm>
#include <cstring>
#include <utility>

namespace bpe {
namespace {

// The first eight bytes of left+right as a big-endian integer: comparing two
// fingerprints compares the merged texts' first eight bytes in strcmp order,
// which settles most ties without building the strings (as the reference does).
u64 text_fingerprint(const std::string& left, const std::string& right) {
    u64 fingerprint = 0;
    std::size_t i = 0;
    const std::size_t n = std::min<std::size_t>(left.size(), 8);
    for (; i < n; ++i) {
        fingerprint |= static_cast<u64>(static_cast<u8>(left[i])) << (8 * (7 - i));
    }
    const std::size_t m = std::min<std::size_t>(right.size(), 8 - i);
    for (std::size_t j = 0; j < m; ++j, ++i) {
        fingerprint |= static_cast<u64>(static_cast<u8>(right[j])) << (8 * (7 - i));
    }
    return fingerprint;
}

// strcmp(a1 + a2, b1 + b2) without building either string: the heap compares
// on every sift step, and an allocation per comparison dominated selection.
// Tokens contain no NUL, so this is a plain unsigned-byte lexicographic order in
// which a proper prefix comes first -- exactly strcmp's.
int compare_merged(const std::string& a1, const std::string& a2,
                   const std::string& b1, const std::string& b2) {
    const std::size_t la = a1.size() + a2.size();
    const std::size_t lb = b1.size() + b2.size();
    const std::size_t n = std::min(la, lb);
    for (std::size_t i = 0; i < n; ++i) {
        const u8 ca = static_cast<u8>(i < a1.size() ? a1[i] : a2[i - a1.size()]);
        const u8 cb = static_cast<u8>(i < b1.size() ? b1[i] : b2[i - b1.size()]);
        if (ca != cb) {
            return ca < cb ? -1 : 1;
        }
    }
    return la < lb ? -1 : (la > lb ? 1 : 0);
}

}  // namespace

bool candidate_before(const Candidate& a, const Candidate& b,
                      const std::vector<std::string>& vocabulary) {
    if (a.count != b.count) {
        return a.count > b.count;
    }
    if (a.fingerprint != b.fingerprint) {
        return a.fingerprint < b.fingerprint;
    }
    const int cmp = compare_merged(
        vocabulary[pair_left(a.key)], vocabulary[pair_right(a.key)],
        vocabulary[pair_left(b.key)], vocabulary[pair_right(b.key)]);
    if (cmp != 0) {
        return cmp < 0;
    }
    return a.key < b.key;
}

PairPartition::PairPartition(const std::vector<std::string>* vocabulary)
    : vocabulary_(vocabulary), index_(1u << 16) {}

// The reference's queue_compare: true when `a` should come out after `b`.
bool PairPartition::lower_priority(const HeapEntry& a, const HeapEntry& b) const {
    if (a.count != b.count) {
        return a.count < b.count;
    }
    if (a.fingerprint != b.fingerprint) {
        return a.fingerprint > b.fingerprint;
    }
    const std::vector<std::string>& v = *vocabulary_;
    const u64 ka = keys_[a.id];
    const u64 kb = keys_[b.id];
    const int cmp = compare_merged(v[pair_left(ka)], v[pair_right(ka)],
                                   v[pair_left(kb)], v[pair_right(kb)]);
    if (cmp != 0) {
        return cmp > 0;
    }
    return ka > kb;
}

// 4-ary heap, as in the reference.
void PairPartition::push(HeapEntry entry) {
    heap_.push_back(entry);
    std::size_t i = heap_.size() - 1;
    while (i > 0) {
        const std::size_t p = (i - 1) / 4;
        if (!lower_priority(heap_[p], heap_[i])) {
            break;
        }
        std::swap(heap_[p], heap_[i]);
        i = p;
    }
}

PairPartition::HeapEntry PairPartition::pop() {
    const HeapEntry top = heap_.front();
    heap_.front() = heap_.back();
    heap_.pop_back();
    std::size_t i = 0;
    for (;;) {
        const std::size_t fc = 4 * i + 1;
        if (fc >= heap_.size()) {
            break;
        }
        std::size_t best = fc;
        const std::size_t end = std::min(fc + 4, heap_.size());
        for (std::size_t c = fc + 1; c < end; ++c) {
            if (lower_priority(heap_[best], heap_[c])) {
                best = c;
            }
        }
        if (!lower_priority(heap_[i], heap_[best])) {
            break;
        }
        std::swap(heap_[i], heap_[best]);
        i = best;
    }
    return top;
}

bool PairPartition::eligible(u32 id) const {
    return words_[id] >= 2 && counts_[id] != 0;
}

void PairPartition::apply(const PairDelta* deltas, std::size_t n) {
    // The index is far larger than the caches, so nearly every lookup misses;
    // prefetching a few records ahead overlaps those misses.
    constexpr std::size_t kAhead = 16;
    for (std::size_t k = 0; k < n; ++k) {
        if (k + kAhead < n) {
            index_.prefetch(deltas[k + kAhead].key);
        }
        const PairDelta& d = deltas[k];
        u32 id = index_.find(d.key);
        if (id == KeyIndex::kMissing) {
            id = static_cast<u32>(keys_.size());
            index_.insert(d.key, id);
            keys_.push_back(d.key);
            counts_.push_back(0);
            words_.push_back(0);
            fingerprints_.push_back(text_fingerprint(
                (*vocabulary_)[pair_left(d.key)], (*vocabulary_)[pair_right(d.key)]));
            offered_stamp_.push_back(0);
            pending_flag_.push_back(0);
        }
        counts_[id] += static_cast<u64>(d.count);  // wraps back for negatives
        words_[id] += d.words;
        // A count only grows for a pair that contains this round's new token,
        // so its heap entry (if any) is stale low; queue a fresh one. Shrinking
        // counts need nothing: the heap re-checks entries as it pops them.
        if (d.count > 0 && pending_flag_[id] == 0) {
            pending_flag_[id] = 1;
            pending_.push_back(id);
        }
    }
}

void PairPartition::finish_apply() {
    for (u32 id : pending_) {
        pending_flag_[id] = 0;
        if (eligible(id)) {
            push(HeapEntry{counts_[id], fingerprints_[id], id});
        }
    }
    pending_.clear();
}

// The reference's selection loop, stopped after `budget` pairs: pop, drop
// entries that are no longer eligible, refresh entries whose count changed,
// and never offer a pair twice in one round. Counts only shrink between pushes,
// so an entry whose recorded count is still current is the partition's true
// maximum.
void PairPartition::candidates(std::size_t budget, std::vector<Candidate>& out) {
    out.clear();
    offered_.clear();
    ++round_;
    while (out.size() < budget && !heap_.empty()) {
        const HeapEntry entry = pop();
        if (!eligible(entry.id)) {
            continue;
        }
        if (entry.count != counts_[entry.id]) {
            push(HeapEntry{counts_[entry.id], entry.fingerprint, entry.id});
            continue;
        }
        if (offered_stamp_[entry.id] == round_) {
            continue;
        }
        offered_stamp_[entry.id] = round_;
        offered_.push_back(entry.id);
        out.push_back(Candidate{entry.count, entry.fingerprint, keys_[entry.id]});
    }
}

void PairPartition::restore(std::size_t taken) {
    for (std::size_t i = taken; i < offered_.size(); ++i) {
        const u32 id = offered_[i];
        push(HeapEntry{counts_[id], fingerprints_[id], id});
    }
    offered_.clear();
}

}  // namespace bpe
