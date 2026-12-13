#include "shard.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>

namespace bpe {
namespace {
constexpr u32 byte_value_count = 256;
}

bool Shard::is_live(u32 position) const {
    return position != kNone && alive_[position] != 0;
}

bool Shard::pair_is_at(u32 position, u32 left, u32 right) const {
    if (!is_live(position) || token_[position] != left) {
        return false;
    }
    const u32 next_position = next_[position];
    return is_live(next_position) && token_[next_position] == right;
}

u32 Shard::create_pair_state(u64 key) {
    const u32 state_id = static_cast<u32>(pair_states_.size());
    pair_states_.emplace_back();
    pair_states_.back().key = key;
    key_to_state_.insert(key, state_id);
    return state_id;
}

// The cache below is the reference's: while one token is being merged, the
// pair (left, merged) is looked up by `left` alone, and the stamp says whether
// the cached id belongs to this merge. A pair with the new token can only be
// created during that token's merge, so no global lookup is needed.
u32 Shard::get_left_pair_state(u32 left, u32 merged) {
    if (left == merged) {
        if (same_stamp_ != merged) {
            same_stamp_ = merged;
            same_state_ = create_pair_state(pack_pair(merged, merged));
        }
        return same_state_;
    }
    if (left_stamp_[left] != merged) {
        left_stamp_[left] = merged;
        left_state_[left] = create_pair_state(pack_pair(left, merged));
    }
    return left_state_[left];
}

u32 Shard::get_right_pair_state(u32 merged, u32 right) {
    if (right == merged) {
        if (same_stamp_ != merged) {
            same_stamp_ = merged;
            same_state_ = create_pair_state(pack_pair(merged, merged));
        }
        return same_state_;
    }
    if (right_stamp_[right] != merged) {
        right_stamp_[right] = merged;
        right_state_[right] = create_pair_state(pack_pair(merged, right));
    }
    return right_state_[right];
}

u32 Shard::get_word_group(u32 state_id, u32 word) {
    LocalPair& pair = pair_states_[state_id];
    if (pair.last_word == word) {
        return pair.last_group;
    }
    u32 group;
    if (free_head_ != kNone) {
        group = free_head_;
        free_head_ = group_count_[group];
        group_count_[group] = 0;
        group_state_[group] = state_id;
    } else {
        group = static_cast<u32>(group_state_.size());
        group_state_.push_back(state_id);
        group_count_.push_back(0);
    }
    pair.last_word = word;
    pair.last_group = group;
    return group;
}

void Shard::touch(u32 state_id) {
    LocalPair& pair = pair_states_[state_id];
    if (!pair.touched) {
        pair.touched = true;
        touched_.push_back(state_id);
    }
}

// The reference's remove_edge/add_edge, with the count changes recorded as
// deltas instead of applied to a count of its own: the shard only sees its
// share of a pair's occurrences, so it has no meaningful count to keep.
void Shard::remove_edge(u32 start, u64 frequency) {
    const u32 group = edge_group_[start];
    if (group == kNone || group_count_[group] == 0) {
        std::abort();
    }
    const u32 state_id = group_state_[group];
    LocalPair& pair = pair_states_[state_id];
    touch(state_id);
    pair.delta_count -= static_cast<std::int64_t>(frequency);
    if (--group_count_[group] == 0) {
        // The last occurrence of this pair in this word is gone.
        --pair.delta_words;
        if (pair.last_group == group) {
            pair.last_group = kNone;
            pair.last_word = kNone;
        }
        group_count_[group] = free_head_;
        free_head_ = group;
    }
    edge_group_[start] = kNone;
}

void Shard::add_edge(u32 start, u32 state_id, u32 word, u64 frequency) {
    const u32 group = get_word_group(state_id, word);
    LocalPair& pair = pair_states_[state_id];
    touch(state_id);
    if (group_count_[group]++ == 0) {
        // First occurrence of this pair in this word.
        ++pair.delta_words;
    }
    pair.delta_count += static_cast<std::int64_t>(frequency);
    pair.positions.push_back(start);
    edge_group_[start] = group;
}

void Shard::build(const WordTable& words) {
    std::size_t slot_count = 0;
    words.for_each([&](const WordEntry& entry) { slot_count += entry.len + 1; });
    if (words.size() >= kNone || slot_count >= kNone) {
        throw std::length_error("shard has too many byte positions");
    }

    token_count_.assign(byte_value_count, 0);
    word_frequencies_.reserve(words.size());
    token_.reserve(slot_count);
    previous_.reserve(slot_count);
    next_.reserve(slot_count);
    word_of_.reserve(slot_count);
    edge_group_.reserve(slot_count);
    alive_.reserve(slot_count);
    key_to_state_.reset(1u << 16);
    free_head_ = kNone;
    same_stamp_ = kNone;
    same_state_ = kNone;

    std::vector<u32> initial_state(byte_value_count * byte_value_count, kNone);
    words.for_each([&](const WordEntry& entry) {
        const u32 word = static_cast<u32>(word_frequencies_.size());
        const u64 frequency = entry.count;
        word_frequencies_.push_back(frequency);
        const u32 first = static_cast<u32>(token_.size());
        for (u32 index = 0; index < entry.len; ++index) {
            const u32 position = static_cast<u32>(token_.size());
            const u32 value = entry.bytes[index];
            token_.push_back(value);
            previous_.push_back(index == 0 ? kNone : position - 1);
            next_.push_back(position + 1);
            word_of_.push_back(word);
            edge_group_.push_back(kNone);
            alive_.push_back(1);
            token_count_[value] += frequency;
        }
        // Sentinel slot: ends the word, never live.
        const u32 sentinel = static_cast<u32>(token_.size());
        token_.push_back(0);
        previous_.push_back(sentinel - 1);
        next_.push_back(kNone);
        word_of_.push_back(word);
        edge_group_.push_back(kNone);
        alive_.push_back(0);

        for (u32 position = first; position + 1 < sentinel; ++position) {
            const u32 left = token_[position];
            const u32 right = token_[position + 1];
            u32& state_id = initial_state[left * byte_value_count + right];
            if (state_id == kNone) {
                state_id = create_pair_state(pack_pair(left, right));
            }
            add_edge(position, state_id, word, frequency);
        }
    });

    const std::size_t cache_size = byte_value_count + 1024;
    left_stamp_.assign(cache_size, kNone);
    left_state_.assign(cache_size, kNone);
    right_stamp_.assign(cache_size, kNone);
    right_state_.assign(cache_size, kNone);
}

void Shard::ensure_vocabulary(std::size_t vocabulary_size) {
    if (token_count_.size() < vocabulary_size) {
        token_count_.resize(vocabulary_size, 0);
    }
    if (left_stamp_.size() < vocabulary_size) {
        const std::size_t new_size =
            std::max(left_stamp_.size() * 2, vocabulary_size + 1024);
        left_stamp_.resize(new_size, kNone);
        left_state_.resize(new_size, kNone);
        right_stamp_.resize(new_size, kNone);
        right_state_.resize(new_size, kNone);
    }
}

// The reference's merge_selected_pair, applied to this shard's occurrences
// only. The merged token itself was already created by the caller (once,
// globally); a shard in which the pair no longer occurs simply has nothing to
// do.
void Shard::merge(u64 key, u32 merged_token) {
    const u32 selected = key_to_state_.find(key);
    if (selected == KeyIndex::kMissing) {
        return;
    }
    std::vector<u32> positions = std::move(pair_states_[selected].positions);
    const u32 left_token = pair_left(key);
    const u32 right_token = pair_right(key);

    u32 current_word = kNone;
    u64 frequency = 0;
    for (u32 position : positions) {
        if (!pair_is_at(position, left_token, right_token)) {
            continue;  // stale: an earlier merge consumed this occurrence
        }
        const u32 right_position = next_[position];
        const u32 word = word_of_[position];
        if (word != current_word) {
            current_word = word;
            frequency = word_frequencies_[word];
        }
        const u32 left_position = previous_[position];
        const u32 after_position = next_[right_position];

        if (is_live(left_position)) {
            remove_edge(left_position, frequency);
        }
        remove_edge(position, frequency);
        if (is_live(after_position)) {
            remove_edge(right_position, frequency);
        }

        token_count_[left_token] -= frequency;
        token_count_[right_token] -= frequency;
        token_count_[merged_token] += frequency;
        token_[position] = merged_token;
        alive_[right_position] = 0;
        next_[position] = after_position;
        if (after_position != kNone) {
            previous_[after_position] = position;
        }
        previous_[right_position] = kNone;
        next_[right_position] = kNone;
        edge_group_[right_position] = kNone;

        if (is_live(left_position)) {
            const u32 state_id =
                get_left_pair_state(token_[left_position], merged_token);
            add_edge(left_position, state_id, word, frequency);
        }
        if (is_live(after_position)) {
            const u32 state_id =
                get_right_pair_state(merged_token, token_[after_position]);
            add_edge(position, state_id, word, frequency);
        }
    }
}

void Shard::collect_deltas(std::vector<PairDelta>& out) {
    for (u32 state_id : touched_) {
        LocalPair& pair = pair_states_[state_id];
        if (pair.delta_count != 0 || pair.delta_words != 0) {
            out.push_back(PairDelta{pair.key, pair.delta_count, pair.delta_words});
        }
        pair.delta_count = 0;
        pair.delta_words = 0;
        pair.touched = false;
    }
    touched_.clear();
}

}  // namespace bpe
