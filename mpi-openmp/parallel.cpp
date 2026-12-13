#include "bpe.h"
#include "absl/log/log.h"
#include "comm.h"
#include "global_pairs.h"
#include "shard.h"
#include "word_table.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>
#include <omp.h>
#include <string>
#include <utility>
#include <vector>

// Distributed pipeline (MPI ranks x OpenMP threads).
//
// Work is divided into shards: one per OpenMP thread of every rank, so the
// tuple {2,4,10} gives 16 shards, two of them on rank 0. Every byte of the
// corpus and every distinct word is assigned to a shard, which balances the
// work per thread whatever the tuple.
//
//   1. Rank 0's corpus is cut into one share per rank, sized by the rank's
//      thread count, and sent over MPI (comm::distribute_input).
//   2. Each thread counts the words of its slice of its rank's share. Each
//      word's hash names its owning shard; the counts are exchanged so that
//      every distinct word, with its corpus-wide count, ends in exactly one
//      shard (comm::exchange).
//   3. Task 2 rounds. Every shard also owns a partition of the pairs (by key
//      hash) holding their corpus-wide counts (PairPartition). Each round, the
//      partitions offer their best pairs, the offers are allgathered and
//      merged identically on every rank into the round's 256, every shard
//      merges those in its own words (Shard), and the count changes are routed
//      to the owning partitions (comm::exchange).
//   4. The shards' token counts are summed onto rank 0, which writes the output.
//
// Without MPI (the bin/bpe_seq build, or MPI not initialised, as in the unit
// tests) the two entries run the sequential reference instead.
namespace bpe {
namespace {

using Clock = std::chrono::steady_clock;

std::int64_t elapsed_ms(const Clock::time_point& start,
                        const Clock::time_point& end) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(end - start)
        .count();
}

double seconds(const Clock::duration& d) {
    return std::chrono::duration<double>(d).count();
}

inline bool is_separator(Byte b) {
    return b == 0x20 || b == 0x09 || b == 0x0A || b == 0x0D || b == 0x00;
}

inline std::uint64_t hasless_any(std::uint64_t x, unsigned limit) {
    const std::uint64_t ones = ~0ULL / 255;
    return (x - ones * limit) & ~x & (ones * 128);
}

// Each round merges this many pairs, chosen together (the specification's
// rule; src/task2.cpp's kMergeBudget).
constexpr std::size_t kMergeBudget = 256;

// A word's record in the Task 1 exchange: hash, count, length, then the bytes.
constexpr std::size_t kRecordHeader = 8 + 8 + 4;

// What Task 1 hands to Task 2.
struct Distributed {
    int threads = 1;                 // OpenMP threads (= shards) of this rank
    std::vector<int> rank_threads;   // every rank's thread count
    std::vector<u32> shard_base;     // rank r's shards: [base[r], base[r + 1])
    std::vector<Shard> shards;       // this rank's shards
};

std::unique_ptr<Distributed> g_distributed;

// Shard g (0 <= g < total) of a word with this hash: the hash's position in
// [0, 2^64) scaled to [0, total), so every shard gets an equal share of words.
inline u32 shard_of(u64 hash, u32 total) {
    return static_cast<u32>((static_cast<unsigned __int128>(hash) * total) >> 64);
}

// Counts the words in data[lo, hi) into `table`. Same splitting rule as
// split_words (corpus.cpp), but the words are hashed and counted as they are
// found instead of being collected first.
void count_words(const Byte* data, std::size_t lo, std::size_t hi,
                 WordTable& table) {
    std::size_t i = lo;
    while (i < hi) {
        while (i < hi && is_separator(data[i])) { // skip whitespace
            ++i;
        }
        if (i == hi) { // no more words
            break;
        }
        const std::size_t start = i;
        // Skip ordinary bytes eight at a time; a hit only means "maybe
        // whitespace" and the exact test below decides.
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
        const u32 len = static_cast<u32>(i - start);
        table.add(hash_word(data + start, len), data + start, len, 1);
    }
}

void distributed_task1(std::vector<Byte>& input) {
    const Clock::time_point t0 = Clock::now();

    g_distributed = std::make_unique<Distributed>();
    Distributed& d = *g_distributed;
    const int me = comm::rank(); // get my rank
    const int ranks = comm::size(); // get total ranks

    d.threads = comm::configure_threads(); // get my OpenMP threads and set them for #pragma omp parallel
    d.rank_threads = comm::allgather_int(d.threads); // let every rank know every rank's thread count
    const int threads = d.threads;

    // Shards [shard_base[r], shard_base[r + 1]) belong to rank r.
    d.shard_base.assign(static_cast<std::size_t>(ranks) + 1, 0); // shard_base = [0, 0, 0, 0]
    for (int r = 0; r < ranks; ++r) {
        d.shard_base[r + 1] = d.shard_base[r] + static_cast<u32>(d.rank_threads[r]);
    } // for shard_base = [0, 2, 6, 16]
    const std::vector<u32>& shard_base = d.shard_base;
    const u32 total_shards = shard_base[ranks];

    std::vector<int> rank_of_shard(total_shards);
    for (int r = 0; r < ranks; ++r) {
        for (u32 g = shard_base[r]; g < shard_base[r + 1]; ++g) {
            rank_of_shard[g] = r;
        } // for
    } // for rank_of_shard = [0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]

    LOG(INFO) << "[rank " << me << "] " << threads << " OpenMP threads; "
              << total_shards << " shards over " << ranks << " ranks";

    // ---- 1. distribute the corpus ------------------------------------------
    // distribute the corpus to all ranks, so every rank has its share of the corpus
    comm::distribute_input(input, d.rank_threads); 
    const Clock::time_point t1 = Clock::now();
    LOG(INFO) << "[rank " << me << "] share: " << input.size() << " bytes ("
              << elapsed_ms(t0, t1) << " ms to distribute)";

    // ---- 2a. count words: one table per thread over its slice ---------------
    const Byte* data = input.data();
    const std::size_t n = input.size();
    std::vector<std::size_t> bounds(static_cast<std::size_t>(threads) + 1, n);
    bounds[0] = 0;
    // find the start of each thread's slice, so that no word is split across threads
    for (int t = 1; t < threads; ++t) {
        std::size_t b = std::max(bounds[t - 1], n / threads * t);
        while (b < n && !is_separator(data[b])) {
            ++b;
        } // while
        bounds[t] = b;
    } // for

    std::vector<WordTable> tables(threads, WordTable(0)); // each thread has its own WordTable to count words in its slice
    std::vector<std::uint64_t> sizes(static_cast<std::size_t>(threads) * total_shards, 0); // a table to hold the sizes of the data each thread will send to each shard

    #pragma omp parallel num_threads(threads)
    {
        const int t = omp_get_thread_num(); // get the thread number
        WordTable& table = tables[t];
        table.reset((bounds[t + 1] - bounds[t]) / 64);

        // count the words in this thread's slice and fill the table with their counts
        count_words(data, bounds[t], bounds[t + 1], table);

        // Bytes this thread will send to each shard.
        std::uint64_t* my_sizes = sizes.data() + static_cast<std::size_t>(t) * total_shards;
        table.for_each([&](const WordEntry& e) {
            my_sizes[shard_of(e.hash, total_shards)] += kRecordHeader + e.len;
        }); 
        // fill the size into the sizes table for each shard( number of thread * total_shards)
        // after this we get a table including word destination shard and the size of the data to be sent to that shard
    }
    
    const Clock::time_point t2 = Clock::now();
    std::size_t local_distinct = 0;
    for (const WordTable& table : tables) {
        local_distinct += table.size();
    } // for
    LOG(INFO) << "[rank " << me << "] word count: " << elapsed_ms(t1, t2)
              << " ms; " << local_distinct << " per-thread distinct words";

    // ---- 2b. pack the counts by owning shard --------------------------------
    // Buffer for rank r: a header of rank r's per-shard segment lengths, then
    // one segment per shard of rank r. Within a segment, thread 0's records
    // come first, then thread 1's, ...; every thread knows where its records
    // go, so all threads write at once.
    std::vector<comm::Buffer> send(static_cast<std::size_t>(ranks));
    std::vector<std::uint64_t> cursor(sizes.size(), 0); // the start of a shard
    for (int r = 0; r < ranks; ++r) { // r is a receiver rank, g is a shard of that rank
        const u32 shards_r = shard_base[r + 1] - shard_base[r]; // number of shard in a rank
        std::uint64_t offset = 8ull * shards_r;
        std::vector<std::uint64_t> segment(shards_r, 0);
        for (u32 g = shard_base[r]; g < shard_base[r + 1]; ++g) { // the shard of each rank( receiver )
            for (int t = 0; t < threads; ++t) { // the thread of each rank( sender )
                cursor[static_cast<std::size_t>(t) * total_shards + g] = offset;
                const std::uint64_t bytes =
                    sizes[static_cast<std::size_t>(t) * total_shards + g];
                offset += bytes;
                segment[g - shard_base[r]] += bytes; // the size of the data to be sent to each shard
            }
        }
        send[r].resize(offset);
        std::memcpy(send[r].data(), segment.data(), 8ull * shards_r);
    }
    #pragma omp parallel num_threads(threads)
    {
        const int t = omp_get_thread_num();
        std::uint64_t* my_cursor = cursor.data() + static_cast<std::size_t>(t) * total_shards;
        tables[t].for_each([&](const WordEntry& e) {
            const u32 g = shard_of(e.hash, total_shards); // send to which shard
            char* out = send[rank_of_shard[g]].data() + my_cursor[g]; // the start of the shard, rank_of_shard[g] -> the rank of the shard, my_cursor[g] -> the start of the shard
            std::memcpy(out, &e.hash, 8);
            std::memcpy(out + 8, &e.count, 8);
            std::memcpy(out + 16, &e.len, 4);
            std::memcpy(out + kRecordHeader, e.bytes, e.len);
            my_cursor[g] += kRecordHeader + e.len;
        });
        tables[t].release();
    }
    std::vector<Byte>().swap(input);  // the records hold every word's bytes now

    // ---- 2c. exchange: every word reaches its owning shard -------------------
    const Clock::time_point t3 = Clock::now();
    std::vector<comm::Buffer> received = comm::exchange(send);
    const Clock::time_point t4 = Clock::now();
    std::uint64_t received_bytes = 0;
    for (const comm::Buffer& b : received) {
        received_bytes += b.size();
    }
    LOG(INFO) << "[rank " << me << "] pack: " << elapsed_ms(t2, t3)
              << " ms; exchange: " << elapsed_ms(t3, t4) << " ms ("
              << received_bytes << " bytes received)";

    // ---- 2d. each thread merges its shard's records and builds the shard ----
    d.shards.resize(threads);
    std::vector<std::size_t> shard_words(threads, 0);
    #pragma omp parallel num_threads(threads)
    {
        const int j = omp_get_thread_num();
        std::uint64_t segment_bytes = 0;
        for (const comm::Buffer& b : received) {
            std::uint64_t len;
            std::memcpy(&len, b.data() + 8ull * j, 8);
            segment_bytes += len;
        }
        WordTable table(segment_bytes / 24);
        for (const comm::Buffer& b : received) {
            std::uint64_t start = 8ull * threads;
            for (int k = 0; k < j; ++k) {
                std::uint64_t len;
                std::memcpy(&len, b.data() + 8ull * k, 8);
                start += len;
            }
            std::uint64_t len;
            std::memcpy(&len, b.data() + 8ull * j, 8);
            const char* p = b.data() + start;
            const char* const end = p + len;
            while (p < end) {
                u64 hash;
                u64 count;
                u32 word_len;
                std::memcpy(&hash, p, 8);
                std::memcpy(&count, p + 8, 8);
                std::memcpy(&word_len, p + 16, 4);
                table.add(hash, reinterpret_cast<const u8*>(p + kRecordHeader),
                          word_len, count);
                p += kRecordHeader + word_len;
            }
        }
        shard_words[j] = table.size();
        d.shards[j].build(table);
    }
    std::vector<comm::Buffer>().swap(received);
    const Clock::time_point t5 = Clock::now();
    std::size_t owned = 0;
    for (std::size_t w : shard_words) {
        owned += w;
    }
    LOG(INFO) << "[rank " << me << "] shard build: " << elapsed_ms(t4, t5)
              << " ms; owns " << owned << " distinct words";
}

void distributed_task2(Results& results) {
    Distributed& d = *g_distributed;
    const int me = comm::rank();
    const int ranks = comm::size();
    const int threads = d.threads;
    const std::vector<u32>& shard_base = d.shard_base;
    const u32 total_shards = shard_base[ranks];
    const u32 my_base = shard_base[me];
    std::vector<Shard>& shards = d.shards;

    // Token ids: 1..255 are the bytes; merged tokens follow in creation order.
    // Every rank appends the same tokens in the same order, so ids agree
    // everywhere without being communicated.
    std::vector<std::string> vocabulary(256);
    for (int value = 1; value < 256; ++value) {
        vocabulary[value].assign(1, static_cast<char>(value));
    }
    // Thread l of this rank owns the pairs of shard my_base + l.
    std::vector<PairPartition> partitions(threads, PairPartition(&vocabulary));

    Clock::duration t_offer{}, t_choose{}, t_merge{}, t_route{}, t_exchange{},
        t_apply{};
    std::uint64_t routed_deltas = 0;
    // buckets[j][g]: deltas from shard j for pairs owned by global shard g.
    std::vector<std::vector<std::vector<PairDelta>>> buckets(
        threads, std::vector<std::vector<PairDelta>>(total_shards));
    std::vector<std::vector<PairDelta>> scratch(threads);

    // Sends every shard's count changes to the owners of the pairs and applies
    // them there. The layout mirrors Task 1's word exchange: the buffer for
    // rank r starts with the record count for each of r's shards, followed by
    // one segment per shard of r.
    auto route_and_apply = [&]() {
        const Clock::time_point a = Clock::now();
        #pragma omp parallel num_threads(threads)
        {
            const int j = omp_get_thread_num();
            scratch[j].clear();
            shards[j].collect_deltas(scratch[j]);
            for (std::vector<PairDelta>& bucket : buckets[j]) {
                bucket.clear();
            }
            for (const PairDelta& delta : scratch[j]) {
                buckets[j][shard_of(mix64(delta.key), total_shards)].push_back(delta);
            }
        }
        // offsets[j][g]: where shard j's bucket g goes in the buffer of g's rank.
        std::vector<comm::Buffer> send(static_cast<std::size_t>(ranks));
        std::vector<std::uint64_t> offsets(static_cast<std::size_t>(threads) * total_shards);
        for (int r = 0; r < ranks; ++r) {
            const u32 shards_r = shard_base[r + 1] - shard_base[r];
            std::vector<std::uint64_t> records(shards_r, 0);
            std::uint64_t offset = 8ull * shards_r;
            for (u32 g = shard_base[r]; g < shard_base[r + 1]; ++g) {
                for (int j = 0; j < threads; ++j) {
                    offsets[static_cast<std::size_t>(j) * total_shards + g] = offset;
                    const std::size_t n = buckets[j][g].size();
                    offset += n * sizeof(PairDelta);
                    records[g - shard_base[r]] += n;
                    routed_deltas += n;
                }
            }
            send[r].resize(offset);
            std::memcpy(send[r].data(), records.data(), 8ull * shards_r);
        }

        #pragma omp parallel num_threads(threads)
        {
            const int j = omp_get_thread_num();
            for (u32 g = 0; g < total_shards; ++g) {
                const std::vector<PairDelta>& bucket = buckets[j][g];
                if (!bucket.empty()) {
                    int r = 0;
                    while (shard_base[r + 1] <= g) {
                        ++r;
                    }
                    std::memcpy(send[r].data() +
                                    offsets[static_cast<std::size_t>(j) * total_shards + g],
                                bucket.data(), bucket.size() * sizeof(PairDelta));
                }
            }
        }
        const Clock::time_point b = Clock::now();
        const std::vector<comm::Buffer> received = comm::exchange(send);
        const Clock::time_point c = Clock::now();

        #pragma omp parallel num_threads(threads)
        {
            const int l = omp_get_thread_num();
            for (const comm::Buffer& buffer : received) {
                std::uint64_t start = 8ull * threads;
                for (int k = 0; k < l; ++k) {
                    std::uint64_t n;
                    std::memcpy(&n, buffer.data() + 8ull * k, 8);
                    start += n * sizeof(PairDelta);
                }
                std::uint64_t n;
                std::memcpy(&n, buffer.data() + 8ull * l, 8);
                partitions[l].apply(
                    reinterpret_cast<const PairDelta*>(buffer.data() + start), n);
            }
            partitions[l].finish_apply();
        }
        const Clock::time_point e = Clock::now();
        t_route += b - a;
        t_exchange += c - b;
        t_apply += e - c;
    };

    // Picks the round's pairs: every partition offers its best kMergeBudget,
    // the offers are allgathered, and every rank merges the (already sorted)
    // lists the same way. Each partition then takes back what was not chosen;
    // what a partition loses is always a prefix of its list.
    std::vector<std::vector<Candidate>> offers(threads);
    std::vector<std::size_t> taken(total_shards);
    auto choose = [&](std::vector<u64>& batch) {
        const Clock::time_point a = Clock::now();
        #pragma omp parallel num_threads(threads)
        {
            const int l = omp_get_thread_num();
            partitions[l].candidates(kMergeBudget, offers[l]);
        }
        const Clock::time_point b = Clock::now();
        std::size_t offered = 0;
        for (const std::vector<Candidate>& v : offers) {
            offered += v.size();
        }
        comm::Buffer mine(8ull * threads + offered * sizeof(Candidate));
        std::size_t offset = 8ull * threads;
        for (int l = 0; l < threads; ++l) {
            const std::uint64_t n = offers[l].size();
            std::memcpy(mine.data() + 8ull * l, &n, 8);
            std::memcpy(mine.data() + offset, offers[l].data(), n * sizeof(Candidate));
            offset += n * sizeof(Candidate);
        }
        const std::vector<comm::Buffer> all = comm::allgather(mine);

        // lists[g]: shard g's offers, best first.
        std::vector<const Candidate*> lists(total_shards);
        std::vector<std::size_t> sizes(total_shards);
        for (int r = 0; r < ranks; ++r) {
            const u32 shards_r = shard_base[r + 1] - shard_base[r];
            std::size_t at = 8ull * shards_r;
            for (u32 l = 0; l < shards_r; ++l) {
                std::uint64_t n;
                std::memcpy(&n, all[r].data() + 8ull * l, 8);
                lists[shard_base[r] + l] =
                    reinterpret_cast<const Candidate*>(all[r].data() + at);
                sizes[shard_base[r] + l] = n;
                at += n * sizeof(Candidate);
            }
        }
        // k-way merge on the lists' heads.
        std::fill(taken.begin(), taken.end(), 0);
        auto after = [&](u32 x, u32 y) {
            return candidate_before(lists[y][taken[y]], lists[x][taken[x]], vocabulary);
        };
        std::vector<u32> heads;
        for (u32 g = 0; g < total_shards; ++g) {
            if (sizes[g] != 0) {
                heads.push_back(g);
            }
        }
        std::make_heap(heads.begin(), heads.end(), after);
        batch.clear();
        while (batch.size() < kMergeBudget && !heads.empty()) {
            std::pop_heap(heads.begin(), heads.end(), after);
            const u32 g = heads.back();
            batch.push_back(lists[g][taken[g]].key);
            if (++taken[g] < sizes[g]) {
                std::push_heap(heads.begin(), heads.end(), after);
            } else {
                heads.pop_back();
            }
        }

        #pragma omp parallel num_threads(threads)
        {
            const int l = omp_get_thread_num();
            partitions[l].restore(taken[my_base + l]);
        }
        t_offer += b - a;
        t_choose += Clock::now() - b;
    };

    const Clock::time_point start = Clock::now();
    route_and_apply();  // the initial pair counts are the first deltas
    const Clock::time_point initialised = Clock::now();

    std::vector<u64> batch;
    std::size_t rounds = 0;
    for (;;) {
        choose(batch);
        if (batch.empty()) {
            break;
        }
        ++rounds;
        const Clock::time_point a = Clock::now();
        // Create the round's tokens first (once, in list order -- also for a
        // pair whose occurrences an earlier pair of the round consumed), so
        // the shards only read the vocabulary while they merge.
        const u32 first_token = static_cast<u32>(vocabulary.size());
        for (u64 key : batch) {
            vocabulary.push_back(vocabulary[pair_left(key)] +
                                 vocabulary[pair_right(key)]);
        }
        #pragma omp parallel num_threads(threads)
        {
            const int j = omp_get_thread_num();
            shards[j].ensure_vocabulary(vocabulary.size());
            for (std::size_t i = 0; i < batch.size(); ++i) {
                shards[j].merge(batch[i], first_token + static_cast<u32>(i));
            }
        }
        t_merge += Clock::now() - a;
        route_and_apply();
    }
    const Clock::time_point merged = Clock::now();

    // ---- 4. token counts onto rank 0 -----------------------------------------
    std::vector<u64> token_count(vocabulary.size(), 0);
    for (const Shard& shard : shards) {
        const std::vector<u64>& counts = shard.token_count();
        for (std::size_t id = 0; id < counts.size(); ++id) {
            token_count[id] += counts[id];
        }
    }
    comm::reduce_sum_to_root(token_count);
    results.tokens.clear();
    if (me == 0) {
        // The reference's finalize_results.
        std::vector<u32> live;
        for (u32 id = 1; id < token_count.size(); ++id) {
            if (token_count[id] != 0) {
                live.push_back(id);
            }
        }
        std::sort(live.begin(), live.end(), [&](u32 a, u32 b) {
            if (token_count[a] != token_count[b]) {
                return token_count[a] > token_count[b];
            }
            return std::strcmp(vocabulary[a].c_str(), vocabulary[b].c_str()) < 0;
        });
        results.tokens.reserve(live.size());
        for (u32 id : live) {
            const std::string& text = vocabulary[id];
            results.tokens.push_back(
                TokenCount{std::vector<Byte>(text.begin(), text.end()),
                           static_cast<std::size_t>(token_count[id])});
        }
    }
    const Clock::time_point done = Clock::now();
    std::size_t owned_pairs = 0;
    for (const PairPartition& p : partitions) {
        owned_pairs += p.pair_count();
    }
    LOG(INFO) << "[rank " << me << "] task2: " << rounds << " rounds, "
              << vocabulary.size() - 256 << " merges, " << owned_pairs
              << " pairs owned here, " << routed_deltas << " deltas routed";
    LOG(INFO) << "[rank " << me << "] task2 breakdown (s): initial sync "
              << seconds(initialised - start) << ", offer " << seconds(t_offer)
              << ", choose " << seconds(t_choose) << ", merge "
              << seconds(t_merge) << ", route " << seconds(t_route)
              << ", exchange " << seconds(t_exchange) << ", apply "
              << seconds(t_apply) << ", finalize " << seconds(done - merged);
    g_distributed.reset();
}

}  // namespace

// Project 2: word counting and character splitting over every rank, combined
// into the global result.
void parallel_task1(std::vector<Byte>& input, Results& results) {
    if (comm::active()) { // check if MPI is active
        distributed_task1(input);
        return;
    } // if
    const Clock::time_point t0 = Clock::now();
    const std::vector<Word> words = split_words(input);
    const Clock::time_point t1 = Clock::now();
    LOG(INFO) << "split words: " << elapsed_ms(t0, t1) << " ms";
    task1(words, results);
}
// Project 2, Task 2: every round the ranks agree on the same 256 most frequent
// eligible pairs, counted over ALL ranks, and each rank then merges its own
// occurrences of those 256 before the next round selects again.
// The 256 are a snapshot, chosen before any of them is merged -- not the single
// best pair merged one at a time, which is the sequential rule src/task2.cpp
// provides.
void parallel_task2(const std::vector<CharSplit>& splits, Results& results) {
    if (comm::active() && g_distributed) {
        distributed_task2(results);
        return;
    }
    task2(splits, results);
}

}
