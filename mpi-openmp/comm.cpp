#include "comm.h"

#include "absl/log/log.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <string>
#include <utility>
#ifdef BPE_HAVE_MPI
#include <mpi.h>
#endif

namespace bpe {
namespace comm {
namespace {

// MPI counts are ints; anything larger travels as several messages of at most
// this many bytes.
constexpr std::size_t kChunk = std::size_t{1} << 30;

inline bool is_separator(Byte b) {
    return b == 0x20 || b == 0x09 || b == 0x0A || b == 0x0D || b == 0x00;
}

#ifdef BPE_HAVE_MPI
constexpr int kTagData = 101;

// Posts non-blocking sends (or receives) of `bytes` bytes at `data`, split into
// chunks; the matching side must use the same chunking, which it does because
// both sides know the size.
void post_chunks(bool send, char* data, std::size_t bytes, int peer,
                 std::vector<MPI_Request>& requests) {
    for (std::size_t offset = 0; offset < bytes; offset += kChunk) {
        const int count = static_cast<int>(std::min(kChunk, bytes - offset));
        MPI_Request request;
        if (send) {
            MPI_Isend(data + offset, count, MPI_BYTE, peer, kTagData,
                      MPI_COMM_WORLD, &request);
        } else {
            MPI_Irecv(data + offset, count, MPI_BYTE, peer, kTagData,
                      MPI_COMM_WORLD, &request);
        }
        requests.push_back(request);
    }
}

void wait_all(std::vector<MPI_Request>& requests) {
    if (!requests.empty()) {
        MPI_Waitall(static_cast<int>(requests.size()), requests.data(),
                    MPI_STATUSES_IGNORE);
    }
    requests.clear();
}
#endif
}  // namespace

bool active() {
#ifdef BPE_HAVE_MPI
    int initialised = 0;
    int finalised = 0;
    MPI_Initialized(&initialised);
    MPI_Finalized(&finalised);
    return initialised != 0 && finalised == 0;
#else
    return false;
#endif
}

int rank() { return active() ? mpi_rank() : 0; }

int size() { return active() ? mpi_size() : 1; }

int configure_threads() {
    int threads = omp_get_max_threads();
    if (const char* tuple = std::getenv("BPE_THREADS")) {
        // Entry rank() of the comma-separated tuple, if it exists.
        const std::string text(tuple);
        std::size_t start = 0;
        int index = 0;
        const int me = rank();
        while (start <= text.size()) {
            std::size_t end = text.find(',', start);
            if (end == std::string::npos) {
                end = text.size();
            }
            if (index == me) {
                const int value = std::atoi(text.substr(start, end - start).c_str());
                if (value > 0) {
                    threads = value;
                }
                break;
            }
            ++index;
            start = end + 1;
        }
    }
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    return threads;
}

std::vector<int> allgather_int(int value) {
    std::vector<int> all(static_cast<std::size_t>(size()), value);
#ifdef BPE_HAVE_MPI
    if (active()) {
        MPI_Allgather(&value, 1, MPI_INT, all.data(), 1, MPI_INT,
                      MPI_COMM_WORLD);
    }
#endif
    return all;
}

void distribute_input(std::vector<Byte>& input, const std::vector<int>& weights) {
#ifdef BPE_HAVE_MPI
    if (!active() || size() == 1) {
        return;
    }
    const int ranks = size();
    const int me = rank();
    // Rank 0 cuts the corpus: rank r's share starts at the ideal byte offset
    // for its weight, moved forward to the next whitespace byte. The whitespace
    // byte itself starts the next share, so every word lies in one share.
    std::vector<std::uint64_t> bounds(static_cast<std::size_t>(ranks) + 1, 0);
    if (me == 0) {
        const std::uint64_t n = input.size();
        std::uint64_t total = 0;
        for (int w : weights) {
            total += static_cast<std::uint64_t>(w);
        }
        std::uint64_t prefix = 0;
        bounds[0] = 0;
        // count ranks start from
        for (int r = 1; r < ranks; ++r) {
            prefix += static_cast<std::uint64_t>(weights[r - 1]);
            std::uint64_t b = static_cast<std::uint64_t>(
                static_cast<unsigned __int128>(n) * prefix / total); // ideal byte offset for rank r's share
            b = std::max(b, bounds[r - 1]);
            while (b < n && !is_separator(input[b])) {
                ++b;
            }
            bounds[r] = b;
        }
        bounds[ranks] = n;
    }
    
    // broadcast the bounds to all ranks, so they know their share's start and end.
    MPI_Bcast(bounds.data(), ranks + 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);


    // Each rank posts non-blocking receives of its share, and rank 0 posts
    std::vector<MPI_Request> requests;
    if (me == 0) {
        for (int r = 1; r < ranks; ++r) {
            post_chunks(true, reinterpret_cast<char*>(input.data() + bounds[r]),
                        bounds[r + 1] - bounds[r], r, requests);
        }
        wait_all(requests);
        // Rank 0's own share is the prefix; shrinking keeps the allocation, so
        // no copy is made.
        input.resize(bounds[1]);
    } else {
        input.assign(bounds[me + 1] - bounds[me], 0);
        post_chunks(false, reinterpret_cast<char*>(input.data()), input.size(),
                    0, requests);
        wait_all(requests);
    }
#else
    (void)input;
    (void)weights;
#endif
}

std::vector<Buffer> exchange(std::vector<Buffer>& send) {
    const int ranks = size();
    std::vector<Buffer> received(static_cast<std::size_t>(ranks));
    const int me = rank();
    received[me] = std::move(send[me]);
#ifdef BPE_HAVE_MPI
    if (active() && ranks > 1) {
        std::vector<std::uint64_t> send_sizes(ranks);
        std::vector<std::uint64_t> recv_sizes(ranks);
        for (int r = 0; r < ranks; ++r) {
            send_sizes[r] = r == me ? 0 : send[r].size();
        }
        MPI_Alltoall(send_sizes.data(), 1, MPI_UINT64_T, recv_sizes.data(), 1,
                     MPI_UINT64_T, MPI_COMM_WORLD);
        std::vector<MPI_Request> requests;
        for (int r = 0; r < ranks; ++r) {
            if (r != me) {
                received[r].resize(recv_sizes[r]);
                post_chunks(false, received[r].data(), recv_sizes[r], r, requests);
            }
        }
        for (int r = 0; r < ranks; ++r) {
            if (r != me) {
                post_chunks(true, send[r].data(), send[r].size(), r, requests);
            }
        }
        wait_all(requests);
    }
#endif
    send.clear();
    return received;
}

std::vector<Buffer> allgather(const Buffer& mine) {
    const int ranks = size();
    std::vector<Buffer> received(static_cast<std::size_t>(ranks));
    const int me = rank();
    received[me] = mine;
#ifdef BPE_HAVE_MPI
    if (active() && ranks > 1) {
        const std::uint64_t my_size = mine.size();
        std::vector<std::uint64_t> sizes(ranks);
        MPI_Allgather(&my_size, 1, MPI_UINT64_T, sizes.data(), 1, MPI_UINT64_T,
                      MPI_COMM_WORLD);
        std::vector<MPI_Request> requests;
        for (int r = 0; r < ranks; ++r) {
            if (r != me) {
                received[r].resize(sizes[r]);
                post_chunks(false, received[r].data(), sizes[r], r, requests);
            }
        }
        char* data = const_cast<char*>(mine.data());
        for (int r = 0; r < ranks; ++r) {
            if (r != me) {
                post_chunks(true, data, mine.size(), r, requests);
            }
        }
        wait_all(requests);
    }
#endif
    return received;
}

void reduce_sum_to_root(std::vector<std::uint64_t>& values) {
#ifdef BPE_HAVE_MPI
    if (active() && size() > 1) {
        for (std::size_t offset = 0; offset < values.size(); offset += kChunk / 8) {
            const int count =
                static_cast<int>(std::min(kChunk / 8, values.size() - offset));
            if (rank() == 0) {
                MPI_Reduce(MPI_IN_PLACE, values.data() + offset, count,
                           MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
            } else {
                MPI_Reduce(values.data() + offset, nullptr, count, MPI_UINT64_T,
                           MPI_SUM, 0, MPI_COMM_WORLD);
            }
        }
    }
#else
    (void)values;
#endif
}

}  // namespace comm
}  // namespace bpe
