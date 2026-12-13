#ifndef BPE_COMM_H_
#define BPE_COMM_H_
// Thin MPI layer used by the distributed pipeline.
//
// Every function here is safe to call without MPI: when the program is built
// without BPE_HAVE_MPI, or MPI has not been initialised (the unit tests call
// the pipeline directly), they behave as a single rank, so the callers need no
// #ifdef of their own.
//
// MPI is only ever called from the master thread, outside OpenMP parallel
// regions (the MPI_THREAD_FUNNELED model).

#include "bpe.h"

#include <cstdint>
#include <vector>

namespace bpe {
namespace comm {

using Buffer = std::vector<char>;

// True when MPI is running (initialised and not finalised).
bool active();

int rank();

int size();

// Sets this rank's OpenMP thread count from the BPE_THREADS tuple ("2,4,10":
// entry i belongs to rank i), falling back to OMP_NUM_THREADS / the OpenMP
// default when the tuple is missing or shorter than the number of ranks.
// Returns the thread count now in effect.
int configure_threads();

// Every rank contributes one int and receives everybody's, in rank order.
std::vector<int> allgather_int(int value);

// Rank 0 holds the whole corpus in `input`; afterwards every rank holds its
// share of it in `input`. `weights[r]` is rank r's relative share. Share
// boundaries are moved forward onto whitespace, so no word is split between
// two ranks.
void distribute_input(std::vector<Byte>& input, const std::vector<int>& weights);

// All-to-all personalised exchange: send[d] goes to rank d, and the result's
// element s is what rank s sent here. Sizes are 64-bit (messages are chunked
// below MPI's int count limit). `send` is consumed.
std::vector<Buffer> exchange(std::vector<Buffer>& send);

// Every rank sends the same buffer to every rank; the result's element s is
// rank s's buffer (including this rank's own).
std::vector<Buffer> allgather(const Buffer& mine);

// Element-wise sum of `values` over all ranks, delivered to rank 0 only.
void reduce_sum_to_root(std::vector<std::uint64_t>& values);

}  // namespace comm
}  // namespace bpe

#endif
