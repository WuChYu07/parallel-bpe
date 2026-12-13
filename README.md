# Parallel Byte-Pair Encoding

Byte-pair encoding (BPE) is the tokenisation step used by many language models: it repeatedly finds the most frequent pair of adjacent symbols and merges it into a new token. This C++ code runs that process in parallel on multi-gigabyte text.

| Folder | What it does |
|---|---|
| `openmp/` | Counts words and performs merges with OpenMP threads on one machine |
| `mpi-openmp/` | Splits the text across MPI processes, each with its own threads, and merges pair counts between them every round |

The repository contains the parallel layer only, so it does not build on its own. The parallel output was required to match a single-threaded run byte for byte.

## What I learned
- Race conditions, barriers and reductions in OpenMP.
- Partitioning data so threads do not need locks, and how communication and synchronisation limit speed-up.
- Thread binding and NUMA effects on timing stability.

## Use of AI
Claude Code helped with this work. In the OpenMP version I wrote the first implementations and it reviewed them and pointed out bugs. In the MPI version it proposed and implemented the distributed design and the data structures; I reviewed the code, asked it to explain each part, and decided which changes to keep.
