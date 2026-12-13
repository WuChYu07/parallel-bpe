# Parallel Byte-Pair Encoding

Byte-pair encoding, the tokenisation step used by many language models, on multi-gigabyte text in C++.

This repository holds the parallel parts I submitted for university coursework. The surrounding framework (input handling, sequential reference, build files and tests) was provided by the course and is not included, so the code here does not build on its own.

| Folder | What it does |
|---|---|
| `openmp/` | Shared-memory version for one node |
| `mpi-openmp/` | Hybrid MPI processes and OpenMP threads, with uneven thread counts per process |

The parallel output had to match the sequential reference byte for byte.

## What I learned
- Race conditions, barriers and reductions in OpenMP.
- Partitioning data so threads do not need locks, and how communication and synchronisation limit speed-up.
- Thread binding and NUMA effects on timing stability.

## Use of AI
Claude Code helped with this work. In the OpenMP project I wrote the first versions and it reviewed them and pointed out bugs. In the MPI project it proposed and implemented the distributed design and the data structures; I reviewed the code, asked it to explain each part, and decided which changes to keep.
