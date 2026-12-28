# VectorForge — Approximate nearest-neighbor search in C++20

**A tiny vector-index engineering workbench, not a toy similarity script.** Build an inverted-file (IVF) index, compare it with an independent exact reference, tune search width, filter by metadata, and reload a versioned binary snapshot. Explore recall-versus-cost on reproducible synthetic embeddings, including a challenging overlapping-cluster stress case.

VectorForge is an **AI-assisted educational portfolio prototype**. Its data and evaluation are synthetic; it is not a managed vector database, deployed RAG service, production performance claim, or a trained embedding model. No accounts, API keys, network calls or personal records are needed.

## Try it in 2 minutes

Requires a C++20 compiler (GCC or Clang), make, and Python 3 for CLI tests / HTML report. On macOS, install the system developer command-line tools if you do not already have a compiler.

```bash
make
make test
make demo
```

Open `examples/benchmark_report.html` in any modern browser, including Safari on Mac. The report is self-contained and works offline. Choose cosine vs L2, metadata filtering, or overlapping clusters, then move the probe slider and see recall, candidate counts, median/p95 query times. It replays **actual benchmark data**, not live measurement. The repository includes the saved report, so no compilation is needed just to explore it.

### Create, inspect and query an index

```bash
./build/vectorforge build --rows 3000 --dims 16 --centroids 24 \
  --clusters 12 --metric cosine --seed 42 --out build/sample.vfi
./build/vectorforge inspect --index build/sample.vfi

# Search for an indexed vector (self-match demonstration)
./build/vectorforge query --index build/sample.vfi --row 31 --k 5 --probe 4

# Filter on tag 2; only scored matches will carry that tag
./build/vectorforge query --index build/sample.vfi --row 31 --k 5 --probe 4 --tag 2

# Independent exact scan for a comparison
./build/vectorforge query --index build/sample.vfi --row 31 --k 5 --exact --tag 2

# Use a 16-dimensional query vector of your own (no file ingestion/network)
./build/vectorforge query --index build/sample.vfi --vector 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 --k 5 --probe 4
```

The commands write structured JSON to stdout; errors go to stderr with a non-zero exit status. Metadata tags are deterministic synthetic categories 0–5. The `--row` query is purely a demo and may retrieve itself; benchmark queries are separately generated and never selected from indexed rows. In a real integration, a trusted embedding service would create compatible vectors and attach document IDs to row metadata; this project intentionally does not include that service.

## Architecture

```text
 synthetic latent clusters -> vector matrix + numeric tags
           |
      bounded seeded subset
           |
   farthest-first initialization
           |
     Lloyd centroid updates
           |
       assign vectors
           v
 contiguous vectors / tags | centroids | posting lists
           ^
           |
 query vector -> score centroids -> choose nprobe lists
           -> visit candidate IDs -> optional tag predicate
           -> exact per-vector distance -> bounded top-k max heap
           -> sorted result JSON + visited/scored counts

 exact mode -> scan all row IDs -> same predicate / metric / heap
 snapshot  -> versioned little-endian binary + FNV-1a corruption check
```

### Algorithms

- **Distances**: squared Euclidean distance (L2) and cosine distance `1 - dot(unit(a), unit(b))`. Cosine normalizes data, centroids, and queries; invalid or zero-norm vectors fail explicitly. Double accumulation reduces error; original values are stored as floats. Score ties use ascending row ID.
- **Training**: initialize centroids with seeded farthest-first selection on a bounded shuffled subset, repeat Lloyd assignment/mean updates, and assign all rows to their nearest final centroid. For cosine we normalize means (spherical-style updates). Empty clusters are reseeded from the sampled rows.
- **Index**: keeps contiguous vector storage plus inverted posting lists mapping centroid IDs to row IDs. Tag-equality filtering is applied before dot product / L2 evaluation; it does not avoid visiting IDs.
- **Retrieval**: partial-sort coarse centers by distance, select `nprobe`, then score every eligible row inside visited lists exactly. A max heap of size k keeps the best neighbors, using deterministic ID tie-breaking. Approximation comes solely from skipped lists; probing all lists returns the exact set.
- **Baseline**: scan every row without centroid routing. Python CLI tests and an independent brute-force C++ reference check exact and all-probe results.
- **Persistence**: explicit little-endian snapshot version, metric, matrix dimensions, tags, centroids, assignments, checksum. Loading bounds file size, dimensions, row counts and payload lengths, checks checksum, validates finite values, cosine unit lengths and assignment ranges, then reconstructs posting lists. FNV-1a is for accidental corruption, **not authenticity**. Load only trusted local snapshots.

### Complexity

Let N be indexed rows, D dimensions, C centroids, S training rows, I Lloyd rounds, P probed lists, M visited candidates, F scored candidates and k requested neighbors.

| Stage | Time | Memory notes |
|---|---|---|
| Initialization + centroid training | O((I+1) S C D) | O(ND + CD + S) |
| Full assignment | O(NCD) | O(N) posting IDs, O(CD) centroids |
| Exact search | O(N + FD + F log k) | O(D + k) |
| IVF search | O(CD + C log P + M + FD + F log k) | O(C + D + k) |
| Snapshot load | O(ND + CD + N) | temporary encoded bytes plus decoded arrays |

The project caps rows (100k), dimension (512), centroids (256), vector components (20 million), top-k (1,000), training rounds (50), query counts (1,000), and estimated build/benchmark work. This is one-process, read-only retrieval after construction, not an internet-facing service or unlimited data importer.

## Measured benchmark

Default: **12,000 synthetic vectors**, 48 dimensions, 24 latent clusters, 48 index centroids, 8 Lloyd rounds; seed 42, 160 separately generated queries per workload, k=10. Gaussian center spread 3.5, noise standard deviation 1.35. The stress set increases overlap (center spread 1.0, noise 2.4). Exact and approximate queries share the same metric and optional tag condition.

The results below are a real local run, not a promised speed. See `examples/benchmark_*.json` and the interactive report for all rows, filtered/unfiltered comparisons and p95.

| Scenario | Method | Recall@10 | Mean visited | p50 μs |
|---|---|---:|---:|---:|
| Cosine, separated | exact | 100% | 12,000 | 380.8 |
| Cosine, separated | IVF 2 | 95.63% | 624 | 25.8 |
| Cosine, separated | IVF 4 | 99.44% | 1,084 | 44.7 |
| Cosine, separated | IVF 8 | 100% | 2,140 | 91.6 |
| L2, separated | exact | 100% | 12,000 | 473.5 |
| L2, separated | IVF 4 | 100% | 981 | 44.3 |
| Cosine, overlap stress | exact | 100% | 12,000 | 397.1 |
| Cosine, overlap stress | IVF 4 | 58.88% | 1,030 | 43.3 |
| Cosine, overlap stress | IVF 32 | 98.50% | 8,007 | 367.8 |

The low-probe index achieves substantial savings on this separable workload, but **the overlapping benchmark significantly reduces recall**. At all 48 centroids, results equal exact scan, and overhead can make IVF slower. Filtered results demonstrate a separate cost: the engine visits IDs but skips scoring wrong tags. The logical vector/index payload for these runs is 2,457,216 bytes (about 2.34 MiB), excluding object headers, allocation overhead, RSS and temporary training buffers.

### Reproduce or alter the benchmark

```bash
make demo
./build/vectorforge benchmark --metric cosine --rows 8000 --dims 32 \
 --centroids 32 --clusters 16 --queries 100 --k 10 --seed 13 --spread 2 --noise 2 \
 --out build/custom.json
```

**Recall@k** is the fraction of exact matching IDs present in the approximate top-k, using the available exact result size as denominator. Empty ground truth counts as 1. P50/p95 are elapsed wall-clock microseconds for search calls after one warm-up per path. Index build time is measured separately. Benchmarks are single-threaded and sequential; no network, snapshot read or front-end rendering is included in query time. Random generation uses C++ standard distribution implementations; deterministic results are guaranteed for a fixed compiler/library implementation, not bit-identical across platforms.

## Verification

```bash
make test
```

Verified locally: **3,280 C++ assertions** (independent brute-force oracle, known metric values, tie order, filter admissibility, monotone recall under expanding probe widths, all-probe exactness, checksum corruption/truncation, forged malformed sizes/ranges, fixed-environment byte determinism) and **8 Python CLI tests**. The report JavaScript syntax is checked locally with Node when available.

## Interview guide

- Why approximate? A flat scan is O(ND). Clustering can prune many vectors; recall falls when a relevant vector lives in an unvisited cluster.
- Why use a heap? It keeps the best k of a streaming candidate scan without sorting every candidate. Equal distances are resolved by ID.
- Why normalize? Dot product of unit vectors is cosine similarity. Cosine/squared L2 on unit vectors have the same ranking but different returned distances.
- What does nprobe do? It sets the number of buckets, balancing candidates and recall. The stress set shows why a single dataset is insufficient to validate quality.
- How would this fit retrieval-augmented generation? Retrieve embedding neighbors, map them to authorized document IDs, inspect evidence, and pass selected evidence to a generation system. Keep document indexing, access checks, model inference and evaluation separate.
- What would production need? Real embedding benchmarks and distribution drift validation, concurrency, incremental updates, inverted metadata indexes, compression/product quantization, disk-backed structures, authentication/authorization, persistence crash safety, and end-to-end latency and quality measurements.

## Repository structure

```text
include/vectorforge.hpp  C++ index, distance, snapshot, generator
src/main.cpp             CLI and benchmark runner
tests/test_index.cpp     C++ correctness checks
tests/test_cli.py        process-level integration tests
tools/report.py          offline visualization generator
examples/               saved measured benchmark JSON and HTML report
```
