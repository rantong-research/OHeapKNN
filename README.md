# OHeapKNN: Oblivious Heap-Enhanced Privacy-Preserving K-Nearest Neighbors Classification Over Outsourced Data

**OHeapKNN** is a two-server protocol for privacy-preserving `k`-nearest neighbors classification over outsourced data. The servers use additive secret sharing (ASS) for the dataset and query. They run Secure Squared Euclidean Distance (SSED), select the `k` nearest records, and perform a plurality vote. In the protocol, only the query user reconstructs the predicted label.

This repository contains C++ research prototypes for OHeapKNN, its parallel-path variant, and a sequential heap baseline. See [Code structure](#code-structure) for the scope of the prototypes and [How to run](#how-to-run) for an Iris example.

## Top-k selection

For `n` training records and `k` neighbors, the two proposed variants differ in how they select records.

| Variant | Selection protocol | Selection rounds | Access patterns |
|---|---|---|---|
| OHeapKNN<sub>b</sub> | Parallel-Path Heap Sift-Down (PPHS) | `O(n + log k)`, down from `O(n log k)` for sequential heap updates | Reveals ordered comparison outcomes and the corresponding node indices during heap construction and updates |
| OHeapKNN | Secure Top-k Distance Selection (STDS) | `O(n + log k)`, down from `O(nk)` for a sequential sweep per insertion | Uses a fixed CompareSwap schedule determined by public `n` and `k` |

STDS performs `nk` CompareSwap operations. It batches operations on disjoint nodes and overlaps successive insertions while preserving the order of operations at each node. This removes the linear dependence on `k` from the **round complexity of selection**. Secure Plurality Voting (SPV) still requires `O(k)` rounds.

## Correctness and security

### Ties and plaintext references

Each variant has its own deterministic sequential plaintext reference.

- **PPHS** builds a max-heap from the first `k` records using bottom-up sift-down. When both children have the same distance, it prefers the left child. It processes the remaining records in input order. Both PPHS and the sequential heap replace the root only when the incoming distance is strictly smaller.
- **STDS** starts with `k` dummy entries whose distances exceed all valid distances. It inserts all `n` records in input order, visiting each child in increasing heap-index order. CompareSwap leaves equal-distance records in place.
- **Voting** processes labels in ascending final heap-index order. When several labels have the highest frequency, the first such label wins.

A tie at the selection boundary can lead the variants to retain different records and predict different labels. In the paper's 265,236 synthetic cases with ties at that boundary, the plaintext implementation of each variant matched its own sequential reference in both heap-ordered record IDs and predicted labels.

### Security model

The paper proves security in the **stand-alone semi-honest model** under the real/ideal world paradigm. A static adversary may corrupt at most one of two non-colluding cloud servers. Data owners and the query user are honest. Given the corrupted server's input, prescribed output and permitted leakage, a simulator generates a view that is computationally indistinguishable from the real view jointly with the protocol outputs.

The proof assumes ideal preprocessing for comparisons based on function secret sharing (FSS) and multiplication using Beaver triples. Each operation uses fresh, input-independent correlated randomness. The batched primitives are assumed to securely realize their vector functionalities with fresh, independent additive sharings of scalar outputs. Each batch constitutes one vectorized invocation, and the proof applies modular sequential composition across batches.

The classification theorem covers OHeapKNN with STDS, whose selection schedule depends only on public parameters. The separate PPHS proof accounts for the comparison outcomes and node indices disclosed by that variant.

## Experimental evaluation

### Setup

| Item | Configuration reported in the paper |
|---|---|
| Platform | Linux virtual machine, 8 vCPUs, Intel Core i5-12400F, 8 GB RAM |
| Libraries | GMP and Garnet (built on MP-SPDZ) |
| Arithmetic and comparisons | 64-bit ring, FSS comparisons with an AES-128 counter-mode pseudorandom generator |
| LAN | 1,024 Mbps, RTT below 1 ms |
| WAN | 40 Mbps, 40 ms RTT |
| UCI datasets | Iris, Glass Identification, Libras Movement, Breast Cancer, Spambase, EEG Eye State |
| Accuracy baseline | Scikit-learn |
| Performance baselines | SecKNN, PSKC, Kona, sequential heap selection, BitonicKNN |

The accuracy experiments use an 80/20 train/test split and `k = 5`. Both variants match Scikit-learn's aggregate accuracy on each of the six datasets. The full-dataset performance experiments hold out one randomly chosen query per dataset and use the remaining records for training. For online classification, the experiments replace PSKC’s original comparison protocol with the FSS-based protocol used in OHeapKNN.

### Online classification results

Across the reported comparisons with SecKNN and PSKC, OHeapKNN achieves **1.13×–136.75× online runtime speedups** and **1.62×–163.91× reductions in communication rounds**. Each factor below is the baseline value divided by the corresponding value for the proposed variant.

| Comparison | LAN speedup | WAN speedup | Round reduction factor |
|---|---:|---:|---:|
| OHeapKNN vs. SecKNN | 1.17×–1.69× | 1.54×–53.70× | 1.62×–65.54× |
| OHeapKNN vs. PSKC | 1.13×–2.95× | 4.04×–136.75× | 4.11×–163.91× |
| OHeapKNN<sub>b</sub> vs. sequential heap | 1.02×–2.37× | 1.03×–2.56× | 1.03×–2.69× |

The LAN speedups include results from the six datasets in Fig. 3 and Table VI. The 2.95× LAN speedup over PSKC comes from the EEG experiment in Fig. 5(b) (`n = 10,000`, `k = 200`). For OHeapKNN<sub>b</sub>, we compute the WAN speedups and round reduction factors directly from the values in Table VI at `k = 15` and `k = 127`.

At `k = 10` and `k = 20`, OHeapKNN transmits less data than PSKC in 8 of the 12 dataset/parameter combinations and up to 5.35% more data than SecKNN.

### Tradeoffs on EEG Eye State

**Kona.** With `n = 1,000`, Kona is faster at every tested `k` in the LAN and at the tested values up to 300 in the WAN. OHeapKNN is faster in the WAN at `k = 400` and `500`, with a 1.29× speedup over Kona at `k = 500`. In a separate WAN experiment with `n = 10,000` and `k = 10`, Kona takes 16.20 s and OHeapKNN takes 1,292.16 s.

**BitonicKNN.** This baseline replaces STDS with a full bitonic sorting network and retains the same distance computation, CompareSwap, and voting protocols. With `n = 1,000`, OHeapKNN is faster in the LAN at `k = 5, 10, 20`. BitonicKNN is faster in the LAN at every tested `k ≥ 50` and in the WAN at every tested `k`. At `k = 500`, STDS schedules 500,000 comparisons in 3,013 batches. The bitonic network padded to 1,024 inputs uses 28,160 comparators in 55 layers.

**Network latency.** The RTT experiment uses `n = 1,000`, `k = 20` and a fixed bandwidth of 1,024 Mbps. It includes a reference LAN measurement and RTTs from 1 to 80 ms.

![Online runtime on EEG for the two proposed variants, sequential heap, SecKNN and PSKC as RTT increases](figures/fig_runtime_vs_rtt.png)

### Offline preprocessing

Each server runs online classification in a single thread. Online runtimes include STDS schedule generation and exclude cryptographic preprocessing. The public STDS schedule can be reused across queries with fixed `n` and `k`.

Secure execution requires fresh preprocessing material for each operation. Across all online runtime benchmarks, we used fixed distributed comparison function (DCF) test keys and masks and zero-valued placeholders for Beaver triples and random pairs, as applicable.

For `n` records with `m` features each, secure squared distance computation requires `nm` fresh random pairs per query. We measured random pair generation (RPG) separately in an offline benchmark using the [Intel Paillier Cryptosystem Library (IPCL)](https://github.com/intel/pailliercryptolib) v2.0.0 with a 2,048-bit Paillier modulus and up to four OpenMP threads per server. We report wall-clock time at `S0` and the combined volume of data sent by both servers.

Separate benchmarks measure the time a trusted dealer takes to generate DCF keys and Beaver triples, excluding storage and delivery. At `n = 10,000` and `k = 10`, DCF key generation takes 7.284 s for STDS and 61.403 s for bitonic sorting, an 8.43× speedup. At `n = 1,000` and `k = 500`, the same step takes 36.881 s for STDS and 1.990 s for bitonic sorting.

## Discussion and extensions

The paper outlines two further selection optimizations. When `n` is much larger than `k`, servers can process segments in parallel and merge their heaps. When `k/n` is large and `k < n`, servers can overlap heap construction with subsequent insertions. Both preserve the multiset of selected distances, although ties can affect predictions. Evaluating these optimizations and extending the security model to malicious adversaries are future work.

## Code structure

| File | Purpose |
|---|---|
| [OHeapKNN.cpp](OHeapKNN.cpp) | Oblivious heap selection with the STDS pipeline |
| [OHeapKNN_b.cpp](OHeapKNN_b.cpp) | Parallel-path selection with PPHS |
| [Heap_based.cpp](Heap_based.cpp) | Sequential heap baseline |
| [OHeapKNN_dcf.h](OHeapKNN_dcf.h) | Shared 64-bit comparison code and test material generator |
| [test-oheapknn.py](test-oheapknn.py) | Two-process classification regression tests for all three examples |
| [KNN-experiment.sh](KNN-experiment.sh) | Builds the selected targets, launches two local parties, and collects their logs |

**Prototype scope.** Use only public or synthetic inputs. These examples reuse a fixed DCF key pair and mask, use zero-valued square pairs and multiplication triples, and reconstruct predictions at Party 1 to measure accuracy. Generation and validation run before classification. The online timer includes reads of the DCF files. The paper's protocol requires fresh preprocessing and reconstruction by the query user.

The [standalone Beaver triple benchmark](https://github.com/rantong-research/OHeapKNN/tree/3dfe4423a3755ae0309040bf113906a1c121e923/preprocessing) is a separate offline measurement. Use the online examples from this branch.

The paper defines sequential STDS for `k = 1, 2`. The STDS example in this repository runs the pipelined case (`3 ≤ k ≤ n`). The PPHS and sequential heap examples accept `1 ≤ k ≤ n`. When `k = n`, they vote on the initial heap without reading another record.

## Dependencies

The prototypes build on [Garnet](https://github.com/FudanMPL/Garnet). Its repository documents the build environment and runtime configuration.

## How to run

The following commands run the Iris example from a fresh Garnet checkout. The three protocol sources and shared header must be placed inside the Garnet tree because they include Garnet headers such as `../Networking/Player.h`.

The commands use the [Garnet source layout](https://github.com/FudanMPL/Garnet/tree/61d7395a5507239cad3512f7510ddc137312a201) with the `Machines/` directory. Run them from the Garnet root unless stated otherwise. Record the exact Garnet commit when comparing runs.

### 1. Environment

Use Ubuntu 20.04 or a compatible Linux distribution with Python 3.10+, and install the Garnet dependencies:

```bash
sudo apt-get update
sudo apt-get install -y automake build-essential cmake git \
    libboost-dev libboost-thread-dev libntl-dev libsodium-dev \
    libssl-dev libtool m4 texinfo yasm
```

### 2. Clone and build Garnet

```bash
git clone --recursive https://github.com/FudanMPL/Garnet.git
cd Garnet

make clean-deps boost libote
make clean
make -j8 tldr
```

### 3. Add the OHeapKNN sources

From the root of this repository, copy the three protocol sources and their shared header into `Garnet/Machines/` and the scripts into the Garnet root:

```bash
cp OHeapKNN.cpp OHeapKNN_b.cpp Heap_based.cpp OHeapKNN_dcf.h /path/to/Garnet/Machines/
cp KNN-experiment.sh LAN.sh WAN.sh test-oheapknn.py /path/to/Garnet/
```

The expected layout is:

```text
Garnet/
├── Machines/
│   ├── OHeapKNN.cpp
│   ├── OHeapKNN_b.cpp
│   ├── Heap_based.cpp
│   └── OHeapKNN_dcf.h
├── test-oheapknn.py
├── KNN-experiment.sh
├── LAN.sh
├── WAN.sh
└── Player-Data/
```

### 4. Prepare the Iris dataset

The current `main()` uses `dir = "knn-1/"` and `dataset_name_list = {"iris"}`, so place the preprocessed Iris files under:

```text
Garnet/Player-Data/Knn-Data/knn-1/iris-data/
├── Knn-meta
├── P0-0-X-Train
├── P0-0-Y-Train
├── P1-0-X-Test
└── P1-0-Y-Test
```

For an 8:2 train/test split of the 150 Iris samples, `Knn-meta` is:

```text
4 120 30
```

The first line means `num_features num_train_data num_test_data`. The current code reads only these three integers; additional lines are ignored.

File contents:

- `P0-0-X-Train`: 120 rows, each with 4 integer features.
- `P0-0-Y-Train`: 120 integer labels.
- `P1-0-X-Test`: 30 rows, each with 4 integer features.
- `P1-0-Y-Test`: 30 integer labels.
- No header rows; values are whitespace-separated.
- Supply at least the number of feature and label values specified by `Knn-meta`. The programs read that prefix. Use signed 32-bit integers.
- Scale features so that all squared distances are strictly below the STDS dummy distance of `2 × 10^18`. For `m` features in `[a, b]`, it suffices to have `m (b − a)^2 < 2 × 10^18`.

### 5. Build the examples and generate test material

```bash
make -j8 OHeapKNN.x OHeapKNN_b.x Heap_based.x
mkdir -p Player-Data
./OHeapKNN.x --generate-test-dcf
```

Run generation once per test directory. All three examples use the same four files (`k0`, `k1`, `r0`, `r1`) in `Player-Data/oheapknn-test-dcf-v1/`. The generator covers all 64 input bits and refuses to overwrite an existing directory. Files from the old `2-fss` directory or from Garnet's `knn-party-offline.x` are incompatible. Keep old material separate.

### 6. Verify the examples

```bash
./OHeapKNN.x --check-test-dcf
python3 test-oheapknn.py
```

The offline check reads both parties' test files, validates their format and checks all 16 ordered comparisons on `{0,1,2,3}`. Generation runs this check automatically. During classification each party reads only its own key and mask share.

The Python test requires the default `k_const = 5` in all three binaries. It creates its own temporary data and test material, runs both parties on localhost, and verifies predictions for a one-vote margin, adjacent labels, a tied vote and repeated queries. It leaves the Iris files and network configuration unchanged.

### 7. Run OHeapKNN

`KNN-experiment.sh` runs `OHeapKNN` by default. To run `OHeapKNN_b` or `Heap_based`, edit the `PROTOCOLS` array in the script.

The network scripts change the loopback interface for the entire machine. Use a dedicated test VM. The tag passed to `KNN-experiment.sh` names the log directory only.

LAN:

```bash
./LAN.sh 0
./KNN-experiment.sh LAN
```

Emulated RTT, for example 5 ms:

```bash
./LAN.sh 5
./KNN-experiment.sh RTT5ms
```

WAN:

```bash
./WAN.sh
./KNN-experiment.sh WAN
```

Alternatively, launch the two parties manually in two terminals:

```bash
# Terminal 1 (P0)
./OHeapKNN.x 0 -pn 10000 -h localhost

# Terminal 2 (P1)
./OHeapKNN.x 1 -pn 10000 -h localhost
```

`KNN-experiment.sh` stores the P0/P1 logs in:

```text
KNN-experiment-res-<TAG>/
```

### 8. Expected output

The logs cover the full test loop. Each party reports elapsed time, its round count and the volume of data it sends. Party 1 also reports prediction accuracy. To obtain the total communication volume, sum the `Party Data sent` values from both parties for the same run.

Read `Total Round count` separately for each party. In the OHeapKNN example, P0 sends its final prediction share to P1 for the accuracy check. This one-way send adds one count per query to P0’s log.

```text
Prediction accuracy : ...
Total Round count = ...
Party total time = ... seconds
Party Data sent = ... MB
```

### 9. Parameters

The example uses these defaults.

```cpp
const int K = 64;              // ring size
const int k_const = 5;         // number of nearest neighbors
dir = "knn-1/";
vector<string> dataset_name_list = {"iris"};
```

To run another dataset, update `dir` and `dataset_name_list` in all three `.cpp` files, then place its files under the matching `Player-Data/Knn-Data/<dir>/<dataset>-data/` directory. The DCF test material is dataset-independent.

### 10. Regression cases for the explicit heaps

For `OHeapKNN_b` and `Heap_based`, set `k_const` and rebuild both binaries. Each row below is a separate one-dimensional dataset with query `0`. Record IDs start at 1 in training order. The heap column gives the expected IDs in heap-index order for debugging. Use the last column as the test label to check the reported accuracy.

| Case | k | Training features | Training labels | Heap IDs | Prediction |
|---|---:|---|---|---|---:|
| Equal distance at the root | 5 | 2 0 2 0 2 2 | 2 4 6 8 10 12 | 1 5 3 4 2 | 2 |
| Parallel right-child comparisons | 5 | 2 2 0 0 2 0 0 | 2 4 6 8 10 12 14 | 5 7 3 4 6 | 10 |
| Parallel left-child comparisons | 8 | 2 2 0 2 0 0 0 2 0 0 | 0 0 2 0 4 6 8 2 10 4 | 4 8 3 10 5 6 7 9 | 2 |
| Single neighbor | 1 | 4 2 0 0 | 2 4 6 8 | 3 | 6 |

For a large voting batch, set `n = k = 200` or `500`. Use all-zero features and assign label `2` to the first half and `4` to the rest. The initial heap stays in input order, so the expected prediction is `2`. These cases exercise 40,000 and 250,000 ordered comparisons, respectively.

### 11. Troubleshooting

- Missing or invalid input data. Check the path, dimensions and integer value counts from step 4.
- Missing or invalid DCF files. Move the entire existing test directory aside and repeat step 5. Keep all four files from a single generation together.
- `Makefile` not found: run the commands from the Garnet root, not from this repository root.
- `tc: command not found` or permission errors: install `iproute2` and run `LAN.sh` / `WAN.sh` with `sudo`.
- `Address already in use`: change `-pn 10000` in `KNN-experiment.sh` and keep the `tc` filters in `LAN.sh` / `WAN.sh` consistent.

See the [Garnet KNN data format](https://github.com/FudanMPL/Garnet/blob/main/docs/knn.md) for additional details.


---

## References

> [1] G. Lin, R. Zhou, S. Chen, W. Han, J. Tan, W. Fang, L. Wang, and T. Wei, *Kona: An Efficient Privacy-Preservation Framework for KNN Classification by Communication Optimization*, _ICML_ 2025. (Kona)

> [2] Z. Li, H. Wang, S. Zhang, W. Zhang, and R. Lu, *SecKNN: FSS-Based Secure Multi-Party KNN Classification Under General Distance Functions*, _IEEE TIFS_, 2024. (SecKNN)

> [3] L. Liu et al., *Toward Highly Secure yet Efficient KNN Classification Scheme on Outsourced Cloud Data*, _IEEE Internet of Things Journal_, 2019. (PSKC)

> [4] H. Morita et al., *Constant-Round Client-Aided Secure Comparison Protocol*, _ESORICS_ 2018.

> [5] F. Pedregosa et al., *Scikit-learn: Machine Learning in Python*, _JMLR_, 2011.

---

## License & Acknowledgment

This project is built upon the open-source [Garnet framework](https://github.com/FudanMPL/Garnet).

Garnet is released under the BSD 3-Clause License. This project is distributed in compliance with the licensing requirements of Garnet.

The Garnet framework incorporates several third-party components, including:
- MP-SPDZ
- SPDZ-2
- SPDZ-BMR-ORAM
- SCALE-MAMBA
- NFGen

These components are distributed under their respective open-source licenses.  
For detailed licensing information, please refer to the original Garnet repository.

---

## Disclaimer

This code is provided **"as is"**, without warranty of any kind, express or implied, including but not limited to the warranties of merchantability and fitness for a particular purpose.

In no event shall the authors or contributors be liable for any damages arising from the use of this software.

---

## Contact

If you have any questions regarding this project, please open an issue in this GitHub repository.

If your issue is not addressed promptly, you may also contact us via email at: rantong@stu.scu.edu.cn

---

## Notes

- The prototypes are under active development and are intended for **research and experimental purposes**.
- If you use this work in your research, please cite the accompanying paper (under review; citation details will be updated upon publication).
