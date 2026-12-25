# Offline preprocessing for OHeapKNN and BitonicKNN

This standalone reference program measures the time a trusted offline dealer
takes to generate fresh additive shares of Beaver triples over the ring of
integers modulo 2^64. One dealer generates shares for both servers. It must
be separate from both online servers and trusted with all preprocessing
material. This benchmark does not measure a distributed two-party generation
protocol.

The module also implements an optional dealer-based generator for random
square pairs. The DCF key generator and the two-party Paillier random-pair
protocol are separate components, outside this package. Use one source of
square pairs for a given distance computation.

## Build and test

Use a little-endian Linux host, a C++17 compiler with filesystem support,
GNU Make, OpenSSL with RAND_priv_bytes (libcrypto and headers), and Python
3.8 or later for the tests and benchmark driver. Run inside this directory.

```sh
make test
python3 benchmark.py --repeat 3 > beaver-by-stage.csv
python3 benchmark.py --n 1000 --k 500 --combined --repeat 3 > beaver-combined.csv
```

The tests reconstruct disposable records, check secret-shared multiplication
and squaring on boundary values, and check file handling, input validation,
workload counts and benchmark output. These are functional tests only.

## Workloads and measurements

By default the driver runs (n, k) = (1000, 10), (1000, 20), (1000, 100),
(1000, 500) and (10000, 10). Each configuration yields three independent
workloads, measured at the number of triples needed for one query.

| Workload | Triples | Basis |
| --- | ---: | --- |
| STDS selection | 4 n k | Four multiplications per CompareSwap in Protocol 2 |
| Full bitonic selection | P m (m + 1) | P = 2^m, m = ceil(log2 n), with P m (m + 1) / 4 comparators |
| Voting for either scheme | k^2 + 4 (k - 1) | One multiplication per equality test, then k - 1 CompareSwaps |

For n = 1000 and k = 500, STDS selection requires 2,000,000 triples,
bitonic selection requires 112,640, and voting requires 251,996 for either
method. The common voting row gives a count per scheme. Each execution
needs its own fresh material.

With `--combined`, the dealer generates one batch covering selection plus
voting for each method. The program times each combined workload separately.
Choose either these results or the stage measurements to avoid double counting.

Each repeat starts a new process. The generation timer covers calls to the
OpenSSL private random generator (including initialization at first use),
ring arithmetic and creation of both share buffers. It excludes process
launch, buffer allocation, persistent storage, share delivery and online
execution. CSV rows include individual times in seconds, their mean and
sample standard deviation. A single run has no sample deviation. A workload
of zero triples has no timing.

Each triple consists of three 64-bit words per party, or 24 bytes per party
and 48 bytes in total in the uncompressed format. The payload columns are
calculated sizes. No network traffic is measured. Record the hardware,
software versions, compiler flags and repetition count alongside results.

These are separate offline measurements. The earlier online benchmarks used
fixed test values for preprocessing inputs. This program neither runs those
benchmarks nor measures the cost of loading fresh material during a query.

## Low-level interface

```sh
./dealer triples 2000000 --bench
./dealer squares 14000 --bench
```

The in-memory benchmark discards the records and prints a JSON summary.
To save shares on the trusted dealer, replace `--bench` with a new directory
in a private location outside the repository. For example, on a private
dealer host with a protected home directory:

```sh
./dealer triples 1024 "$HOME/new-private-triple-batch"
```

The program refuses to overwrite an existing directory. A successful run
creates `p0/shares.bin`, `p1/shares.bin` and a metadata file named `READY`.
Require both a successful exit status and the metadata file before use.
Each party file contains packed little-endian unsigned 64-bit words with
no header. Records at the same index across files belong together.

- Triples use the order (a_i, b_i, c_i). Reconstructed values satisfy c = ab.
- Squares use the order (r_i, s_i). Reconstructed values satisfy s = r^2.

The dealer samples both shares of each input and one output share using
OpenSSL. It obtains the other output share by subtraction modulo 2^64.

Keep both files on the trusted dealer until provisioning. Deliver only each
party's own shares through a private authenticated channel. Never publish
shares, pass both files to an online server, or reuse a record. The caller
must handle delivery, synchronized record consumption, crash recovery,
and disposal. This package supplies no network transport or consumption ledger.
