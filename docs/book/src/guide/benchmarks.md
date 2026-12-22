# Benchmarks

The evaluation section of the Binary Jolt paper is the reference for Binary Jolt's performance. This
chapter gives its method, the harnesses that reproduce comparable runs, and preliminary
signature-aggregation results.

## How to measure

The paper runs every CPU measurement on one Apple M4 Max (12 performance and 4 efficiency cores,
64 GiB of memory) and every GPU measurement on one NVIDIA RTX 5090. It reports five quantities:

- **Prover time**, in two scopes. *Proving* runs from the execution trace to the proof bytes and
  includes every commitment. *End to end* runs from the ELF and the inputs to the proof bytes, and
  also includes executing the guest and building the witness.
- **Threads**: all 16 cores unless a table says otherwise. Scaling runs also use one thread.
- **Peak memory**: the maximum resident set size of the prover process.
- **Verifier time** on one thread, from the proof bytes to acceptance, without key setup.
- **Proof size** in KiB.

Each number is the median of three runs after one warm-up run, each in a fresh process on an
otherwise idle machine, and every timed proof verifies.

The workloads are public programs, from hash chains and ECDSA verification to Ethereum mainnet
blocks and post-quantum signature verification. The paper compares Binary Jolt with Magnetar and
Nullstar on the same programs and with leanVM on signature aggregation.

Record the admission with every result: a release verifier would reject a proof admitted under the
`experimental` policy or an uncertified continuation profile ([Configurations and proof
profiles](configurations.md)).

## The production benchmark

The `binary-jolt-bench-prod` harness proves a fixed workload and checks the result:

```sh
cargo bench --locked -p binary-jolt-bench-prod --bench real_programs -- \
  --profile all-features-production --log-t 20 --threads 16 --samples 3 --json results.json
```

| Profile | Guest | Configuration | Program |
| --- | --- | --- | --- |
| `input-loop` (default) | A loop over its input | RV64I | Public |
| `rv64i-public` | A chain of SHA-256 hashes in software | RV64I | Public |
| `all-features-production` | Zbc, Xgf128, M, misaligned and `KECCAKF` instructions once each, then a countdown loop that pads the trace | All six add-ons | Committed |

Each sample, in a fresh process, runs the guest, checks its output and padded trace length, proves,
and decodes and verifies the proof bytes. The harness prints the median and range of each step in
milliseconds, the peak resident memory and the proof size.

`--log-t N` sizes the workload so that the padded trace is exactly \\(2^N\\) cycles. The default
build admits each profile's fixture row under the `release` policy, which allows traces of up to
\\(2^{20}\\) cycles, or \\(2^{22}\\) for the production configuration. `--threads` and `--samples`
default to 1. `--json` writes every sample's measurements, and `--phases`, in a build with the
`trace-timing` feature, writes the prover's spans as a Chrome trace.

A build with `test-utils` enables three more profiles on test rows under the `experimental` policy
and runs the three profiles above without a registration row. None of its runs is a release
measurement.

## Signature aggregation

An aggregation proof shows that a list of post-quantum signatures verifies, each under its own key
and message. The signature guests run under `rv64im_zicclsm_xkeccak`. Each takes the claims (keys
and messages) as public input and the signatures as untrusted advice, verifies every signature and
outputs the Keccak-256 digest of the claims, which a verifier holding the claims can recompute. The
SLH-DSA-SHA2-128s guest runs SHA-256 in software, because Binary Jolt has no SHA-2 precompile.

From the repository root, with absolute paths outside the source tree:

```sh
export CARGO_TARGET_DIR=/path/to/target OUT=/path/to/pq-sig-elf RUN=/path/to/pq-sig-run
rustup component add rust-src
bash crates/binary-jolt-prover/benches/guests/pq-sig/build.sh "$OUT"
"$OUT/pq-sig-inputs" 1300 0 "$RUN"
cargo run --locked --release -p binary-jolt-prover --features test-utils \
  --example pq_sig_measure -- prove "$OUT/lean-agg.elf" "$RUN"
```

The arguments `1300 0` ask for 1,300 leanXMSS and no leanSPHINCS signatures, and
`slh-dsa-shake-128s COUNT` or `slh-dsa-sha2-128s COUNT` ask for SLH-DSA signatures. The signers
follow leanVM's benchmark: each has its own key, the leanXMSS signers sign one shared message, and
each leanSPHINCS signer signs its own. The driver
proves one proof, verifies it, and prints the cycles, the Keccak calls, the time of each step, the
proof size and the peak memory as one JSON line. It admits its registration row under the release
policy, whose certified row for untrusted advice in a single proof admits traces up to \\(2^{24}\\)
cycles. That holds every leanXMSS batch that fits `lean-agg.elf`, up to 320 leanSPHINCS signatures,
or up to 2 SLH-DSA-SHA2 signatures. With
`--configuration-mask 63`, the driver registers the production block row instead, which release admits
up to \\(2^{26}\\) cycles at a higher prove cost. With the default mask, `--experimental` admits a test
row up to \\(2^{28}\\) cycles. With mask 63 it registers the same production block row, still up to
\\(2^{26}\\) cycles. The record names the policy, the configuration and the row.

The guests follow leanXMSS and leanSPHINCS at leanVM 652b0d5, whose hashes have 160-bit outputs.
`lean-agg.elf` reserves an 8 MiB I/O region, which holds up to 1,542 leanXMSS or 515 leanSPHINCS
signatures. Larger batches, such as those that fill a \\(2^{26}\\)-cycle proof, need
`lean-agg-large.elf`, which reserves 64 MiB. The driver picks the smaller region that holds the
inputs, so a batch run with the wrong guest fails instead of proving.

### Preliminary measurements

The repository records these measurements from a cloud machine with 8 vCPUs (AMD EPYC) and 16 GB
of memory, using 8 threads. They come from an earlier version of the guests and harness, which
passed the signatures as public input and followed leanVM's earlier parameters. Treat them as a
guide to scale. Ranges are the minimum and maximum of two runs. *Total* covers tracing, witness
building and proving.

| Batch | Cycles | \\(\log_2 T\\) | Keccak calls (table size) | Total (s) | Prove (s) |
| --- | ---: | ---: | --- | --- | --- |
| 1,164 leanXMSS | 7,011,110 | 23 | 130,985 (\\(2^{17}\\)) | 8.98–9.45 | 7.26–7.67 |
| 1,300 leanXMSS | 7,830,235 | 23 | 146,289 (\\(2^{18}\\)) | 13.46 | 11.61 |
| 79 leanSPHINCS | 2,765,823 | 22 | 65,533 (\\(2^{16}\\)) | 4.46–4.49 | 3.69–3.72 |
| 158 leanSPHINCS | 5,530,693 | 23 | 131,066 (\\(2^{17}\\)) | 8.25–9.15 | 6.82–7.68 |

Peak memory was 5.6 GB for 1,164 leanXMSS and 5.3 GB for 158 leanSPHINCS signatures. The proofs were
309–375 KB and verified in 7–20 ms.

Prove time follows the size of the padded Keccak table more closely than the cycle count. From 1,164
to 1,300 leanXMSS signatures, cycles and Keccak calls grow by 12%, the table doubles, and prove time
grows by 51–60%. To compare throughput, choose batch sizes that fill a Keccak table to more than
99.9%, as 1,164, 79 and 158 did for the earlier guests.

Working directly on Keccak lanes, the guests verify a leanXMSS signature in about 9,000 cycles and
a leanSPHINCS signature in about 52,400. At leanVM's earlier parameters, leanVM's own leanXMSS
verifier, with only Keccak-f moved to the precompile, took about 141,300 cycles.

## Long runs, blocks and the GPU

The `continuations_cpu` benchmark of `binary-jolt-prover` proves long runs of software guests one
chunk at a time. Its proofs are not release proofs, because it needs `test-utils` and an uncertified
continuation profile. The paper proves Ethereum mainnet blocks with
[jeth](https://github.com/a16z/jeth/tree/binary-jolt), a public stateless block validator, on the
CPU and the GPU. Under the production configuration and the release policy, the CUDA prover
proves a block entirely on the device ([CUDA backend](../implementation/cuda.md)).
