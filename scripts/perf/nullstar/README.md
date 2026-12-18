# Nullstar benchmark driver

Apply the patch from the root of LayerZero-Labs/nullstar at
`c59748f7ee489a53310342262fda3e296020a484` with its pinned Rust 1.95 toolchain.

```sh
git apply "$BJ/scripts/perf/nullstar/module_bench.patch"
cd crates/magnetar
RUSTFLAGS="-C target-cpu=native" cargo build --locked --release --bin module_bench
fixture=../../tests/fixtures/reth-mainnet
MAGNETAR_PCS=whir RAYON_NUM_THREADS=16 MAGNETAR_BENCH_VERIFY_ONE=1 \
  /usr/bin/time -l target/release/module_bench "$fixture" "$fixture/26439257" --reth
```

Default features include `pcs-whir` for WHIR and `pcs-flock` required by
`module_bench`. The patch changes only that binary. It runs three kinds of
guest, each on the PCS that `MAGNETAR_PCS` selects (set `whir` for BinaryWhir):

- `GUEST CALLS --checked-stores` and `GUEST CALLS --shout` run Nullstar's Keccak
  chain with its experimental Keccak table. `GUEST` holds the output of
  `gen_keccak_shout.py`.
- `FIXTURE BLOCK --reth` runs a Reth block from `tests/fixtures/reth-mainnet`.
- `GUEST - --program` and `GUEST FIXTURE --program` run any guest directory that
  holds `program.elf` and `program.json`. With `-` the driver reads the input and
  advice files from `GUEST/fixture/`; otherwise it reads them from `FIXTURE`. It
  preprocesses the program with `Preprocessed::full` and falls back to
  `Preprocessed::committed` when full preprocessing refuses the program at Π7.

Every mode except `--linked` prints the same timing fields. `program_commit_s`
covers preprocessing: `Preprocessed::full` or `committed` (program record, key,
table and commitment), and `mode` names which one ran. `trace_witness_s` covers
`parts` (execution and witness assembly), plus Keccak call discovery in the
table modes. `key_setup_s` covers PCS parameters and both keys. `end_to_end_s`
sums `trace_witness_s` and the unchanged `prove_s`, including the trace
commitment. The driver reports `threads`, `verify_threads` and `verified=true`
after successful verification.

`verify_unadmitted`, the original benchmark verifier, always installs its work
on the private Rayon pool in `runtime::workers`. `runtime::pool` manages memory.
`MAGNETAR_BENCH_VERIFY_ONE=1` brings every worker to a barrier. One worker runs
and times the verifier while the rest wait on the same `OnceLock`, so they
cannot steal work. The pool retains its original size. For Reth this option
requires external RSS measurement and rejects `MAGNETAR_BENCH_RSS`. Without it
verification uses the entire pool. The driver still passes the same public
inputs, keys, witness and proof to the original prover and verifier.

`scripts/perf/eval_pairs.py` runs this driver against Binary Jolt's
`floor_scorecard` on the workloads in `scripts/perf/eval_workloads.json`.
`scripts/perf/eval_workloads.py` writes that list and builds its guest
directories from this checkout and a Nullstar checkout at the commit above;
`mul_chain.py` writes Nullstar's multiplication chain at any power-of-two step
count. Each workload checks its result in one of three ways:

- The SHA-256 and Keccak-256 chains print a digest that `eval_workloads.py`
  computes independently of both systems.
- mul-chain, its scaling sweep and btreemap must print the same outputs on both
  systems; mul-chain also stops at EBREAK if its final products are wrong.
- The Keccak table modes (`--shout`, `--checked-stores`) compare the guest's
  digest and call count themselves and fail otherwise. `eval_pairs.py` accepts
  this policy only for those Nullstar-only workloads.

Outputs are compared after trailing zero bytes are removed, because Nullstar
prints the entire output region.
