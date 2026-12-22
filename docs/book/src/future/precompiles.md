# More precompiles

Binary Jolt proves one hash function natively, Keccak-f[1600], through the Keccak family
([Precompile families](../04-families.md)). Many hash-based signatures use SHA-2 or the BLAKE
family instead, and a guest that computes these in software spends thousands of cycles per
compression. This chapter proposes precompiles for SHA-256, SHA-512, BLAKE2s, BLAKE2b (including
the BLAKE2 compression function F) and BLAKE3, each proved by its own GKR circuit on the Keccak
family's port-call ABI and record layout. It also proposes two Keccak flavours that serve as a
truncated-hash instruction. None of this is implemented. Instruction counts are measured on
compiled code, and the other figures are estimates or cite their source.

## Workloads

- **SLH-DSA with SHA-2** ([FIPS 205](https://doi.org/10.6028/NIST.FIPS.205)). At security
  category 1 every hash is SHA-256, and at categories 3 and 5 most hashes move to SHA-512.
- **SHRINCS**, a hash-based signature proposed for Bitcoin in draft BIP 363
  ([SHRINCS](https://github.com/SHRINCS/shrincs-bip/blob/main/SHRINCS.md); Kudinov and Nick,
  [ePrint 2025/2203](https://eprint.iacr.org/2025/2203)). Every hash is SHA-256.
- **Bonsai**, a SPHINCS-style signature proposed for Zcash, at 160-bit security with 20-byte
  outputs ([Bonsai specification](https://github.com/valargroup/bonsai/blob/main/docs/spec.md)).
  It uses BLAKE2s and BLAKE2b.
- **Ethereum blocks.** The EVM exposes SHA-256 and the BLAKE2b compression F as precompiles
  ([EIP-152](https://eips.ethereum.org/EIPS/eip-152)), which the block guest runs in software.

BLAKE3 has no workload of this size yet, but it reuses the BLAKE2s G function, so its circuit
costs little once BLAKE2s exists.

| Workload | Hash | Compressions per verification | Basis |
|---|---|---:|---|
| SLH-DSA-SHA2-128s | SHA-256 | about 2,214 (average) | our count |
| SHRINCS, stateful / stateless | SHA-256 | 255–509 / 467–2,792 | draft BIP |
| Bonsai | BLAKE2s / BLAKE2b | about 653 / about 32 | our count |

Each cycle commits a row of 256 bits ([Layout and stage order](../05-layout.md)), so a software
compression commits about 256 bits per instruction. Compiled for RV64IM, the compressions take:

| Compression | RV64 instructions | Committed bits in software |
|---|---:|---:|
| SHA-256 | 3,166 | 0.81M |
| SHA-512 | 4,524 | 1.16M |
| BLAKE2s | 1,970 | 0.50M |
| BLAKE2b | 2,351 | 0.60M |
| BLAKE3 | 1,381 | 0.35M |

One SLH-DSA-SHA2-128s verification therefore spends about 7.0M cycles on compressions. The SHAKE
instantiation of the same parameter set needs 2,193 single-cycle Keccak calls instead.

## Design decisions

### Check sums, never compute them

Keccak-f has one nonlinear step of degree 2, so one layered GKR circuit of AND gates between
linear maps proves it. SHA-2 and BLAKE combine modular additions with rotations and XOR.
Rotations, shifts, XOR and constants are \\(\mathbb F_2\\)-linear and free in a circuit, and
SHA-2's Ch and Maj take one AND per bit. Computing a \\(w\\)-bit sum, however, needs a carry chain
of depth \\(w\\).

Checking a supplied sum is cheap. For \\(s = x + y \bmod 2^w\\), the carry vector
\\(c = s \oplus x \oplus y\\) is linear, and \\(s\\) is correct exactly when

\\[
c_0 = 0, \qquad (s_i \oplus y_i)(s_i \oplus x_i) = c_i \oplus c_{i+1} \quad (0 \le i < w - 1).
\\]

The left side equals \\(\mathrm{maj}(x_i, y_i, c_i) \oplus c_i\\), so each carry is the majority
of the inputs below it, and induction makes \\(c\\) the true carry vector. The check costs one AND
per bit in one layer. A sum of \\(k\\) words reduces to two with \\(k - 2\\) carry-save adders,
each one AND per bit. Every sum whose bits feed a later nonlinear step is therefore committed as
advice, and everything else stays inside the circuit.

### A GKR circuit per compression

| Option for SHA-256 | Committed bits per compression | Basis |
|---|---:|---|
| Software on RV64IM | about 810,000 | measured |
| Software with the Zknh instructions | about 460,000 | estimate |
| Lookups on byte chunks | about 200,000 | estimate |
| Flat constraints over \\(\mathbb F_2\\) (Binius64, Flock) | 25,470–31,744 | BitZ paper |
| BitZ integer constraints | 7,144 | BitZ paper |
| GKR circuit per compression | 5,632 advice, 6,224 per record | estimate |

The design proves each compression with its own GKR circuit. This commits the fewest bits, keeps
all work in \\(\mathbb F\\), and reuses the Keccak family's ABI, record placement, port links and
batching. Its GKR work per call, about 24,600 ANDs, is below Keccak-f's 38,400. Flat binary
constraint systems commit every AND output, including every adder gate
([BitZ paper](https://eprint.iacr.org/2026/2141)). BitZ, which Binary Jolt uses for M and Xbigint
([BitZ integer arithmetic](../protocol/bitz.md)), is the runner-up: its witness is about 27%
larger and it adds a prime-field proof. The Zknh instructions save only about 40%, but they would
help guests that compress too rarely to fill a precompile batch.

### The SHA-256 circuit

Round \\(t\\) of SHA-256 creates two words, \\(a_{t+1}\\) and \\(e_{t+1}\\), and copies the other
six:

\\[
\begin{aligned}
T_t &= e_{t-3} + \Sigma_1(e_t) + \mathrm{Ch}(e_t, e_{t-1}, e_{t-2}) + K_t + W_t, \\\\
e_{t+1} &= a_{t-3} + T_t, \qquad a_{t+1} = T_t + \Sigma_0(a_t) + \mathrm{Maj}(a_t, a_{t-1}, a_{t-2}).
\end{aligned}
\\]

The record commits \\(a_1, \dots, a_{64}\\), \\(e_1, \dots, e_{64}\\) and the schedule words
\\(W_{16}, \dots, W_{63}\\): 176 words, or 5,632 bits. Every sum then reads only committed words,
inputs and constants, so the circuit checks all 64 rounds side by side at depth 5. A trimmed form
drops unused top-bit products, needs 24,552 ANDs and reads each input word once, so each input
gets one claim point. Circuits that derive \\(e\\) or the schedule commit 30% to 40% fewer bits,
but need depth 8 or 11 and carry more values between layers. Under a cost model for carried
values the trimmed circuit is within 5% of the best, so the design recommends it.

### BLAKE on the same template

BLAKE updates a 16-word state with the G function. Each addition in G feeds an XOR and rotation
that feeds the next addition, so no sum can merge into a later one. The record commits all four
sums of every G call, the other words are linear in them, and the circuit has depth 2.

| Compression | Advice bits | Record bits | ANDs | Depth | Software ÷ record |
|---|---:|---:|---:|---:|---:|
| SHA-256 | 5,632 | 6,224 | 24,552 | 5 | 130 |
| SHA-512 | 14,336 | about 15,200 | about 64,000 | 5 | 76 |
| BLAKE2s | 10,240 | about 10,800 | about 15,400 | 2 | 47 |
| BLAKE3 | 7,168 | about 7,800 | about 10,800 | 2 | 46 |
| BLAKE2b, 12 rounds | 24,576 | about 25,400 | about 36,900 | 2 | 24 |
| Keccak-f, for comparison | 1,600 | about 2,190 or 3,459 | 38,400 | 2 × 12 | |

The table reverses the software ranking. BLAKE2s is about 40% cheaper than SHA-256 in software,
but its record is about 1.7 times larger, because SHA-256 folds up to seven addends into each
committed word.

### Shared choices

- **One circuit and one batch per function,** skipped when a proof has no calls to it.
- **One partition per written width,** because the Keccak family checks every written lane of a
  partition against RAM.
- **Inputs from RAM.** The record stores no copy of the chaining value or block. The verifier
  derives input claims from the read ports and checks the output against the written port.
- **Midstates in RAM.** A compression reads its chaining value from one port and writes to
  another, so it serves any midstate the guest stores, such as the padded seed block that SLH-DSA,
  SHRINCS and Bonsai compress once.
- **Byte order.** SHA-2's big-endian words map to RAM's little-endian words by a fixed bit
  permutation, which folds into the circuit's linear maps.

## Proposed design

Each call is one ADVICE row on the existing port-call ABI. Every flavour reads a chaining value
and a block (with counter and flags for BLAKE) and writes the new chaining value. SHA-256 also
gets a truncated flavour that writes the first 16 output bytes, the main flavour for SLH-DSA and
SHRINCS, whose hashes are one compression from the seed midstate followed by truncation. Its
record has about 6,096 bits. Bonsai's 20-byte outputs fit the 32-byte BLAKE2s flavour.

Two add-on bits gate the SHA-2 and BLAKE circuits, with new family kinds, ADVICE code blocks and
instruction encodings ([Configurations and proof profiles](../guide/configurations.md)). A record
follows the Keccak record, with the committed sums in place of Keccak's checkpoint state. The new
families join the verifier where Keccak does: each links to its ADVICE rows, adds to coverage,
joins the memory-port reduction and runs its own GKR batch, which reduces its output check to
claims on the committed advice and on input words that the port reduction checks against RAM.

Before any family ships, the design owes a fixed netlist per circuit; a lemma that an assignment
passing every check equals the honest compression; a composition lemma from record and ports to
the compression on guest memory; the transcript order over every combination of present batches;
a soundness bound for each batch in the form of the Keccak batch's; and measurements of proof
size, prover memory and throughput.

## More Keccak flavours

The Keccak family has two short flavours, which hash 64 bytes to a 32-byte digest, and two sponge
flavours, which permute the 25-lane state in place. A one-block hash of any other length needs a
sponge call, whose 25-word increment costs about 3,459 record bits against about 2,190 for a short
call, and a sponge that starts in a reused buffer must first zero 25 words.

Two proposed flavours close these gaps. A block flavour absorbs one guest-padded block into a zero
state and writes a 4-word digest, in the short partition. A start flavour absorbs a block into a
zero state and writes the full state, in the sponge partition. Flavours with 2-word outputs would
need a third partition, which pads the GKR batch up to four times its largest partition, so they
wait until the batch packs partitions of unequal size. On reference call counts, the two flavours
cut Keccak record bits by 0.5% for leanXMSS and 23% for leanSPHINCS. Three 2-word flavours would
raise the savings to 6% and 27%.

The block flavour is a truncated-hash instruction. A hash-chain step in the leanXMSS guest takes
33 instructions, 25 of them stores that rebuild the state, and would take about 8 rows with it.
A flavour that also writes its output back into its block would make a step about 5 rows, at the
price of one flavour per block layout.

## Dependencies and open questions

The main dependency is a GKR prover and verifier for general layered binary circuits, since the
existing GKR handles only Keccak-f. The others are the wider add-on mask with its admission rows,
batch packing of unequal partitions, and CUDA kernels ([CUDA backend](../implementation/cuda.md)).

- **Order of work.** SHA-256 serves the most workloads and gains the most per call, so it comes
  first, then BLAKE2s and BLAKE2b. SHA-512 matters only for SLH-DSA at categories 3 and 5.
- **Batch floor.** Each batch's minimum size decides how many calls a guest must make before a
  precompile beats software.
- **BLAKE details.** EIP-152's variable round count, BLAKE3's extended output, and a truncated
  BLAKE2s flavour for Bonsai.
- **New instructions.** Whether Zknh and the Zbb rotations should join the ISA.
