# Guests and the ISA

A *guest* is the RISC-V program whose run Binary Jolt proves. The host checks the rules in this
chapter before it proves anything: the decoder refuses an ELF with an instruction outside the
configured ISA, and the tracer refuses a run that the proof cannot express.
[Execution](../03-execution.md) defines the machine formally.

## The machine

A guest runs on a 64-bit, little-endian RISC-V hart with 32 integer registers, of which `x0` always
reads zero. Every instruction takes one cycle, and so does every precompile call. There are no
privilege modes, traps, interrupts or control and status registers.

The instruction set is RV64I plus a *configuration*, a subset of six add-ons:

| Add-on | What it adds |
| --- | --- |
| M | The RV64M multiply and divide instructions |
| Zicclsm | Misaligned loads and stores, each in one cycle |
| Zbc | Carry-less multiplication: `CLMUL`, `CLMULH` and `CLMULR` |
| Xgf128 | Multiplication in \\(\mathbb{F}\_{2^{128}}\\) on register pairs |
| Xkeccak | Keccak-f[1600], SHA3-256 of 64 bytes and Keccak-256 of 64 bytes, each as one call |
| Xbigint | 256-bit multiplication and inversion modulo five primes from secp256k1, P-256 and BN254 |

A configuration's name is `rv64i`, then `m` with M, then `_zicclsm`, `_zbc`, `_xgf128`, `_xkeccak`
and `_xbigint` for the other add-ons that are on. The paper's RV64IM\_Zicclsm is `rv64im_zicclsm`,
and the production configuration enables all six. [Configurations and proof
profiles](configurations.md) explains how to choose one.

Binary Jolt does not support compressed instructions (C), atomics (A), floating point (F, D),
control and status registers (Zicsr), or privileged and system instructions such as `MRET`, `WFI`
and `FENCE.I` ([Atomic, compressed and system instructions](../future/isa.md)). `FENCE` executes as
a no-op. `ECALL` decodes and may appear in code that never runs, but a run that executes it fails: a
guest has no system calls.

### Decode modes

The host decodes the program text in one of two modes (`DecodeMode`), and the prover and the
verifier must use the same one.

- **`Strict`**, the default, requires every 32-bit word of the text to be an instruction of the
  configuration, with zero halfwords allowed as padding. Keep jump tables and constant pools in
  `.rodata`, and include every add-on whose instructions appear in the text, even in code that never
  runs.
- **`DataHoles`** keeps every word that decodes and treats the others as holes that the guest can
  load but not execute. Because it gives up the decoder's check for damaged code, use it only for an
  ELF that needs it, such as an upstream Jolt SDK guest.

## Precompile calls

Zbc uses the standard RISC-V encodings. The other three add-ons use the custom-0 opcode `0x0b` with
an R-type layout, distinguished by `funct7` and `funct3`.

**Xgf128** works on registers. An element of \\(\mathbb{F}\_{2^{128}}\\) lives in a register pair:
the even register \\(r\\) holds the low 64 bits and \\(r + 1\\) the high 64 bits, in the polynomial
basis modulo \\(x^{128} + x^7 + x^2 + x + 1\\). The registers `rd`, `rs1` and `rs2` name the pairs
\\(d\\), \\(a\\) and \\(b\\), and all three must be even and nonzero.

| Instruction | `funct7`, `funct3` | Result |
| --- | --- | --- |
| `FMUL128` | `0x60`, 0 | \\(d \gets a \cdot b\\) |
| `FMACC128` | `0x60`, 1 | \\(d \gets d + a \cdot b\\) |
| `FHORNER128` | `0x60`, 2 | \\(d \gets d \cdot a + b\\) |

**Xkeccak and Xbigint** work on memory, and their encoded register fields must be zero. A call takes
up to three base addresses from `x10`, `x11` and `x12`, and it reads its inputs and writes its
outputs in one cycle. Every base address must be 8-byte aligned.

| Call | Encoding | `x10` | `x11` | `x12` |
| --- | --- | --- | --- | --- |
| `KECCAKF` | `funct7` `0x61`, `funct3` 0 | 25-word state, read and written | | |
| `KECCAKF_XOR` | `funct7` `0x61`, `funct3` 1 | 25-word state, read and written | 17-word block, read | |
| `SHA3_256_64` | `funct7` `0x61`, `funct3` 2 | Message words 0–3 | Message words 4–7 | 4-word digest, written |
| `KECCAK256_64` | `funct7` `0x61`, `funct3` 3 | Message words 0–3 | Message words 4–7 | 4-word digest, written |
| `MULMOD` for slot \\(s\\) | Index \\(e = 2s\\) | \\(A\\) | \\(B\\) | \\(A \cdot B \bmod p\\), written |
| `INVMOD` for slot \\(s\\) | Index \\(e = 2s + 1\\) | \\(B\\) | \\(B^{-1} \bmod p\\), written | |

`KECCAKF_XOR` replaces the state with Keccak-f of the state XOR the block, which absorbs one
136-byte sponge block.

An Xbigint call with index \\(e\\) has `funct7` \\(\mathtt{0x62} + \lfloor e/8 \rfloor\\) and
`funct3` \\(e \bmod 8\\). The prime slots are 0 and 1 for the secp256k1 base field and group order,
2 and 3 for the P-256 base field and group order, and 4 for the BN254 base field. Each operand is a
256-bit integer in four little-endian words. Inputs may be any 256-bit values, and the result is
always below \\(p\\). The tracer rejects an `INVMOD` whose input has no inverse.

A Rust guest issues a call with inline assembly, as in this `KECCAKF` call:

```rust
core::arch::asm!(
    ".insn r 0x0b, 0, 0x61, x0, x0, x0",
    in("x10") state.as_mut_ptr(),
    options(nostack, preserves_flags),
);
```

[Precompile families](../04-families.md) explains how the proof checks each call.

## Memory, inputs and outputs

Memory is byte-addressed. The program image, the guest's text and data, starts at `0x8000_0000`.
Above the image lie a stack canary, the stack, which grows down, and the heap. Below `0x8000_0000`,
the I/O window holds, from the bottom, the advice, the inputs and the outputs. The rest of the
window is ordinary memory that starts at zero and whose final contents are not public. The host
sets the sizes with upstream Jolt's `MemoryConfig`, and the guest must use the addresses and stack
size that this configuration gives.

The proof write-protects the program text, the stack canary, the inputs and the advice. Without
Zicclsm, every load and store must be aligned to its width.

- **Inputs** are the public input bytes, at the start of the input region. Bytes beyond the supplied
  input read as zero. A guest that parses variable-length input should therefore carry its own
  length or end marker.
- **Outputs** are whatever the guest stores in the output region. The statement lists them, and the
  proof shows that the run produced them.
- **Untrusted advice** is private input that the prover chooses, in its own region. The proof shows
  that the run read the committed advice, but nothing constrains its contents. The guest must check
  every property of the advice that it relies on. Advice needs a committed program and a row that
  admits it. Trusted advice is not supported.

## How a run ends

A run ends at one of two halts:

- `jolt.success`, the word `0x0000305B` (custom-2 opcode, `funct3` 3), ends a successful run. In
  Rust, `asm!(".insn i 0x5B, 3, x0, x0, 0")` emits it.
- `ebreak` ends a failed run, for example from a panic handler, and sets the statement's panic flag.

A run that reaches any other fixed point, such as `j .`, fails. A guest must therefore not end in an
idle loop. Padding cycles that change no state fill the trace to a power of two.

The tracer also rejects a run that executes `ECALL`, leaves the decoded instructions, stores to
protected memory or accesses memory outside the layout.

## Build a guest

A guest is a `no_std` program. With Rust, build for `riscv64imac-unknown-none-elf`, turn off the
atomic and compressed instructions that this target enables, and rebuild `core` with the same flags,
because the prebuilt `core` contains compressed instructions. This needs the toolchain's `rust-src`
component.

```sh
RUSTC_BOOTSTRAP=1 RUSTFLAGS="-C target-feature=+m,-a,-c,-zca,-zaamo,-zalrsc,-f,-d,-zicsr \
  -C panic=abort -C relocation-model=static -C code-model=medium \
  -C link-arg=-T/absolute/path/to/link.ld -C link-arg=--no-relax -C link-arg=--nmagic" \
cargo build --release --target riscv64imac-unknown-none-elf \
  -Zbuild-std=core -Zbuild-std-features=compiler-builtins-mem
```

Unless the configuration has M, replace `+m` with `-m,-zmmul`: LLVM keeps the multiply-only Zmmul
extension that `+m` implies unless it is disabled explicitly. Use `-Zbuild-std=core,alloc` if the
guest allocates. `compiler-builtins-mem` supplies `memcpy`, `memset` and `memmove`.

The guest also supplies a small runtime:

- **Entry.** The link script places the entry stub first, at `0x8000_0000`. The stub, written with
  `global_asm!` and `.option norelax`, sets `sp` and `gp`, calls the guest's main function and falls
  back to `ebreak`.
- **I/O.** The guest reads inputs and writes outputs through raw pointers to the addresses that the
  memory configuration gives. Output stores are volatile so that the compiler keeps them.
- **Halt.** Main ends with `jolt.success`, and the panic handler with `ebreak`. Follow a halt with
  `loop {}` rather than marking its assembly `noreturn`: the compiler places a trap instruction
  after a `noreturn` block, and `Strict` decoding rejects it.

### Guests built with the upstream Jolt SDK

Upstream Jolt's SDK links a runtime with control and status register instructions that an SDK guest
never executes. To prove such a guest, rebuild it and its standard library without the extensions
that the configuration lacks, keeping the SDK's runtime, and decode it with `DataHoles` so that the
unsupported words stay in memory as data that the run never executes.

## In the code

`binary-jolt-isa` decodes the program text, and `binary-jolt-tracer` runs the guest.
`binary-jolt-xbigint` is a `no_std` crate, usable in a guest, with the Xbigint call words and
moduli. The benchmark guests of `binary-jolt-prover`, with their link script and runtime, are
complete examples.
