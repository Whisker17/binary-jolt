module

public import Mathlib.Data.Nat.Notation

/-!
# Protocol tables: public rows

The public rows `PublicRows` with their geometric PCs `PublicRows.pc` and `PublicRows.ft`, the PC
range condition `PublicRows.PcRangeFits` and the checked final row `PublicRows.finalRow`. This
module holds definitions only. `Protocol/Tables/Public.lean` proves their facts, and runtime
definitions such as `Protocol/Defs/Bytecode.lean` import this module instead of that one.
-/

@[expose] public section

namespace BinaryJoltQed.Protocol.Tables

/-- The public tables and statement, for RAM exponent `a` and bytecode exponent `b`. The bytecode
fields are indexed by the row `k < 2^b`. On an invalid row every field is zero (`false`), while
`PublicRows.pc` and `PublicRows.ft`, defined from `pcBase`, stay geometric on every row. Selector
fields are indicator vectors over their selector bits. `variant k q` is $[q=v_k]$ on six bits.
`shiftKind`, `accessKind` and `keyKind` are the kind indicators on 3, 4 and 3 bits. `rs1Ra k u`,
`rs2Ra k u` and `rdWa k u` are $[u=\mathrm{rs1}_k]$, $[u=\mathrm{rs2}_k]$ and $[u=\mathrm{rd}_k]$ on
five register bits. Rust: `Configuration::selector`, `KindSelector`, `Codec`,
`BytecodeWeights::row_parts` (`crates/binary-jolt-verifier/src/public/bytecode.rs::row_parts`).

For $M_0$, Rust has no single function. `ram_init::evaluate` evaluates the input words
`CheckedInputs::input_words` (`crates/binary-jolt-verifier/src/public/ram_init.rs::evaluate`,
`crates/binary-jolt-verifier/src/public/ram_init.rs::evaluate_words`). Batch `memory.value`
evaluates the image
(`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators`).
The initial claim adds the two
(`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::input_expression`).
-/
structure PublicRows (a b : ℕ) where
  /-- $\mathrm{pc}_{\rm base}$, the PC of row 0 (Rust `Bytecode::pc_base`, `Codec::pc_base`). -/
  pcBase : BitVec 64
  /-- `Imm`: the normalized immediate (zero on invalid rows). -/
  imm : Fin (2 ^ b) → BitVec 64
  /-- `PCImm`: $\mathrm{pc}_k+\mathrm{imm}_k$ if the codec reads the target, $\mathrm{pc}_k$
  otherwise (zero on invalid rows). -/
  pcImm : Fin (2 ^ b) → BitVec 64
  /-- `Variant`: $[q=v_k]$ over six selector bits. -/
  variant : Fin (2 ^ b) → Fin (2 ^ 6) → Bool
  /-- `ShiftKind` indicator over 3 bits. -/
  shiftKind : Fin (2 ^ b) → Fin (2 ^ 3) → Bool
  /-- `AccessKind` indicator over 4 bits. -/
  accessKind : Fin (2 ^ b) → Fin (2 ^ 4) → Bool
  /-- `KeyKind` indicator over 3 bits. -/
  keyKind : Fin (2 ^ b) → Fin (2 ^ 3) → Bool
  /-- `Branch`: the row is a conditional branch. -/
  branch : Fin (2 ^ b) → Bool
  /-- `Store`: the row is a store. -/
  store : Fin (2 ^ b) → Bool
  /-- `Rs1Ra`: $[u=\mathrm{rs1}_k]$ on five register bits. -/
  rs1Ra : Fin (2 ^ b) → Fin (2 ^ 5) → Bool
  /-- `Rs2Ra`: $[u=\mathrm{rs2}_k]$ on five register bits. -/
  rs2Ra : Fin (2 ^ b) → Fin (2 ^ 5) → Bool
  /-- `RdWa`: $[u=\mathrm{rd}_k]$ on five register bits. -/
  rdWa : Fin (2 ^ b) → Fin (2 ^ 5) → Bool
  /-- $\mathrm{Valid}[k]$: the row is a valid text row. -/
  valid : Fin (2 ^ b) → Bool
  /-- $M_0[k]$: the initial RAM word at word index `k < 2^a`. -/
  initialRam : Fin (2 ^ a) → BitVec 64
  /-- $\mathrm{IoMask}[k]=[k\in I]$. -/
  ioMask : Fin (2 ^ a) → Bool
  /-- $\mathrm{ValIo}[k]$: the word prescribed by the statement on $I$, zero outside. -/
  valIo : Fin (2 ^ a) → BitVec 64
  /-- The entry PC $\mathrm{entry}$. -/
  entry : BitVec 64
  /-- The declared final PC $\mathrm{final}$. -/
  final : BitVec 64

namespace PublicRows

variable {a b : ℕ} (pub : PublicRows a b)

/-- `PC`: $\mathrm{pc}_k=\mathrm{pc}_{\rm base}+4k$ modulo $2^{64}$ on every row, valid or not.
Rust's `BytecodeWeights::geometry` (`public/bytecode.rs::geometry`) first checks `PcRangeFits`. -/
def pc (k : Fin (2 ^ b)) : BitVec 64 := pub.pcBase + BitVec.ofNat 64 (4 * k.val)

/-- `FT`: $\mathrm{ft}_k=\mathrm{pc}_k+4$ on every row, modulo $2^{64}$ (Rust
`geometry` at base $\mathrm{pc}_{\rm base}/4+1$). -/
def ft (k : Fin (2 ^ b)) : BitVec 64 := pub.pc k + 4#64

/-- The PC range fits: the alignment and no-wrap part of Rust's `Bytecode::check_aperture`
(`crates/binary-jolt-arith/src/bytecode/table.rs::check_aperture`). `BytecodeReadAddress::new`
receives the final PC as an argument. It runs this check before it computes the final PC's row
index (`stages/memory/bytecode/bytecode_read.rs::new`). The check asks that
$\mathrm{pc}_{\rm base}$ is 4-aligned and that the $2^b$ rows end at or below $2^{64}$. Then `pc`
does not wrap. `check_aperture` also bounds the extent by $2^b$, which `PublicRows` does not record. -/
structure PcRangeFits : Prop where
  /-- `PcAlignment`: $4\mid\mathrm{pc}_{\rm base}$. -/
  aligned : pub.pcBase.toNat % 4 = 0
  /-- `BaseOverflow`: $\mathrm{pc}_{\rm base}+4\cdot2^b\le2^{64}$. -/
  fits : pub.pcBase.toNat + 4 * 2 ^ b ≤ 2 ^ 64

/-- The checked final row $f=(\mathrm{final}-\mathrm{pc}_{\rm base})/4$ that the halt check
`FinalRowHalts` uses, Rust `check_final_pc`
(`crates/binary-jolt-verifier/src/statement.rs::check_final_pc`). It is `none` if
$\mathrm{final}$ is not 4-aligned (`FinalPcMisaligned`), lies below $\mathrm{pc}_{\rm base}$
(`FinalPcBelowBase`) or gives $f\ge2^b$ (`FinalPcPastRange`), and `some f` otherwise. The extent check `FinalPcPastExtent`
runs only when `Configuration::ap()` holds, which is false for `rv64i`. Rust stores this one
index (`stages/memory/bytecode/bytecode_read.rs::new`) and uses it for the halt check
(`stages/memory/bytecode/verify.rs::check_public_halt`) and for `EqFinal`
(`stages/memory/bytecode/bytecode_read.rs::eq_final`). -/
def finalRow : Option (Fin (2 ^ b)) :=
  if h : pub.final.toNat % 4 = 0 ∧ pub.pcBase.toNat ≤ pub.final.toNat ∧
      (pub.final.toNat - pub.pcBase.toNat) / 4 < 2 ^ b then
    some ⟨(pub.final.toNat - pub.pcBase.toNat) / 4, h.2.2⟩
  else none

end PublicRows

end BinaryJoltQed.Protocol.Tables
