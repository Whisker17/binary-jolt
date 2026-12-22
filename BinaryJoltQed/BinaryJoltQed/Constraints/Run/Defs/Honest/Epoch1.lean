import BinaryJoltQed.Constraints.Run.Defs.Honest
import BinaryJoltQed.Piop.Straddle.Defs.Family

/-!
# Configured whole runs: the epoch-1 crossing classes

Epoch 1 splits each crossing family into public classes, one per straddling pair of access kind
and byte offset in `Family::pairs` order: 26 load classes and 11 store classes. The prover counts
the crossings of each class separately, including the discarded loads `LOAD2_X0`, `LOAD4_X0` and
`LOAD8_X0` of a load to `x0`, and declares one header entry per class.

This file defines the class of a crossing access, the number of crossings of one class in a run,
and the honest witness whose crossing records carry the class of their cycle. The epoch-5
definitions in `Constraints/Run/Defs/Honest.lean` stay in place until their consumers switch.

## Main definitions

* `LoadOp.discardKind`, `Instr.accessKind`: the access kind that the row of a load or store
  selects, with the discard kind of a load to `x0`.
* `StraddleRecord.pair`: the class of a straddle record.
* `pairFamily`, `familyPairs`: the family of a class and the classes of a family.
* `crossingPair`, `crossingClassCount`: the class of a crossing access and the run-derived count
  of one class.
* `Epoch1.HonestEncoding`: the honest witness, with every crossing record in its cycle's class.

## Main statements

`Spec/Proofs/Counts/Classes.lean` sums the class counts to the family counts and counts the
records of each class in an honest witness.
-/

namespace BinaryJoltQed.Rv64i

open BinaryJoltQed.Bytecode

/-- The discard kind of a load whose destination is `x0`: `LOAD2_X0`, `LOAD4_X0` or `LOAD8_X0` by
width. A byte load to `x0` becomes `LOAD1_X0`, which has no access kind; it cannot cross a word.
`crates/binary-jolt-arith/src/variant.rs::Variant::with_rd_x0` -/
def LoadOp.discardKind : LoadOp → Option AccessKind
  | .lb | .lbu => none
  | .lh | .lhu => some .LOAD2_X0
  | .lw | .lwu => some .LOAD4_X0
  | .ld => some .LOAD8_X0

/-- The access kind of the row of a load or store, `none` for every other instruction. A load
to `x0` selects its discard kind. The row exposes a discard kind only under Zicclsm, and only a
crossing access under Zicclsm reads this kind.
`crates/binary-jolt-arith/src/variant.rs::Variant::with_rd_x0`,
`crates/binary-jolt-arith/src/decode.rs::line` -/
def Instr.accessKind : Instr → Option AccessKind
  | .load loadOp rd _ _ => if rd = 0 then loadOp.discardKind else some loadOp.accessKind
  | .store storeOp _ _ _ => some storeOp.accessKind
  | _ => none

/-- The class of a straddle record: its access kind and byte offset.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_class` -/
def StraddleRecord.pair (record : StraddleRecord) : Piop.Reduce.Ports.StraddlePair :=
  ⟨record.kind, record.offset⟩

end BinaryJoltQed.Rv64i

namespace BinaryJoltQed.Constraints.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Rv64i.StraddleRecord (recordsAt)
open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Piop.Reduce.Ports (StraddlePair)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

/-- The family of a class: `store` for a store kind, `load` otherwise. -/
def pairFamily (pair : StraddlePair) : StraddleFamily :=
  if pair.kind.isStore then .store else .load

/-- The classes of a family in class order.
`crates/binary-jolt-arith/src/straddle.rs::Family::pairs` -/
def familyPairs : StraddleFamily → List StraddlePair
  | .load => Piop.Straddle.Family.load.pairs
  | .store => Piop.Straddle.Family.store.pairs

/-- The class of instruction `i` in state `σ` of window `w`, when its access crosses a word: the
row's access kind with the byte offset `off` that `Window.locate` returns, where
$\mathit{off}+\mathit{width}>8$. Other instructions and accesses give `none`.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_class` -/
def crossingPair {K : ℕ} (w : Window K) (σ : State K) (i : Instr) : Option StraddlePair :=
  let classOf := fun (address : Word) (width : ℕ) =>
    match w.locate address width with
    | some (_, off) =>
      if 8 < off + width then i.accessKind.map fun kind => ({ kind, offset := off } : StraddlePair)
      else none
    | none => none
  match i with
  | .load op _ rs1 imm => classOf (σ.read rs1 + sext imm) op.width
  | .store op _ rs1 imm => classOf (σ.read rs1 + sext imm) op.width
  | _ => none

/-- The number of cycles below `T` of the run of `prog` from `σ₀` whose access crosses a word
in class `pair`. Discarded loads count in their own classes.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_counts` -/
def crossingClassCount {K : ℕ} (prog : Program) (w : Window K) (σ₀ : State K) (T : ℕ)
    (pair : StraddlePair) : ℕ :=
  ((List.range T).filter fun j =>
    ((run prog w j σ₀).bind fun σ => (prog σ.pc).bind (crossingPair w σ)) = some pair).length

/-- The honest epoch-1 witness of the run of `prog` from `σ₀` over `T` cycles: the epoch-5 honest
witness, whose crossing records also carry the class of their cycle's access. The prover places
each record in the tile of its class.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_class` -/
structure Epoch1.HonestEncoding (cfg : Configuration) (encode : IntegerEncoder)
    (widths : ChunkWidths) (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (prog : Program) (w : Window (2 ^ logKRam widths)) (σ₀ : State (2 ^ logKRam widths))
    (T : ℕ) (table : Fin T → Fin 256 → Bool) (straddle : List StraddleRecord)
    (integer : List MRecord) :
    Prop extends BinaryJoltQed.Constraints.Run.HonestEncoding cfg encode widths pub prog w σ₀ T
      table straddle integer where
  /-- Every straddle record naming a crossing cycle has the class of that crossing. -/
  classes : ∀ (j : Fin T) (σ : State (2 ^ logKRam widths)) (i : Instr) (pair : StraddlePair),
    run prog w j.val σ₀ = some σ → prog σ.pc = some i → crossingPair w σ i = some pair →
    ∀ record ∈ recordsAt straddle j.val, record.pair = pair

end BinaryJoltQed.Constraints.Run
