import BinaryJoltQed.Spec.Defs.Header.Decoded
import BinaryJoltQed.Spec.Defs.Machine.Epoch1

/-!
# The public index of an epoch-1 execution

The shape retains the ordered record block, including count words for idle classes. The
registration and dimensions fix the public parameters. The selected placement fixes the
committed sheets. A final PC completes the header for an individual statement.

## Main definitions

* `Shape.header`, `Shape.bitzPlan` and `Shape.Sheets` give the header and shape-wide indices.
* `Shape.Placed` and `Shape.frame` isolate record and placement checks from statement checks.
* `PlacedHeader.shape` forgets the PC. `Shape.ofProof` projects the typed decoder's fields.

## Main results

`Spec/Proofs/Instance/DecodedEpoch1.lean` proves the round trip and the reservation branches.
-/

namespace BinaryJoltQed.Spec.Epoch1

open Bytecode Verifier

/-- Public parameters shared by all final PCs. The placement is checked by `Shape.Placed`.
`crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read` -/
structure Shape where
  /-- The complete registration, including configuration and domain bounds. -/
  registration : Full.Epoch1.Registration
  /-- Trace exponent. -/
  logT : ℕ
  /-- RAM word-address exponent in its header representation. -/
  logKRam : UInt8
  /-- Padded program-table exponent. -/
  logKBytecode : ℕ
  /-- The original entries in wire order, with capacities and optional live counts. -/
  records : Full.Epoch1.RecordEntries
  /-- Joint address widths, sheet exponent, integer layout and ordered rectangles. -/
  placement : Placement

namespace Shape

variable (s : Shape)

/-- The registration fixes the instruction set. -/
abbrev configuration : Configuration := s.registration.configuration

/-- Supply the one header field that varies between statements of this shape. -/
def header (pc : UInt64) : Header s.configuration s.logT :=
  ⟨s.logKRam, pc, s.records⟩

/-- The reservation vector includes idle classes and gives absent classes zero capacity. -/
def integerCapacity (i : Fin mClassCount) : ℕ := s.records.capacityOf (.m i)

/-- Recompute the plan from capacities, before installing the live counts.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
def bitzPlan : Option BitzPlan := selectedPlan s.integerCapacity

/-- The widths selected jointly with the record layout. -/
def widths : Protocol.Layout.ChunkWidths := s.placement.widths s.logKBytecode s.logKRam.toNat

/-- The common domain of the committed bits, including all additional sheets. -/
abbrev Sheets := Fin (2 ^ s.placement.logSheets) → Fin (2 ^ s.logT) → Fin 256 → Bool

/-- Exactly the two checks carried by a placed header. Statement checks, including
the validity of a specific final PC, remain separate. -/
def Placed : Prop :=
  recordsAdmitted s.registration s.logT s.records = true ∧
    ∀ pc, PlacementAdmitted s.registration (s.header pc) s.logKBytecode s.placement

/-- Restore a placed header at the statement's PC without another placement search. -/
def frame (h : s.Placed) (pc : UInt64) : PlacedHeader :=
  ⟨s.registration, s.logT, s.logKBytecode, s.header pc, s.placement, h.1, h.2 pc⟩

/-- Project a typed execution with a proposed placement. The decoder supplies the record
block. Placement, sheet agreement and registration checks are separate obligations. -/
def ofProof {dimensions : Dims} {scheme : CommitmentScheme}
    (registration : Full.Epoch1.Registration)
    (proof : DecodedExecution registration.configuration dimensions scheme)
    (placement : Placement) : Shape :=
  ⟨registration, dimensions.logT, dimensions.logKRam.toUInt8, dimensions.logKBytecode,
    proof.records, placement⟩

end Shape

/-- Forget the PC and retain all other public indices of this very placement. -/
def PlacedHeader.shape (f : PlacedHeader) : Shape :=
  ⟨f.registration, f.logT, f.header.logKRam, f.logKBytecode, f.header.records, f.placement⟩

end BinaryJoltQed.Spec.Epoch1
