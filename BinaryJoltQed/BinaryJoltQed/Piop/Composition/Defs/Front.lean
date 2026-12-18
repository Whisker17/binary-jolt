import BinaryJoltQed.Piop.Composition.Defs.Flow
import BinaryJoltQed.Piop.Composition.Defs.Witness
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.CommittedFront
import BinaryJoltQed.Piop.Integer.Defs.Single
import BinaryJoltQed.Piop.Integer.Records.Defs.Selected

/-!
# The arithmetic plan of a live header

The record rectangles follow the straddle families in the original commitment. The exponent
schedule and the order of the primitive sources come from the same plan as those records.

## Main definitions

* `LivePlan` identifies the plan and the placement selected by the verifier.
* `LivePlan.layout` and `LivePlan.packing` supply the two readers of the original commitment.
* `witnessInterface` evaluates the commitment in column, cycle and sheet order.

## Main results

The admission lemmas are in `Proofs/Front.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Integer Integer.Records Integer.Bridge Spec Verifier.Transcript

/-- The query interface of the original commitment, including the records on growth sheets.
`crates/binary-jolt-verifier/src/verifier/commitments.rs::commitment_geometry` -/
@[reducible] def witnessInterface (shape : Spec.Shape) : OracleInterface (Witness shape) where
  Query := (Fin 8 → F128) × (Fin shape.logT → F128) × (Fin shape.placement.logSheets → F128)
  spec := ((Fin 8 → F128) × (Fin shape.logT → F128) ×
    (Fin shape.placement.logSheets → F128)) →ₒ F128
  answer witness query :=
    multilinearAt query.2.2 fun sheet => multilinearAt query.2.1 fun cycle =>
      multilinearAt query.1 fun column => boolField (witness sheet cycle column)

/-- The original oracle by itself, after removing the empty input bundle. -/
abbrev original (shape : Spec.Shape) := OracleBundle.of (Witness shape) (witnessInterface shape)

variable {shape : Spec.Shape} {inst : Instance shape}

/-- The live branch of mask 3 (RV64IM_Zicclsm). Admission determines the logical layout
and the physical suffix. The two equalities prevent the prover from choosing either.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
structure LivePlan (inst : Instance shape) where
  /-- Only the machine for RV64IM_Zicclsm enters the composition. -/
  mask : shape.configuration.mask = 3
  /-- The prime source and the levels of the exponent argument. -/
  plan : BitzPlan
  /-- The M part of the original placement. -/
  integer : IntegerPlacement
  /-- The recovered schedule on the logical bits. -/
  sparse : SparsePlan
  /-- Admission selected this plan. -/
  selected : shape.bitzPlan = some plan
  /-- The header allocated this pointer table. -/
  placed : shape.placement.integer = some integer
  /-- The plan binds the live counts to the slots reserved by this header.
  `crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts` -/
  recovered : arithmeticPlan inst.header.integerCapacity inst.header.integerCount plan = some sparse

namespace LivePlan

variable (live : LivePlan inst)

-- CHECK: crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic
-- uses the configuration, census and logical placement chosen at admission.
/-- The public conditions needed to read the logical bits from the original sheets.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
structure Valid : Prop where
  /-- M is the only enabled advice family. -/
  supported : shape.configuration.m = true ∧ shape.configuration.zbc = false ∧
    shape.configuration.xgf128 = false ∧ shape.configuration.xkeccak = false ∧
    shape.configuration.xbigint = false
  /-- Each logical class uses its header count. -/
  census : ∀ opcode : MOpcode, live.sparse.layout.counts opcode =
    inst.header.integerCount opcode.index
  /-- The machine and arithmetic argument have the same live ranks. -/
  population : inst.witnessGeometry.integerLive = live.sparse.layout.counts
  /-- The machine and sparse verifier use the same reserved class capacities.
  `crates/binary-jolt-arith/src/family/capacity/maps.rs::Reserved::bind` -/
  reservation : inst.witnessGeometry.integerCapacity = live.sparse.layout.capacities
  /-- The placement can hold every live record. -/
  capacities : inst.witnessGeometry.Admitted
  /-- The blocks satisfy the public integer layout checks. -/
  admitted : live.sparse.layout.Admitted
  /-- Shared blocks use the dyadic tiles in rank order. -/
  canonical : ∀ width tiles, live.sparse.layout.placement = .shared width tiles →
    tiles = recordTiles live.sparse.layout.counts
  /-- The integer residuals fit the bound used to price prime projection. -/
  bounded : live.sparse.layout.ResidualBounded

/-- The operands and destination are virtual reads from the cycle named by the record.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout` -/
def layout (valid : live.Valid) : ConfiguredLayout :=
  ⟨shape.logT, shape.configuration, valid.supported, inst.admitted.classCounts, inst.witnessGeometry,
    inst.admitted.widths, publicRows inst, live.sparse.layout,
    fun opcode => (valid.census opcode).trans
      ((Spec.classCountsInteger inst.admitted valid.supported.1 opcode.index).trans
        (congrArg (fun header => Spec.Header.integerCount header opcode.index) (Spec.acceptedFields inst).1)).symm,
    valid.population, valid.reservation,
    valid.capacities, valid.admitted, valid.canonical, valid.bounded⟩

/-- The ranks after the last live rank carry padding. The rectangle list drops just the
port prefix, retaining the interleaving choice of the allocator.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::m_rects` -/
def packing (valid : live.Valid) : (live.layout valid).Packing :=
  ⟨shape.registration, shape.logKRam, inst.finalPc, shape.records,
    decide ((∑ opcode, shape.placement.integerCapacity opcode) ≠ live.integer.ranks),
    live.integer.inWord, live.integer.pointerChunks, shape.placement.rects.drop
      (Spec.StraddleFamily.all.flatMap inst.header.straddlePrefix).length,
    fun opcode => (valid.census opcode).symm⟩

end LivePlan

end BinaryJoltQed.Piop.Composition
