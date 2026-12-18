import BinaryJoltQed.Piop.Composition.Defs.Error
import BinaryJoltQed.Piop.Composition.Configured.Defs.Router
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Scope

/-!
# The arithmetic plan of a header with M records in any configuration in scope

A header with M records has a configuration of RV64IM or RV64IM_Zicclsm.
`Composition.LivePlan` requires mask 3. This plan requires only the scope, and the M check
moves into `Valid.supported` as before.

## Main definitions

* `LivePlan` identifies the plan and placement that admission selected.
* `LivePlan.ofMask` reads a mask-3 plan as a configured plan.
* `LivePlan.layout` and `LivePlan.packing` supply the two readers of the original commitment.

## Main results

The admission lemmas are in `Proofs/Plan.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction Integer Integer.Records Integer.Bridge Spec Verifier.Transcript

variable {shape : Spec.Shape} {inst : Instance shape}

/-- The M branch of a configuration in scope. Admission determines the logical layout
and the physical suffix. The two equalities prevent the prover from choosing either.
This structure is `Composition.LivePlan` with the scope in place of mask 3.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
structure LivePlan (inst : Instance shape) where
  /-- The configuration enables no extension beyond M and Zicclsm. -/
  scope : shape.configuration.InScope = true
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

/-- A mask-3 plan with its mask replaced by the scope it implies. -/
def ofMask (live : Composition.LivePlan inst) : LivePlan inst :=
  ⟨inScope_of_mask live.mask, live.plan, live.integer, live.sparse, live.selected, live.placed,
    live.recovered⟩

variable (live : LivePlan inst)

-- CHECK: crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic
/-- The public conditions needed to read the logical bits from the original sheets.
The fields are those of `Composition.LivePlan.Valid`.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
structure Valid : Prop where
  /-- M is the only enabled advice family. -/
  supported : shape.configuration.m = true ∧ shape.configuration.zbc = false ∧
    shape.configuration.xgf128 = false ∧ shape.configuration.xkeccak = false ∧
    shape.configuration.xbigint = false
  /-- Each logical class uses its header count. -/
  census : ∀ opcode : MOpcode, live.sparse.layout.counts opcode =
    inst.header.integerCount opcode.index
  /-- The machine and arithmetic argument have the same active ranks. -/
  population : inst.witnessGeometry.integerLive = live.sparse.layout.counts
  /-- The machine and sparse verifier use the same reserved class capacities.
  `crates/binary-jolt-arith/src/family/capacity/maps.rs::Reserved::bind` -/
  reservation : inst.witnessGeometry.integerCapacity = live.sparse.layout.capacities
  /-- The placement can hold every active record. -/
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

/-- The ranks after the last active rank hold padding. The rectangle list drops just the
port prefix, as in `Composition.LivePlan.packing`.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::m_rects` -/
def packing (valid : live.Valid) : (live.layout valid).Packing :=
  ⟨shape.registration, shape.logKRam, inst.finalPc, shape.records,
    decide ((∑ opcode, shape.placement.integerCapacity opcode) ≠ live.integer.ranks),
    live.integer.inWord, live.integer.pointerChunks, shape.placement.rects.drop
      (Spec.StraddleFamily.all.flatMap inst.header.straddlePrefix).length,
    fun opcode => (valid.census opcode).symm⟩

end LivePlan

end BinaryJoltQed.Piop.Composition.Configured
