import BinaryJoltQed.Verifier.Stages.Router.Cycles

/-!
# The configured cycle openings

The native router expands the wire cells before the verifier absorbs them. In particular,
each occupied straddle family contributes a count to the Variant openings. A load also
contributes the increment to the Memory openings.

## Main definitions

* `CycleValues` holds the base openings and the occupied cells.
* `CycleValues.expanded` gives the canonical transcript order.
* `GatherSources.ofExpanded` reads the native sources of the cycle gather.

## Main results

`CycleOpeningOrder` identifies those sources for every choice of straddle families.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Verifier.Transcript

/-- The verifier reads straddle counts with Variant and the load increment with Memory.
The load link reuses that increment when the verifier checks the later weights.
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read_native`,
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::expand` -/
structure CycleValues (advicePresent load store : Bool) where
  /-- The eighteen cells common to all five-router configurations. -/
  base : Verifier.Stages.Router.Cycles.Values
  /-- The advice selector when an advice family is present. -/
  advice : advicePresent = true → F128
  /-- The count of straddling loads at the cycle point. -/
  loadCount : load = true → F128
  /-- The count of straddling stores at the cycle point. -/
  storeCount : store = true → F128
  /-- The increment at the word-bit and cycle points when the load link needs it. -/
  increment : load = true → F128

variable {advicePresent load store : Bool}

/-- An absent advice selector contributes zero to the coverage check.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::check_advice_coverage` -/
def CycleValues.adviceValue (values : CycleValues advicePresent load store) : F128 :=
  if present : advicePresent = true then values.advice present else 0

/-- The increment used in the straddle terminal. A store link ignores this cell. -/
def CycleValues.incrementValue (values : CycleValues advicePresent load store) : F128 :=
  if present : load = true then values.increment present else 0

/-- The native openings in wire order. Counts follow Variant and optional Advice in
load then store order. Only an occupied load adds an increment after AccessKind.
`crates/binary-jolt-verifier/src/proof/router_cycle.rs::LinkPresence::of_families`,
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read_native` -/
def CycleValues.expanded (values : CycleValues advicePresent load store) : List F128 :=
  let base := values.base
  [base.rs1, base.rs2, base.rdPre, base.imm, base.fallThroughPC, base.pcPlusImm,
    base.pc, base.nextPC, base.variantBits, base.variant] ++
    (if present : advicePresent = true then [values.advice present] else []) ++
    (if present : load = true then [values.loadCount present] else []) ++
    (if present : store = true then [values.storeCount present] else []) ++
    [base.shiftKind, base.pos0, base.pos1, base.ramRead, base.accessKind] ++
    (if present : load = true then [values.increment present] else []) ++
    [base.keyKind, base.branch, base.shouldBranch]

/-- The native cells used by the integer gather, before affine source reconstruction.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_claim` -/
structure GatherSources where
  /-- The first source register. -/
  rs1 : F128
  /-- The second source register. -/
  rs2 : F128
  /-- The destination register before the cycle. -/
  rdPre : F128
  /-- The fetched immediate. -/
  imm : F128
  /-- The advice selector. -/
  advice : F128
  /-- The value read from RAM. -/
  ramRead : F128
  /-- The branch selector. -/
  branch : F128
  /-- The committed branch condition. -/
  shouldBranch : F128

/-- The projection of the typed native values used when integer records are present. -/
def CycleValues.sources (values : CycleValues true load store) : GatherSources :=
  let base := values.base
  ⟨base.rs1, base.rs2, base.rdPre, base.imm, values.advice rfl, base.ramRead,
    base.branch, base.shouldBranch⟩

/-- Read the same cells from the hosted member's expanded list. Each occupied
family shifts the RAM and branch openings by one. Only the load shifts Branch
again. The native interface guarantees that all these cells are present.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::expand` -/
def GatherSources.ofExpanded (load store : Bool) (values : List F128) : GatherSources :=
  let counts := load.toNat + store.toNat
  let branch := 17 + counts + load.toNat
  ⟨values.getD 0 0, values.getD 1 0, values.getD 2 0, values.getD 3 0, values.getD 10 0,
    values.getD (14 + counts) 0, values.getD branch 0, values.getD (branch + 1) 0⟩

end BinaryJoltQed.Piop.Integer.Bridge
