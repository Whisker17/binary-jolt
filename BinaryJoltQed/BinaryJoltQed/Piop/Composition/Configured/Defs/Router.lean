import BinaryJoltQed.Piop.Composition.Defs.Links

/-!
# The router terminal for every configuration in scope

The Memory router reads two word-index bits under Zicclsm and one bit without it.
`Composition.routerTerm` always weights the Memory words by the two slots 9 and 10. Without
Zicclsm, slot 10 belongs to no Memory source, and that weight adds a wrong factor.
The configured terminal uses `memberOutput` in that case, whose Memory weight reads slot 9 only.

## Main definitions

* `routerTerm` selects the Memory terminal by the Zicclsm flag.
* `routers` is `Composition.routers` with the configured terminal.
* `nativeRouter` is `Composition.nativeRouter` with the configured routers.

## Main results

`Proofs/Agreement.lean` shows that each definition agrees with the original under Zicclsm.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction Protocol Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Reduce.Ports

variable {admitted : Admitted} {bundle : OracleBundle}

-- CHECK: crates/binary-jolt-verifier/src/public/routes.rs::RouterSlots::word_bits
/-- The terminal of one router at the configured word width.
Under Zicclsm this is `Composition.routerTerm`, which weights three Memory words by slots 9 and 10.
Without Zicclsm the Memory router has two source words and one word bit at slot 9.
Its terminal is then `memberOutput`, which also omits the increment word.
No crossing family exists without Zicclsm, and Rust omits the increment in that case as well.
`crates/binary-jolt-verifier/src/public/routes.rs::RouterSlots::word_bits`,
`crates/binary-jolt-verifier/src/claims/router_cycle.rs::RouterCycleMemorySymbolic` -/
def routerTerm (zicclsm : Bool) {advice load store : Bool} (slot : Fin 17 → F128)
    (values : CycleValues advice load store) (index : Fin 5) : F128 :=
  if zicclsm = false ∧ index = 2 then memberOutput slot values.base index
  else Composition.routerTerm slot values index

variable (native : Memory.Bytecode.NativeConfiguration admitted)
  (trace : bundle.Data → BitTable admitted) (records : bundle.Data → List Rv64i.StraddleRecord)
  (input : Input admitted) (load : Bool)

/-- The five native members with the terminal of the configured Memory width.
The members, openings and outputs are those of `Composition.routers`.
`crates/binary-jolt-verifier/src/stages/router/cycles/mod.rs::RouterCyclesBatchSumchecks` -/
def routers (advice store : Bool) (phase : Option LinkPhase) :
    NativeBatch admitted ⟨bundle, trace⟩ Unit phase :=
  { Composition.routers native trace records input load advice store phase with
    terminal := fun _ point values index =>
      Protocol.eq input.outerCyclePoint point *
        routerTerm native.configuration.zicclsm input.slotPoint values index }

variable (geometry : PortGeometry) (tables : bundle.Data → PortTables geometry)

/-- The native routers and the crossing links of `Composition.nativeRouter`.
Only the router terminal changes.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links` -/
def nativeRouter (advice : Bool) :
    NativeConfiguration admitted ⟨bundle, trace⟩ Unit (linkPhase geometry) :=
  { Composition.nativeRouter geometry native trace records tables input advice with
    batch := routers native trace records input (geometry.occupied .load) advice
      (geometry.occupied .store) (linkPhase geometry) }

end BinaryJoltQed.Piop.Composition.Configured
