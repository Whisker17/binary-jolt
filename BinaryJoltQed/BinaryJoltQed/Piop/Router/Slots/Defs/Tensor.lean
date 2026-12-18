import BinaryJoltQed.Constraints.Run.Defs.Routes
import BinaryJoltQed.Protocol.Routes.Configured
import BinaryJoltQed.Spec.Defs.Admission

/-!
# The lane route tensor with and without crossing loads

A route entry connects one source to one witness column under one selector. The configured
builder in `Protocol.Routes.Configured` omits the Memory entries for loads that cross a word
boundary. When the proof has StraddleLoad records, the verifier includes those entries too.

## Main definitions

* `crossingLoadToggles` gives the Memory entries that depend on StraddleLoad occupancy.
* `canonicalRoutes` gives the five routers their common layout and occupancy.

## Main results

`Statements.lean` states that these routes realize the configured lane witness in both cases.
-/

namespace BinaryJoltQed.Piop.Router.Slots

open BinaryJoltQed.Bytecode (Configuration loadFormForTable storeFormForTable)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (LaneRouter)
open BinaryJoltQed.Protocol.Routes (Context Entry cancelPairs ramResidual rdResidual)

/-- The Memory forms omitted when no StraddleLoad record is present. The selector packs the
three low position bits below the access kind. For a crossing load the form reconstructs
the entire destination value as `RdPreValue` XOR `Inc`. The straddle record checks the two
RAM words.
`crates/binary-jolt-verifier/src/public/routes/builder.rs::Builder::memory` -/
def crossingLoadToggles (configuration : Configuration) (context : Context) : List Entry :=
  configuration.accessKinds.flatMap fun kind =>
    (List.range 8).flatMap fun position =>
      if Protocol.Routes.Configured.skipsLoad configuration kind position then
        let selector := position + 8 * configuration.accessKinds.idxOf kind
        Protocol.Routes.Configured.form configuration context .memory rdResidual selector .NOOP
            ((loadFormForTable configuration kind).getD position []) ++
          Protocol.Routes.Configured.form configuration context .memory ramResidual selector .NOOP
            ((storeFormForTable configuration kind).getD position [])
      else []

/-- The entries that the builder toggles an odd number of times. Only Memory gains entries
when StraddleLoad records are present. Under Zicclsm the Variant router includes both record
counts and the crossing digits in either case (`Protocol.Routes.Configured.crossingToggles`).
`crates/binary-jolt-verifier/src/public/routes/builder.rs::Builder::collect`,
`crates/binary-jolt-verifier/src/public/routes.rs::cancel_even_runs` -/
def routeEntries (configuration : Configuration) (context : Context) (straddleLoad : Bool)
    (router : LaneRouter) : List Entry :=
  if straddleLoad && router == .memory then
    let toggles := Protocol.Routes.Configured.memoryToggles configuration context ++
      crossingLoadToggles configuration context
    cancelPairs (toggles.mergeSort fun first second => first.code ≤ second.code)
  else Protocol.Routes.Configured.canonical configuration context router

/-- The public route tensor of the configured layout. The chunk widths and lowest RAM address
determine the Variant address wires. The presence of StraddleLoad records selects the Memory
forms and determines whether the source table supplies `Inc` at word index two.
`crates/binary-jolt-verifier/src/public/routes.rs::RouteTensors::lane` -/
def canonicalRoutes (configuration : Configuration) (widths : ChunkWidths)
    (lowestAddress : BitVec 64) (straddleLoad : Bool) :
    Constraints.Run.ConfiguredRoutes configuration where
  straddleLoad := straddleLoad
  route router column source selector :=
    (routeEntries configuration ⟨widths, lowestAddress.toNat⟩ straddleLoad router).contains
      ⟨column.val, source.val, selector.val⟩

end BinaryJoltQed.Piop.Router.Slots
