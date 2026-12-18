import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Hosted.Members
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.RegisteredFront
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Selection
import BinaryJoltQed.Piop.Integer.Proofs.PreparedEndpoints

/-!
# Registering the actual output of the hosted sparse checks

The original split precedes the sparse members. All sign-extension claims come
before the direct native keys and flags. Position normalization comes last.
The comparison of lists includes the points, weights and reported values.

## Main definitions

* `HostedSparse.claims` is the arithmetic stage's registration.
* `HostedSparse.openings` extracts the sparse openings for the record bridge.

## Main results

* `hosted_endpoints` identifies the entire ordered list of primitive endpoints.
* `registered_host` attaches those endpoints to the original commitment.
* `LiveBatches.hosted_registration` gives the list checked by a live cycle batch.
* `LiveBatches.hosted_coverage` transfers coverage to the original front's output language.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Hosted Records Verifier.Transcript
open private wirePrefix from BinaryJoltQed.Piop.Integer.Proofs.Endpoint.Batch

namespace HostedProofs

/-- Advice claims disappear on routing, whether filtered before or after conversion. -/
private theorem native_only (claims : List MEndpoint) :
    (MEndpoints.ofList claims).native.filterMap primitive = claims.filterMap primitive := by
  induction claims with
  | nil => rfl
  | cons claim claims ih =>
    change (claims.filter _).filterMap primitive = _ at ih
    cases route : claim.source.router <;>
      simp only [MEndpoints.ofList, List.filter_cons, route, Option.isSome_some, Option.isSome_none,
        Bool.false_eq_true, ↓reduceIte, List.filterMap_cons, ih]
    simp [primitive, route]

/-- The weight and the reported value of every routed leaf come from the original split. -/
private theorem leaves (stage : IntegerStage) (split : stage.Split) :
    (frontEndpoints stage (stage.originalWeight split) split.values.1).native.filterMap primitive =
      nativeEndpoints stage split := by
  rw [frontEndpoints, native_only, List.filterMap_filterMap, nativeEndpoints]
  congr 1
  funext piece
  cases source : stage.catalogue.entry piece with
  | mk opcode key => cases key with
    | word field => cases field <;> rfl
    | flag field => cases field <;> rfl
    | quotient | gap => rfl

/-- Sign-extension points come from the prologue even on blocks with no hosted member. -/
private theorem signs (shape : SparseShape) (draws : Fin shape.drawCount → F128) :
    (Integer.signEndpoints shape draws).filterMap primitive =
      (List.finRange shape.blocks.length).flatMap fun index =>
        signEndpoints shape draws index.val (shape.blocks.get index) := by
  have scan : shape.blocks.zipIdx = (List.finRange shape.blocks.length).map
      (fun index => (shape.blocks.get index, index.val)) := by
    apply List.ext_getElem <;> simp [List.getElem_zipIdx]
  rw [Integer.signEndpoints, scan, List.filterMap_map, List.filterMap_filterMap,
    List.filterMap_eq_flatMap_toList]
  apply List.flatMap_congr
  intro index _
  simp only [Function.comp_def, signEndpoints]
  cases sign : (shape.blocks.get index).opcode.integerClass.signExtension with
  | none => rfl
  | some bit =>
    simp [sparseEndpoint, primitive, MSource.router, RecordSource.router, CycleSource.sourceId]

variable {front : CommittedFront} {split : front.stage.Split}
    (host : HostedSparse front.stage split)

/-- Every hosted block has a report before the optional auxiliary output. A single
input suffices for comparing shapes, since the member list is fixed for all inputs. -/
theorem reports_fit :
    (sparseBlocks (front.stage.sparseShape split)).length ≤ host.reports.length := by
  let data : front.stage.extended.Data := ⟨fun _ _ _ => false, fun _ => false⟩
  let shape := front.stage.sparseShape split
  have reads := Endpoints.readsBlocks shape front.stage data rfl
  have paired := wirePrefix host.output.1 front.stage.plan _ shape
    (front.stage.sourcesForSparse shape data) (front.stage.prologueOutput split host.prologue).2
    reads (front.stage.sparseInput split)
  dsimp only at paired
  rw [(host.represents.2 data).2] at paired
  have size := paired.length_eq
  rw [List.length_take, List.length_ofFn] at size
  rw [HostedSparse.reports, List.length_ofFn]
  exact size.le.trans (min_le_right _ _)

/-- The reports contribute each comparison or decoder at its own suffix of the joint
point and at the index fixed by all preceding members. -/
theorem sparse_claims :
    (sparseEndpoints (nativeShape := host.nativeShape) (front.stage.sparseShape split)
      host.draws host.batch host.output).native.filterMap primitive = host.openings.endpoints := by
  let shape := front.stage.sparseShape split
  have keys := member_list host.output.1 Prod.fst direct (direct_eq host.output.1)
    (by
      intro block opening inactive
      simp only [hasReport, Bool.or_eq_false_iff] at inactive
      simp [direct, inactive.1])
    shape.blocks host.reports (reports_fit host)
  have digits := member_list host.output.1 Prod.snd positions (positions_eq host.output.1)
    (by
      intro block opening inactive
      simp only [hasReport, Bool.or_eq_false_iff] at inactive
      simp [positions, inactive.1, inactive.2])
    shape.blocks host.reports (reports_fit host)
  rw [sparseEndpoints, native_only, List.filterMap_append, List.filterMap_append, signs]
  exact congrArg₂ List.append (congrArg (List.append _) keys) digits

/-- The source indices only route the claims. No coefficient or value changes. -/
theorem registered_list {bundle : OracleBundle} {view : BridgeView bundle}
    {plan : CyclePlan view} {claims : MEndpoints} (order : EndpointOrder plan claims) :
    List.ofFn order.registration.endpoint = claims.native.filterMap primitive := by
  have entry (index : Fin claims.native.length) :
      primitive (claims.native.get index) = some (order.registration.endpoint index) := by
    rw [primitive, order.source]
    rfl
  conv_rhs => rw [← List.ofFn_get claims.native, List.ofFn_eq_map, List.filterMap_map]
  simp only [Function.comp_def, entry, List.ofFn_eq_map]
  rw [← List.filterMap_eq_map]
  rfl

end HostedProofs

open HostedProofs

variable {bundle : OracleBundle} {view : BridgeView bundle} (context : FrontOn view)
  (split : context.front.stage.Split) (host : HostedSparse context.front.stage split)

-- CHECK: crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::register
-- uses the points from `verify_outer_stream`. `reports_fit` identifies the
-- report prefix. `sparse_claims` checks both tensor weights and public padding.
/-- Each registered primitive claim is exactly the one passed by the arithmetic stage. -/
theorem hosted_endpoints :
    host.claims.native.filterMap primitive =
      (context.witness split).endpoints context.front.stage split host.openings := by
  rw [HostedSparse.claims, IntegerStage.endpoints, MEndpoints.append, List.filterMap_append,
    leaves, sparse_claims]
  rfl

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
-- uses the same front. `IntegerStage.prepared_sources` supplies the read order, and
-- `hosted_endpoints` supplies all primitive claims from that batch.
/-- Registration with the stage's actual source indices gives the bridge registration
for these openings, on the original sheets and the original auxiliary payload. -/
theorem registered_host (increment : Bool) :
    ∃ plan : CyclePlan view, ∃ order : EndpointOrder plan host.claims,
      plan.hasIncrement = increment ∧
      (MachineProofs.withEndpoints context order.registration.toSourceOrder plan.prepared).Registered
        split host.openings := by
  let stage := context.front.stage
  let shape := stage.sparseShape split
  let data : stage.extended.Data := ⟨fun _ _ _ => false, fun _ => false⟩
  have prepared : host.claims.sources.map CycleSource.sourceId = view.composition :=
    (stage.prepared_sources data split shape (stage.sparseInput split) host.draws host.batch
      host.nativeShape host.output rfl host.represents).trans context.planned.symm
  obtain ⟨plan, _, hasIncrement, ⟨order⟩⟩ := (endpoint_order_exists stage split shape host.draws
    host.batch host.nativeShape host.output view increment).mp prepared
  exact ⟨plan, order, hasIncrement, rfl, (registered_list order).trans
    (hosted_endpoints context split host)⟩

-- CHECK: crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream
-- passes the reports to `SparsePrologue::register`. `registered_host` constructs the live
-- registration for each output of the represented sparse batch.
/-- A live cycle batch checks the primitive endpoints of its own arithmetic output in order. -/
theorem LiveBatches.hosted_registration (live : LiveBatches bundle) :
    List.ofFn live.cycles.view.registration.endpoint = live.hosted.claims.native.filterMap primitive :=
  live.registered.2.trans (hosted_endpoints live.context live.split live.hosted).symm

-- CHECK: crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream
-- uses the original prologue statement, split, draws and hosted reports. `registered_host`
-- builds the registration. `pointer_identities_iff` and `selected_chunks` supply the row checks.
/-- Coverage authenticates the native leaves and sparse reports on the original commitment.
The preceding statement is the one retained by this prologue. The decoder, advice and
auxiliary checks remain separate because they do not use the native cycle router. -/
theorem LiveBatches.hosted_coverage (live : LiveBatches bundle) (data : bundle.Data)
    (hot : live.cycles.view.pointer.OneHot live.cycles.view.live data)
    (positions : Protocol.PositionSelected (fieldTable (live.cycles.view.trace data)))
    (selected : BytecodeSelected live.cycles.view data) :
    let stage := live.context.front.stage
    let earlier := (stage.prologueOutput live.split live.hosted.prologue).1.1
    let output := live.context.data data
    let bits := stage.bits output.1
    let claims := stage.claims live.split
    let view := live.cycles.view
    (((view.registration.endpointValues, data) ∈ coverageInputLanguage view ∧
      (earlier, output.1) ∈ stage.carried ∧
      (∀ claim ∈ claims.decoder, claim.Holds bits) ∧
      (∀ claim ∈ claims.normalized.advice, claim.Holds bits) ∧
      (∀ level, (claims.normalized.auxiliary level).HoldsOnTable (stage.levels.tablesOf output.2 level))) ↔
      ((earlier, live.split), output) ∈ stage.outputLanguage ∧
        live.hosted.openings.NativeHolds ((live.context.witness live.split).sources data) ∧
        MembershipHolds view data) :=
  (MachineProofs.endpoint_registration_iff.2 live.cycles.view live.context live.split
    live.hosted.openings data
    (live.context.front.stage.prologueOutput live.split live.hosted.prologue).1.1
    live.registered hot positions selected).2

end BinaryJoltQed.Piop.Integer.Bridge
