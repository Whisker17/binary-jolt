import BinaryJoltQed.Piop.Composition.Proofs.Honest.Endpoints
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Port.Links
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Selectors
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Parameters

/-!
# The port identities before the bytecode draw

The router supplies the first three claims, the decoder supplies the four zero
identities and the two memory batches supply the read and write endpoints.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Verifier.Transcript Reduce.Ports Memory Integer.Bridge Hosted
open private Parameters.unnumber from BinaryJoltQed.Piop.Reduce.Ports.Proofs.Parameters

variable {geometry : PortGeometry} {bundle : OracleBundle} {admitted : Verifier.Admitted}
  {view : Reduce.Cycles.TableView admitted bundle}
  (native : Bytecode.NativeConfiguration admitted) (placement : PortPlacement geometry view)
  (trace : bundle.Data → BitTable admitted) (records : bundle.Data → List Rv64i.StraddleRecord)
  (claims : MemoryClaims native placement) (data : bundle.Data)
  (input : Router.Cycles.Input admitted) (point : Fin admitted.logT → F128)
  (linked : Router.Cycles.LinkedStatement Unit (linkPhase geometry)) (advice : Bool)

/-- All the claims hold for every choice of the late port parameters. -/
theorem honest_port_input
    (reported : claims.router = routerClaims geometry input point
      (routerValues (bundle := bundle) native trace records input (geometry.occupied .load) advice
        (geometry.occupied .store) point data) linked
      ((links (bundle := bundle) geometry native trace placement.tables input).openingAt
        linked point data))
    (pending : (nativeRouter (bundle := bundle) geometry native trace records placement.tables input
      advice).pendingLinks input.slotPoint linked.links data)
    (bits : claims.reads.p = fun i => claims.router.slot (Fin.castLE (by decide) i))
    (ports : PortRecords (placement.tables data) (records data))
    (census : PortCensus (placement.tables data) (records data))
    (reads : (claims.read, data) ∈ Read.configuredOutputLanguage (readConfig native) bundle trace
      (memoryPlan geometry) (readHooks native placement))
    (values : (Value.pendingOutput (valueView native placement claims.router)
      (claims.reads, claims.value), data) ∈ Value.outputLanguage (valueTables native placement)) :
    (claims.ports, data) ∈ parameterInputLanguage geometry (pointerReads geometry)
      (O := bundle) placement.tables := by
  intro draws
  simp only [portMemberClaims, List.forall_mem_flatMap, List.forall_mem_map]
  intro family occupied
  let params := familyParameters geometry draws family
  let members := familyMemberClaims (O := bundle) geometry family (pointerReads geometry family)
    placement.tables claims.ports params
  change ∀ e ∈ members.zipIdx, e.1.2 = cubeSum (e.1.1.summand data)
  apply (Parameters.unnumber members (fun c => c.2 = cubeSum (c.1.summand data))).mpr
  obtain ⟨weight, count, target⟩ := port_link_claims native placement trace records claims data
    input point linked advice reported pending bits ports census family occupied
  obtain ⟨decoded, table, _⟩ := ports family occupied
  obtain ⟨flags, hot, base, bounds⟩ :=
    (records_decode_iff (O := bundle) geometry family placement.tables data).mpr
      ⟨decoded, table⟩ claims.ports params
  obtain ⟨old, access⟩ := honest_port_reads native placement trace claims data reads family occupied
  simp only [members, familyMemberClaims, List.forall_mem_append, List.forall_mem_cons,
    List.not_mem_nil, false_implies, implies_true, and_true]
  refine ⟨⟨⟨weight, count, target, hot.symm, flags.symm, old, access⟩, ?_⟩, bounds.symm, base.symm⟩
  cases family with
  | load => simp [writeMemberClaims]
  | store =>
    simp only [writeMemberClaims, List.forall_mem_cons, List.not_mem_nil, false_implies,
      implies_true, and_true]
    exact honest_port_writes native placement trace claims data reads bits values
      (List.mem_filter.mp occupied).2 params

end BinaryJoltQed.Piop.Composition
