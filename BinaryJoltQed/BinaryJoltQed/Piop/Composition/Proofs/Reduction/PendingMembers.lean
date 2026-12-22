import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.KeyMembers
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Memory
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Links
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Materialization

/-!
# Pending key targets at the evaluated memory return

The read batch keeps the first six slot coordinates on every typed transcript.
At this point the record members use the original link draw and the targets
reported before the cycle rounds. Decoding the occupied rows relates their
sums to those pending targets independently of the memory checks.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Protocol
open Reduce.Cycles (TableView)

section Read

open Sumcheck Memory.Read Memory.Read.Epoch1

-- Project through a bind without computing its rounds or requiring their checks.
private theorem point_bind {I J O : OracleBundle} {X Y : Type} {p q : OracleProtocolSpec}
    {first : Choreo .oracle (.base I) J Unit Unit X p}
    {next : X → Choreo .oracle (.base J) O Unit Unit Y q}
    {data : I.Data} {tr : OracleTranscript (FreeM.append p fun _ => q)}
    (get : Y → Fin 6 → F128) {point : Fin 6 → F128}
    (last : ∀ x d t, get ((next x).eval d t).2.1 = point) :
    get ((first.bind next).eval data tr).2.1 = point := by
  rw [← Generic.Transcript.append_split p (fun _ => q) tr, Choreo.eval_bind]
  exact last _ _ _

set_option maxHeartbeats 600000 in
private theorem port_point (c : ReadConfig) (B : OracleBundle) (bits : B.Data → ReadBits c)
    (family : PortFamily) (rest : PortPlan) (hooks : PortHooks c B (family :: rest))
    (input : ReadInput c × Option F128) (data : B.Data)
    (tr : OracleTranscript (configuredProtocolSpec (family :: rest) c.logKRam c.logT)) :
    ((checkedPortProtocol c B bits family rest hooks input).eval data tr).2.1.1.p = input.1.p := by
  let plan := family :: rest
  let get := fun y : ReadOutput c × PortOutput c plan => y.1.p
  obtain ⟨τ, tail⟩ := tr
  unfold checkedPortProtocol
  erw [Choreo.eval.eq_6]
  refine point_bind (I := B) (J := B) (O := B) (data := data) (tr := tail)
    (X := ComparisonOutcome (portComparisons plan)) (p := comparisonsProtocolSpec (portComparisons plan))
    (q := afterComparisonsProtocolSpec plan c.logKRam c.logT) get ?_
  rintro outcome d ⟨protection, β, body⟩
  erw [Choreo.eval.eq_6, Choreo.eval_check, Choreo.eval.eq_6]
  refine point_bind (I := B) (J := MemberTables B) (O := B) (data := d) (tr := body)
    (X := F128 × (Fin 3 → F128) × RoundPoints c)
    (p := cubicCodec.sumcheckProtocolSpec (c.logKRam + c.logT))
    (q := readValuesProtocolSpec plan) get ?_
  rintro ⟨s, weights, fixed⟩ tables ⟨a, b, e, f, g, h, i, endpoints⟩
  erw [Choreo.eval.eq_3, Choreo.eval.eq_3, Choreo.eval.eq_3, Choreo.eval.eq_3,
    Choreo.eval.eq_3, Choreo.eval.eq_3, Choreo.eval.eq_3]
  refine point_bind (I := MemberTables B) (J := B) (O := B) (data := tables) (tr := endpoints)
    (X := Fin (endpointCount plan) → F128) (p := messagesProtocolSpec (endpointCount plan))
    (q := OracleProtocolSpec.done) get ?_
  rintro values final ⟨⟩
  rfl

set_option maxHeartbeats 600000 in
/-- Both the empty read plan and the port plan return the upstream bit point.
This says nothing about which draws Rust consumes before an early rejection.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::from_upstream` -/
theorem readProtocol_point (c : ReadConfig) (B : OracleBundle) (bits : B.Data → ReadBits c)
    (plan : ReadPlan) (hooks : PortHooks c B plan.toPortPlan)
    (input : ReadInput c × Option F128) (data : B.Data)
    (tr : OracleTranscript (configuredProtocolSpec plan.toPortPlan c.logKRam c.logT)) :
    (ConfiguredOutput.native plan.toPortPlan
      ((readProtocol c B bits plan hooks input).eval data tr).2.1).p = input.1.p := by
  cases plan with
  | nil =>
    obtain ⟨τγ, γp, β, body⟩ := tr
    rw [readProtocol]
    erw [Choreo.eval.eq_6, Choreo.eval.eq_6, Choreo.eval_check, Choreo.eval.eq_6]
    refine point_bind (I := B) (J := MemberTables B) (O := B) (data := data) (tr := body)
      (X := F128 × (Fin 3 → F128) × RoundPoints c)
      (p := cubicCodec.sumcheckProtocolSpec (c.logKRam + c.logT))
      (q := valuesProtocolSpec) (fun y : ReadOutput c => y.p) ?_
    rintro ⟨s, weights, fixed⟩ tables ⟨a, b, e, f, g, h, i, ⟨⟩⟩
    rfl
  | cons family rest =>
    exact port_point c B bits family.toPort (ReadPlan.toPortPlan rest) hooks input data tr

end Read

namespace CycleSource

open Router.Cycles Reduce.Ports
open Integer.Bridge (JoinHost)
open Reduce.Ports.Epoch1 (Parameters RanksDecode placedRows linkTableMember
  linkTable_eq MemberKind)
open private cast_draws cast_targets from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.KeyMembers

variable {a : Admitted} {oracles : ConfiguredOracles a}
    {host : JoinHost a oracles} {view : TableView a oracles.bundle} {p : Placement view}
    (source : CycleSource host p) (y : CycleResult host source.links p)

private theorem read_slice {config : Memory.Read.ReadConfig}
    (reads : Memory.Read.ReadSources config) :
    reads.toInput.p = EvalContext.slice reads.x 0 6 := by
  funext i
  have hi : i.val < 17 := by omega
  change reads.x (Fin.castLE (by decide : 6 ≤ 17) i) = EvalContext.coord reads.x (0 + i.val)
  rewrite [Nat.zero_add, EvalContext.coord, dite_eq_left hi]
  exact congrArg reads.x (Fin.ext rfl)

private theorem cycle_slice :
    (y.reads source.native).toInput.p =
      EvalContext.slice (host.native.batch.outputSlotPoint
        (host.nativeOut ((keyBatch host source.links).joinOutput y.result))) 0 6 := by
  rw [read_slice]
  change EvalContext.slice (host.native.batch.outputSlotPoint (host.nativeOut y.after.output)) 0 6 = _
  rw [y.same]

-- Both positions are indexed by the filtered list. In particular, when only
-- the store is occupied its target has index zero and its coefficients come first.
private theorem link_fields
    (claims : MemoryClaims (geometry := portGeometry p.frame) source.native view
      ((Crossings.fromRouter y.after).sources source.records))
    (family : StraddleFamily) (occupied : (portGeometry p.frame).occupied family = true) :
    let g := portGeometry p.frame
    let link := (y.ports source.records claims).family family
    let out := (keyBatch host source.links).joinOutput y.result
    let draws := List.ofFn out.linked.links.draws
    link.key = keyCoefficients g draws family ∧
      link.linkPoint = keyPoint g draws family ∧
      link.linkValue = (linkTargets out.linked.links).getD ((occupiedFamilies g).idxOf family) 0 := by
  obtain ⟨c, hc⟩ := y.has_crossing family occupied
  simp only [CycleResult.ports, hc, MemoryClaims.familyMemory, occupied, ↓reduceIte,
    KeyOutput.familyInput, keyOutput]
  let g := portGeometry p.frame
  let links := ((keyBatch host source.links).joinOutput y.result).linked.links
  have fit := matchesGeometry_of_families host (geometry := .ofPlaced p.frame) y.families
  have draws := cast_draws fit.phase links
  exact ⟨congrArg (fun xs => keyCoefficients g xs family) draws,
    congrArg (fun xs => keyPoint g xs family) draws,
    congrArg (fun xs : List F128 => xs.getD ((occupiedFamilies g).idxOf family) 0)
      (cast_targets fit.phase links)⟩

private theorem link_member
    (claims : MemoryClaims (geometry := portGeometry p.frame) source.native view
      ((Crossings.fromRouter y.after).sources source.records))
    (data : oracles.bundle.Data) (family : StraddleFamily)
    (occupied : (portGeometry p.frame).occupied family = true)
    (params : Parameters (.ofPlaced p.frame) family)
    (decodes : RanksDecode (.ofPlaced p.frame) family (placedRows p.frame (p.bit data) family)
      (source.tables data family).table.row) :
    let input := y.ports source.records claims
    let out := (keyBatch host source.links).joinOutput y.result
    let g := portGeometry p.frame
    ((linkTableMember (.ofPlaced p.frame) family input params).sum (placedRows p.frame (p.bit data)) =
      MemberKind.linkTable.target (.ofPlaced p.frame) family input params) ↔
      (linkTargets out.linked.links).getD ((occupiedFamilies g).idxOf family) 0 =
        keyTarget g input.shared.wordBits (source.tables data)
          (List.ofFn out.linked.links.draws) family := by
  intro input out g
  obtain ⟨key, point, target⟩ := source.link_fields y claims family occupied
  have sum := (linkTable_eq (.ofPlaced p.frame) family input params
    (placedRows p.frame (p.bit data)) (source.tables data family).table.row
    (y.fits family occupied) decodes).2
  change (_ = (input.family family).linkValue) ↔ _
  rewrite [sum, target, key, point]
  unfold keyTarget ReservedTable.point
  exact eq_comm

/-- For the actual read and value transcripts of `memory`, the pending targets
are exactly the `LinkTable` equations on the placed rows. Only occupied families
need decoding, even when a reservation has no live ranks. No passing check or
truth of the memory openings is required.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_target` -/
theorem pending_iff_linkTable (data : oracles.bundle.Data)
    (trRead : OracleTranscript (Memory.Read.configuredProtocolSpec
      (readPlan (portGeometry p.frame)).toPortPlan a.logKRam a.logT))
    (trValue : OracleTranscript (Memory.Value.valueEvaluationProtocolSpec a.logT
      (Memory.Read.writerCount (readPlan (portGeometry p.frame)).toPortPlan)))
    (params : ∀ family, (portGeometry p.frame).occupied family = true →
      Parameters (.ofPlaced p.frame) family)
    (decodes : ∀ family ∈ occupiedFamilies (portGeometry p.frame),
      RanksDecode (.ofPlaced p.frame) family (placedRows p.frame (p.bit data) family)
        (source.tables data family).table.row) :
    let g := portGeometry p.frame
    let plan := (readPlan g).toPortPlan
    let sources := (Crossings.fromRouter y.after).sources source.records
    let reads := y.reads source.native
    let target := slotTarget g y.fields
    let rd := (Memory.Read.Epoch1.readProtocol (readConfig source.native) oracles.bundle
      source.trace (readPlan g) (readHooks (geometry := g) source.native sources)
      (reads.toInput, target)).eval data trRead
    let values := (Memory.Value.recordProtocol _
      (valueView (geometry := g) source.native view sources reads)
      (Memory.Read.ConfiguredOutput.native plan rd.2.1)).eval rd.2.2 trValue
    let claims : MemoryClaims (geometry := g) source.native view sources :=
      ⟨reads, target, slotTarget_present g y.fields, rd.2.1, values.2.1.2⟩
    let input := y.ports source.records claims
    let out := (keyBatch host source.links).joinOutput y.result
    let slot := host.native.batch.outputSlotPoint (host.nativeOut out)
    source.pending slot out.linked.links data ↔
      ∀ family (occupied : g.occupied family = true),
        (linkTableMember (.ofPlaced p.frame) family input (params family occupied)).sum
            (placedRows p.frame (p.bit data)) =
          MemberKind.linkTable.target (.ofPlaced p.frame) family input (params family occupied) := by
  intro g plan sources reads target rd values claims input out slot
  have point : (Memory.Read.ConfiguredOutput.native plan rd.2.1).p = reads.toInput.p :=
    readProtocol_point (readConfig source.native) oracles.bundle source.trace (readPlan g)
      (readHooks (geometry := g) source.native sources) (reads.toInput, target) data trRead
  have bits : (y.ports source.records claims).shared.wordBits = EvalContext.slice slot 0 6 :=
    point.trans (source.cycle_slice y)
  clear_value claims
  change (∀ family ∈ occupiedFamilies g,
    (linkTargets out.linked.links).getD ((occupiedFamilies g).idxOf family) 0 =
      keyTarget g (EvalContext.slice slot 0 6) (source.tables data)
        (List.ofFn out.linked.links.draws) family) ↔ _
  constructor
  · intro pending family occupied
    have mem : family ∈ occupiedFamilies g :=
      List.mem_filter.mpr ⟨by cases family <;> simp, occupied⟩
    apply (source.link_member y claims data family occupied (params family occupied)
      (decodes family mem)).mpr
    rw [bits]
    exact pending family mem
  · intro members family mem
    have occupied : g.occupied family = true := (List.mem_filter.mp mem).2
    have reported := (source.link_member y claims data family occupied (params family occupied)
      (decodes family mem)).mp (members family occupied)
    rw [bits] at reported
    exact reported

end CycleSource

end BinaryJoltQed.Piop.Composition.Epoch1
