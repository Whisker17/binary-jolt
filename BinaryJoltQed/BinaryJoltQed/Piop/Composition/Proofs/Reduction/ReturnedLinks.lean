import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PendingMembers
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind

/-!
# Crossing links at the read and value returns

The port input uses both evaluated returns, including the datum passed from
the read batch to the value batch. The table equation recovers the original
pending target on decoded rows. The weight equation already concerns the
physical rows and needs no decoding, even at zero trace scale.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CycleSource

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Protocol Router.Cycles
open Integer.Bridge (JoinHost)
open Reduce.Cycles (TableView)
open Reduce.Ports (occupiedFamilies)
open Reduce.Ports.Epoch1 (Draws Geometry MemberKind crossingMembers kinds linkTableMember
  linkWeightsMember parameters placedRows)
open CrossingRegistration (Decode)
open CrossingWeight (Combined combined_iff_members)

-- Reduce the member kinds before substituting the two protocol evaluations.
private theorem link_equations (G : Geometry) (input : Reduce.Ports.Epoch1.Input G)
    (tables : Reduce.Ports.Epoch1.Tables G) (draws : Draws G)
    (members : ∀ f ∈ occupiedFamilies G.ports, ∀ k ∈ kinds f,
      (k.member G f input (parameters G draws f)).sum tables =
        k.target G f input (parameters G draws f)) :
    (∀ f, G.ports.occupied f = true →
      (linkTableMember G f input (parameters G draws f)).sum tables =
        MemberKind.linkTable.target G f input (parameters G draws f)) ∧
    (∀ f, G.ports.occupied f = true →
      (linkWeightsMember G f input (parameters G draws f)).sum tables =
        MemberKind.linkWeights.target G f input (parameters G draws f)) := by
  have listed : ∀ f, G.ports.occupied f = true → f ∈ occupiedFamilies G.ports := by
    intro f h
    exact List.mem_filter.mpr ⟨by cases f <;> simp, h⟩
  constructor
  · intro f h
    exact members f (listed f h) .linkTable (by cases f <;> simp [kinds])
  · intro f h
    exact members f (listed f h) .linkWeights (by cases f <;> simp [kinds])

private theorem equations_of_crossingMembers (G : Geometry) (input : Reduce.Ports.Epoch1.Input G)
    (tables : Reduce.Ports.Epoch1.Tables G) (draws : Draws G)
    (members : ∀ entry ∈ crossingMembers G input draws, entry.member.sum tables = entry.target) :
    ∀ f ∈ occupiedFamilies G.ports, ∀ k ∈ kinds f,
      (k.member G f input (parameters G draws f)).sum tables =
        k.target G f input (parameters G draws f) := by
  intro f hf k hk
  let params := parameters G draws f
  refine members ⟨f, k, k.member G f input params, k.target G f input params⟩ ?_
  unfold crossingMembers
  exact List.mem_flatMap.mpr ⟨f, hf, List.mem_map.mpr ⟨k, hk, rfl⟩⟩

variable {a : Admitted} {oracles : ConfiguredOracles a}
    {host : JoinHost a oracles} {view : TableView a oracles.bundle} {p : Placement view}
    (source : CycleSource host p) (y : CycleResult host source.links p)
    (data : oracles.bundle.Data)
    (trRead : OracleTranscript (Memory.Read.configuredProtocolSpec
      (readPlan (portGeometry p.frame)).toPortPlan a.logKRam a.logT))
    (trValue : OracleTranscript (Memory.Value.valueEvaluationProtocolSpec a.logT
      (Memory.Read.writerCount (readPlan (portGeometry p.frame)).toPortPlan)))
    (z : Draws (.ofPlaced p.frame))

/-- The unscaled table targets refer to the original slot and link draws.
The read point is preserved even on a transcript with a failed check.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
theorem pending_of_linkTable (dec : Decode source data) :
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
    let G := Geometry.ofPlaced p.frame
    (∀ f, g.occupied f = true →
      (linkTableMember G f input (parameters G z f)).sum (placedRows p.frame (p.bit data)) =
        MemberKind.linkTable.target G f input (parameters G z f)) →
      source.pending slot out.linked.links data := by
  intro g plan sources reads target rd values claims input out slot G members
  exact Iff.mpr (source.pending_iff_linkTable y data trRead trValue
    (fun f _ => parameters G z f) dec) members

/-- The actual weight targets include the scaled pushed trace reports.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::PortBatchInputs::new` -/
theorem combined_of_linkWeights :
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
    let G := Geometry.ofPlaced p.frame
    (∀ f, g.occupied f = true →
      (linkWeightsMember G f input (parameters G z f)).sum (placedRows p.frame (p.bit data)) =
        MemberKind.linkWeights.target G f input (parameters G z f)) →
      Combined source y.result data y.after.betas := by
  intro g plan sources reads target rd values claims input G members
  exact Iff.mpr (combined_iff_members source y data claims (fun f _ => parameters G z f)) members

/-- Both kinds occur for each reserved family, including either singleton
and reservations with no live rows. One late draw suffices for both links.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::straddle_members`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_target` -/
theorem links_of_members (dec : Decode source data) :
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
    let G := Geometry.ofPlaced p.frame
    (∀ f ∈ occupiedFamilies g, ∀ k ∈ kinds f,
      (k.member G f input (parameters G z f)).sum (placedRows p.frame (p.bit data)) =
        k.target G f input (parameters G z f)) →
      source.pending slot out.linked.links data ∧ Combined source y.result data y.after.betas := by
  exact fun hz =>
    let links := link_equations (.ofPlaced p.frame) _ (placedRows p.frame (p.bit data)) z hz
    ⟨source.pending_of_linkTable y data trRead trValue z dec links.1,
      source.combined_of_linkWeights y data trRead trValue z links.2⟩

/-- Project the two link obligations directly from the list used by the joint host. -/
theorem links_of_crossingMembers (dec : Decode source data) :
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
    (∀ entry ∈ crossingMembers (.ofPlaced p.frame) input z,
      entry.member.sum (placedRows p.frame (p.bit data)) = entry.target) →
      source.pending slot out.linked.links data ∧ Combined source y.result data y.after.betas := by
  exact fun hz => source.links_of_members y data trRead trValue z dec
    (equations_of_crossingMembers (.ofPlaced p.frame) _ (placedRows p.frame (p.bit data)) z hz)

end BinaryJoltQed.Piop.Composition.Epoch1.CycleSource
