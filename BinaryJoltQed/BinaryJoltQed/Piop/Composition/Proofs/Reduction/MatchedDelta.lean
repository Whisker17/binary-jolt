import BinaryJoltQed.Piop.Composition.Proofs.Reduction.GatherApplication
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.InactiveStore
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PacketClaims

/-!
# The registered store increment on the original sheets

The last checked store response determines the first tensor of the port packet.
The router selects this registration at index zero for a store alone and after
the load otherwise. Its record and bit points precede the gather triple. The
packet's later draws and fields do not change this opening.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Spec.Epoch1 (PlacedHeader)
open Straddle (Family ValueFields)
open Reduce.Cycles (TableView)
open Reduce.Ports.Epoch1 (PortOutput placedRows)
open BinaryJoltQed.Records.PublicTiles (cubeWeight)
open FinalGather (History)
open ActualGather (Decoded Triple)

private theorem closing_store {B : OracleBundle} {frame : PlacedHeader} {t : ℕ}
    (first : Earlier frame B t) (src : Sources B) (history : History frame .store)
    (last : Sample frame .store) {c : Join.CrossingGather B}
    (mem : c ∈ (register first src (history.extend last)).crossings)
    (kind : c.family = .store) :
    c = last.gather src := by
  cases history with
  | storeOnly =>
    change c ∈ [last.gather src] at mem
    exact List.mem_singleton.mp mem
  | both _ _ prior =>
    change c ∈ [prior.gather src, last.gather src] at mem
    rcases List.mem_cons.mp mem with earlier | final
    · rw [earlier] at kind
      change Family.load = Family.store at kind
      cases kind
    · exact List.mem_singleton.mp final

variable {a : Admitted} {o : ConfiguredOracles a} {v : TableView a o.bundle}
    {p : Placement v} {h : JoinHost a o}

/-- The successful router lookup recovers the complete last sample, including
its coefficients. The preceding load, if present, keeps its own sample.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem registered_store {links : CycleKeys h} (y : CycleResult h links p)
    (u : Decoded p .store) (coeff : Triple)
    (registered : h.registered.crossings =
      (register u.first (Placed.fixed p u.prog u.route) (u.selections coeff)).crossings) :
    ∃ entry, Crossings.fromRouter y.after .store = some entry ∧
      entry.crossing = (u.sample coeff).gather (Placed.fixed p u.prog u.route) := by
  obtain ⟨entry, found⟩ := y.has_crossing .store (by simp [portGeometry, u.history.closes.1])
  obtain ⟨mem, kind⟩ := registered_of_selected (host := h) (after := y.after) found
  rw [registered] at mem
  exact ⟨entry, found, closing_store u.first (Placed.fixed p u.prog u.route)
    u.history (u.sample coeff) mem kind⟩

/-- Replacing the selected crossing by its actual store gather makes the family
cast on the seven coordinates the identity. The target is the fourth field of
the checked response, independent of all three coefficients.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::delta_claim` -/
theorem registered_increment {links : CycleKeys h} (y : CycleResult h links p)
    (u : Decoded p .store) (coeff : Triple)
    (registered : h.registered.crossings =
      (register u.first (Placed.fixed p u.prog u.route) (u.selections coeff)).crossings) :
    increment (Crossings.fromRouter y.after) =
      some ⟨cubeWeight (records u.x), theta u.x, u.sent.delta.getD 0⟩ := by
  obtain ⟨⟨crossing, _, _, _, _⟩, found, same⟩ := registered_store y u coeff registered
  change crossing = (u.sample coeff).gather (Placed.fixed p u.prog u.route) at same
  subst crossing
  have present : u.sent.delta.isSome = true :=
    ((u.sample coeff).shares (Placed.fixed p u.prog u.route)).2.2.2
  obtain ⟨value, sent⟩ := Option.isSome_iff_exists.mp present
  simp only [increment, found, Option.bind_eq_bind, Option.bind_some]
  change (u.sent.delta.bind fun target =>
    some (Increment.mk (cubeWeight (records u.x)) (theta u.x) target)) = _
  simp only [sent, Option.bind_some, Option.getD_some]

/-- Project only the independent delta from the packet at this cycle result.
The conversion back to the original column indexing uses the same datum.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::PortClaims::take_straddles` -/
theorem store_opening_of_delta (s : CycleSource h p) (y : CycleResult h s.links p)
    (c : MemoryClaims (geometry := portGeometry p.frame) s.native v
      ((Crossings.fromRouter y.after).sources s.records))
    (ports : PortOutput (.ofPlaced p.frame)) (d : o.bundle.Data)
    (u : Decoded p .store) (coeff : Triple)
    (registered : h.registered.crossings =
      (register u.first (Placed.fixed p u.prog u.route) (u.selections coeff)).crossings)
    (binary : ∀ i j, v.cells d i j = 0 ∨ v.cells d i j = 1)
    (delta : PacketClaims.Delta (s.packet y c ports.draws ports.point ports.fields)
      (placedRows p.frame (p.bit d))) :
    StoreOpening p d u.x u.sent := by
  let inc : Increment := ⟨cubeWeight (records u.x), theta u.x, u.sent.delta.getD 0⟩
  have selected : (s.packet y c ports.draws ports.point ports.fields).delta = some inc :=
    registered_increment y u coeff registered
  exact (delta inc selected).trans
    (tensor_eval p (Packet.deltaClaim (.ofPlaced p.frame) inc) d binary).symm

section OriginalSheets

variable {frame : PlacedHeader} {time : frame.logT = a.logT} {ram : frame.logKRam = a.logKRam}
    {widths : frame.widths = a.widths} {host : JoinHost a (Original.oracles frame a time)}

/-- The original sheets supply binarity even when the store reservation is idle.
No pointer decoding or inactive-row equation is required. -/
theorem original_store_opening
    (s : CycleSource host (Original.placement frame a time ram widths))
    (y : CycleResult host s.links (Original.placement frame a time ram widths))
    (c : MemoryClaims (geometry := portGeometry frame) s.native (Original.table frame a)
      ((Crossings.fromRouter y.after).sources s.records))
    (ports : PortOutput (.ofPlaced frame)) (d : frame.Sheets)
    (u : Decoded (Original.placement frame a time ram widths) .store) (coeff : Triple)
    (registered : host.registered.crossings =
      (register u.first (Placed.fixed (Original.placement frame a time ram widths)
        u.prog u.route) (u.selections coeff)).crossings)
    (delta : PacketClaims.Delta (s.packet y c ports.draws ports.point ports.fields)
      (placedRows frame ((Original.placement frame a time ram widths).bit d))) :
    StoreOpening (Original.placement frame a time ram widths) d u.x u.sent :=
  store_opening_of_delta s y c ports d u coeff registered (Original.binary frame a d) delta

namespace ActualGather.NoM

/-- On the selected no-M host the registration equality is definitional. The
checked response and the earlier history are fixed before the triple.
Every subsequent cycle result and packet on that host use the same increment.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::MixedClaim::register_with` -/
theorem selected_store_opening
    (base : Native (Original.oracles frame a time) (Original.placement frame a time ram widths))
    (route : Family → ℕ → ℕ) (history : History frame .store)
    (d : frame.Sheets) (tr : OracleTranscript (outerSpec a.logT))
    (x : Point frame .store) (msg : Message .store) (sent : ValueFields F128)
    (ok : decode .store msg = some sent) (coeff : Triple) :
    let p := Original.placement frame a time ram widths
    let u := decoded base route history d tr x msg sent ok
    let plan := selected base route (u.selections coeff)
    ∀ y : CycleResult plan.host plan.source.links p,
      increment (Crossings.fromRouter y.after) =
        some ⟨cubeWeight (records x), theta x, sent.delta.getD 0⟩ ∧
      ∀ (c : MemoryClaims (geometry := portGeometry frame) plan.source.native (Original.table frame a)
          ((Crossings.fromRouter y.after).sources plan.source.records))
        (ports : PortOutput (.ofPlaced frame)),
        PacketClaims.Delta (plan.source.packet y c ports.draws ports.point ports.fields)
          (placedRows frame (p.bit d)) → StoreOpening p d x sent := by
  intro p u plan y
  have registered : plan.host.registered.crossings =
      (register u.first (Placed.fixed p u.prog u.route) (u.selections coeff)).crossings := rfl
  exact ⟨registered_increment y u coeff registered, fun c ports =>
    original_store_opening plan.source y c ports d u coeff registered⟩

end ActualGather.NoM

end OriginalSheets

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
