import BinaryJoltQed.Piop.Composition.Defs.Reduction.Checked
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Endpoint

/-!
# Ordered crossing claims

The store increment uses the record and bit challenges from the earlier value check.
It precedes the linear fields sent at the port endpoints. Each entry has a target and
a linear functional on the allocated cells of one family.

## Main definitions

* `increment` retains the store's original increment and challenge points.
* `Packet.ordered` pairs the increment and field targets with their cell weights.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles Integer.Bridge Reduce.Ports
open Reduce.Ports.Epoch1
open BinaryJoltQed.Records.PublicTiles (cubeWeight)

variable {bundle : OracleBundle} {geometry : Geometry}

/-- The store contribution, before the late family challenge. -/
structure Increment where
  /-- Equality weights of the record point of the value check. -/
  record : ℕ → F128
  /-- The seven bit coordinates cover both words. -/
  theta : Fin 7 → F128
  /-- The unscaled increment sent in the value check. -/
  target : F128

/-- A successful store check always included a fourth field. -/
theorem store_value_present (c : JoinHost.CrossingInput bundle)
    (kind : c.crossing.family = .store) : ∃ d, c.crossing.sent.delta = some d := by
  obtain ⟨values, h⟩ := c.crossing.accepted
  rw [kind] at h
  unfold Straddle.readValues at h
  split at h <;> try contradiction
  split at h <;> simp_all
  rw [← h]
  exact ⟨_, rfl⟩

/-- Extract the original record and bit draws from the registered store. -/
def increment (xs : Crossings bundle) : Option Increment := do
  let c ← xs .store
  if h : c.crossing.family = .store then
    let d ← c.crossing.sent.delta
    return ⟨cubeWeight c.crossing.recordPoint,
      c.crossing.theta ∘ Fin.cast (congrArg Straddle.Family.valueBits h.symm), d⟩
  else none

/-- A reserved store contributes precisely its unscaled increment. -/
theorem CycleResult.increment_present {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles} {links : CycleKeys host}
    {view : Reduce.Cycles.TableView admitted oracles.bundle} {placement : Placement view}
    (cycle : CycleResult host links placement)
    (occupied : (portGeometry placement.frame).occupied .store = true) :
    ∃ inc, increment (Crossings.fromRouter cycle.after) = some inc ∧
      (Crossings.fromRouter cycle.after).storeDelta = some inc.target := by
  obtain ⟨c, hc⟩ := cycle.has_crossing .store occupied
  have kind : c.crossing.family = .store := by
    unfold Crossings.fromRouter at hc
    simpa using List.find?_some hc
  obtain ⟨d, hd⟩ := store_value_present c kind
  simp [increment, Crossings.storeDelta, hc, kind, hd]

/-- A claim on the committed cells of one family. -/
structure CellClaim (geometry : Geometry) where
  /-- The family determines both cell and rank types. -/
  family : StraddleFamily
  /-- The coefficient of each cell. -/
  weight : Vertex (geometry.recordBits family) → RowCell geometry family → F128
  /-- The field sent by the prover. -/
  target : F128

/-- Evaluate a claim on the committed rows. -/
def CellClaim.eval (claim : CellClaim geometry) (rows : Reduce.Ports.Epoch1.Tables geometry) :
    F128 :=
  ∑ g, ∑ cell, claim.weight g cell * bitValue ((rows claim.family g).cell cell)

/-- The output of the port members and the store increment from the router. -/
structure Packet (geometry : Geometry) where
  /-- The points used by the memory and link checks. -/
  shared : SharedPoints geometry.ports
  /-- The late draw in family order. -/
  draws : Draws geometry
  /-- The lane and rank endpoint for each family. -/
  point : (family : StraddleFamily) → Fin (geometry.recordBits family + 1) → F128
  /-- The sent linear fields of the first member. -/
  fields : (family : StraddleFamily) → Fin (fieldPlan geometry family).length → F128
  /-- The value check supplies a target exactly for an occupied store. -/
  delta : Option Increment
  present : delta.isSome = geometry.ports.occupied .store

namespace Packet

variable (packet : Packet geometry)

/-- The incremental target is independent of all slot and cycle coefficients. -/
def deltaClaim (geometry : Geometry) (inc : Increment) : CellClaim geometry :=
  ⟨.store, deltaWeight (fun g => inc.record (vertexIndex g)) inc.theta, inc.target⟩

/-- One sent field at the family's endpoint. -/
def fieldClaim (family : StraddleFamily) (i : Fin (fieldPlan geometry family).length) :
    CellClaim geometry :=
  ⟨family, fieldWeight packet.shared (parameters geometry packet.draws family)
    (packet.point family) i, packet.fields family i⟩

/-- The actual claim sequence. The store increment comes before either family's fields.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::PortClaims::take_straddles` -/
def ordered : List (CellClaim geometry) :=
  packet.delta.toList.map (deltaClaim geometry) ++
    (occupiedFamilies geometry.ports).flatMap fun family => List.ofFn (packet.fieldClaim family)

/-- The ledger charges one coefficient per claim, including the store increment. -/
theorem ordered_length : packet.ordered.length = crossingClaimCount geometry := by
  have h := packet.present
  unfold ordered crossingClaimCount crossingClaims
  rw [← h]
  simp only [List.length_append, List.length_map, List.length_flatMap, Function.comp_def,
    List.length_ofFn]
  cases packet.delta <;> simp

/-- The honest sent field is exactly the value of its linear functional. -/
theorem field_eval (family : StraddleFamily) (i : Fin (fieldPlan geometry family).length)
    (rows : Reduce.Ports.Epoch1.Tables geometry) :
    (packet.fieldClaim family i).eval rows =
      fieldOutputs packet.shared (parameters geometry packet.draws family)
        (rows family) (packet.point family) i :=
  (fieldOutputs_eq_cells _ _ _ _ _).symm

end Packet

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles} {links : CycleKeys host}
    {view : Reduce.Cycles.TableView admitted oracles.bundle} {placement : Placement view}

/-- Selecting a registered crossing cannot introduce an unoccupied family. -/
theorem CycleResult.occupied_of_found (cycle : CycleResult host links placement)
    {family : StraddleFamily} {c : JoinHost.CrossingInput oracles.bundle}
    (hc : Crossings.fromRouter cycle.after family = some c) :
    (portGeometry placement.frame).occupied family = true := by
  unfold Crossings.fromRouter at hc
  have kind : c.crossing.family = family := by simpa using List.find?_some hc
  have mem : family ∈ occupiedFamilies (Geometry.ofPlaced placement.frame).ports := by
    rw [← cycle.layout.1]
    exact List.mem_map.mpr ⟨c, List.mem_of_find?_eq_some hc, kind⟩
  exact (List.mem_filter.mp mem).2

/-- With a store, the delta comes from the value check. Without one there is no delta. -/
theorem CycleResult.increment_isSome (cycle : CycleResult host links placement) :
    (increment (Crossings.fromRouter cycle.after)).isSome =
      (portGeometry placement.frame).occupied .store := by
  cases h : (portGeometry placement.frame).occupied .store with
  | true =>
    obtain ⟨inc, hi, _⟩ := cycle.increment_present h
    rw [hi]
    rfl
  | false =>
    cases hc : Crossings.fromRouter cycle.after .store with
    | some c => exact False.elim <| Bool.false_ne_true (h.symm.trans (cycle.occupied_of_found hc))
    | none => simp [increment, hc]

/-- Keep the actual store target when constructing the ordered claims. -/
def CycleSource.packet (source : CycleSource host placement)
    (cycle : CycleResult host source.links placement)
    (claims : MemoryClaims (geometry := portGeometry placement.frame) source.native view
      ((Crossings.fromRouter cycle.after).sources source.records))
    (draws : Draws (.ofPlaced placement.frame))
    (point : (family : StraddleFamily) →
      Fin ((Geometry.ofPlaced placement.frame).recordBits family + 1) → F128)
    (fields : (family : StraddleFamily) →
      Fin (fieldPlan (.ofPlaced placement.frame) family).length → F128) :
    Packet (.ofPlaced placement.frame) :=
  ⟨(cycle.ports source.records claims).shared, draws, point, fields,
    increment (Crossings.fromRouter cycle.after), cycle.increment_isSome⟩

end BinaryJoltQed.Piop.Composition.Epoch1
