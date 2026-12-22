import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.PortSums
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Decoding
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Tables
import BinaryJoltQed.Piop.Memory.Read.Proofs.Epoch1.Records
import BinaryJoltQed.Piop.Ports.Proofs.Write

/-!
# The RAM members of an epoch-1 crossing family

On a decoded table, `PortAccess` is the fold times the read-address share of the live records
under the pushed RAM weight, and a store's `PortWrite` is the increment sum of its live records
under the write-address weights at $r_5$ and, with $\mu$, at $r_4$. In characteristic two these
increment sums are the write-address openings that the memory batches send.

## Main results

* `liveRecords_bounds`: the live records name trace cycles and lie in RAM.
* `portAccess_eq`: `PortAccess_P` against the read-address share.
* `portWrite_eq`, `portWrite_eq_openings`: `PortWrite_P` against the increments and the
  write-address openings.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Epoch1

open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Piop.Memory.Read (twoPartValue threePartValue)
open BinaryJoltQed.Piop.Memory.Read.Epoch1 (readShare writeBits writeWeights
  writeOpening_eq_incrementSum pointWeight)
open BinaryJoltQed.Piop.Ports.Epoch1 (CommittedRecord IncrementsWritten incrementSum
  incrementsWritten_ofCrossing ofCrossing deltaLane)

variable (geometry : Geometry) (family : StraddleFamily) (input : Input geometry)
  (tables : Tables geometry) (decoded : ℕ → Straddle.Projected)

/-- **The live records of a decoded table name trace cycles and lie in RAM.** -/
theorem liveRecords_bounds (fits : geometry.Fits family)
    (decodes : RanksDecode geometry family (tables family) decoded) :
    ∀ record ∈ liveRecords geometry family decoded,
      record.cycle < 2 ^ geometry.ports.logCycles ∧
        record.InRam (2 ^ geometry.ports.logRamWords) := by
  intro record member
  obtain ⟨entry, he, rfl⟩ := List.mem_map.mp member
  obtain ⟨i, hi, row⟩ := List.mem_filterMap.mp he
  obtain ⟨⟨flag, j⟩, _, rfl⟩ := Option.map_eq_some_iff.mp row
  have live : i < geometry.live family := List.mem_range.mp hi
  obtain ⟨_, h⟩ := RanksDecode.atRank geometry family decodes live
    (lt_of_lt_of_le live (geometry.live_le family fits))
  refine ⟨h.cycleBound, ?_⟩
  intro access ha
  obtain rfl := List.mem_singleton.mp ha
  exact Or.inr h.baseBound

/-- Give every live rank the public class of its tile. The default is never read. -/
private def rankPair (i : ℕ) : StraddlePair :=
  (((geometry.census family).unrank i).map fun f => family.pair f.1).getD ⟨.SW, 5⟩

private theorem live_list :
    liveRecords geometry family decoded = (List.range (geometry.live family)).map
      fun i => ofCrossing (rankPair geometry family i) (decoded i) := by
  unfold liveRecords Straddle.Table.live
  rw [List.map_filterMap, ← List.filterMap_eq_map]
  apply List.filterMap_congr
  intro i hi
  obtain ⟨p, hp⟩ := Option.isSome_iff_exists.mp
    (((geometry.census family).unrank_isSome_iff i).mpr (List.mem_range.mp hi))
  simp [toTable, rankPair, hp]

private theorem live_length :
    (liveRecords geometry family decoded).length = geometry.live family := by
  rw [live_list, List.length_map, List.length_range]

private theorem live_get (i : Fin (liveRecords geometry family decoded).length) :
    (liveRecords geometry family decoded)[i] =
      ofCrossing (rankPair geometry family i) (decoded i) := by
  have hi : i.val < geometry.live family := lt_of_lt_of_eq i.isLt (live_length geometry family decoded)
  apply Option.some.inj
  have get : (liveRecords geometry family decoded)[i.val]? =
      some (liveRecords geometry family decoded)[i] := List.getElem?_eq_getElem i.isLt
  rw [← get]
  generalize i.val = j at hi ⊢
  simp [live_list, hi]

private theorem singleAccess {n : ℕ} (f : Fin n → F128) (h : n = 1) :
    ∑ i, f i = f ⟨0, by omega⟩ := by
  subst n
  exact Fin.sum_univ_one f

private theorem point_index {n i : ℕ} (x : Fin n → F128) (hi : i < 2 ^ n) :
    equalityWeight x (indexPoint n i) = pointWeight x i := by
  rw [pointWeight, dite_eq_left hi]
  unfold indexPoint equalityWeight
  exact congrArg (fun j : Fin (2 ^ n) => Protocol.eq x (Protocol.bits j))
    (Fin.ext (Nat.mod_eq_of_lt hi))

private theorem read_lanes (k j : ℕ) :
    readShare (liveRecords geometry family decoded) (input.family family).pushed k j =
      ∑ i ∈ Finset.range (geometry.live family), if (decoded i).cycle = j then
        ∑ l : Fin 2, if (decoded i).baseWord + l.val = k then
          (input.family family).pushed i 0 l else 0
      else 0 := by
  rw [readShare, Finset.sum_range]
  refine Fintype.sum_equiv (finCongr (live_length geometry family decoded)) _ _ fun i => ?_
  simp only [live_get, ofCrossing, finCongr_apply, Fin.val_cast]
  rw [singleAccess, Finset.sum_range]
  all_goals first | rfl | rw [live_get]; rfl

private theorem address_sum (fits : geometry.Fits family)
    (decodes : RanksDecode geometry family (tables family) decoded) :
    twoPartValue input.shared.address input.shared.read (fun k j =>
      readShare (liveRecords geometry family decoded) (input.family family).pushed k.val j.val) =
      ∑ i ∈ Finset.range (geometry.live family), ∑ l : Fin 2,
        pointWeight input.shared.address ((decoded i).baseWord + l.val) *
          pointWeight input.shared.read (decoded i).cycle * (input.family family).pushed i 0 l := by
  have atFin {n : ℕ} (x : Fin n → F128) (i : Fin (2 ^ n)) :
      Protocol.eq x (Protocol.bits i) = pointWeight x i.val := by
    rw [pointWeight, dite_eq_left i.isLt]
  let f := fun k j => pointWeight input.shared.address k * pointWeight input.shared.read j *
    readShare (liveRecords geometry family decoded) (input.family family).pushed k j
  simp only [twoPartValue, atFin]
  change (∑ k : Fin (2 ^ geometry.ports.logRamWords), ∑ j : Fin (2 ^ geometry.ports.logCycles),
    f k j) = _
  simp_rw [Fin.sum_univ_eq_sum_range (f _)]
  rw [Fin.sum_univ_eq_sum_range (fun k => ∑ j ∈ Finset.range (2 ^ geometry.ports.logCycles), f k j)]
  simp only [f, read_lanes, Finset.mul_sum, mul_ite, mul_zero]
  rw [Finset.sum_comm_cycle]
  refine Finset.sum_congr rfl fun i hi => ?_
  obtain ⟨_, h⟩ := RanksDecode.atRank geometry family decodes (Finset.mem_range.mp hi)
    (lt_of_lt_of_le (Finset.mem_range.mp hi) (geometry.live_le family fits))
  simp only [Finset.sum_ite_eq, Finset.mem_range, h.cycleBound, ite_true]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun lane _ => ?_
  have inside : (decoded i).baseWord + lane.val < 2 ^ geometry.ports.logRamWords := by
    have := h.baseBound
    omega
  rw [Finset.sum_ite_eq, ite_eq_left (Finset.mem_range.mpr inside)]

/-- **`PortAccess_P` on a decoded table** is the fold times the read-address share of the live
records under the pushed RAM weight, at the address point and $r_4$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_access` -/
theorem portAccess_eq (params : Parameters geometry family) (fits : geometry.Fits family)
    (decodes : RanksDecode geometry family (tables family) decoded) :
    (portAccessMember geometry family input params).sum tables =
      (input.family family).memory.fold *
        twoPartValue input.shared.address input.shared.read fun k j =>
          readShare (liveRecords geometry family decoded) (input.family family).pushed k.val j.val := by
  rw [portAccess_sum, address_sum geometry family input tables decoded fits decodes,
    Finset.sum_comm, Finset.mul_sum]
  refine Eq.trans ?_ (sum_live geometry family fits
    (fun g => ∑ lane : Fin 2, (input.family family).memory.fold *
      pushedTable geometry family (input.family family).pushed lane g *
      (tables family g).cycleAt input.shared.read * (tables family g).headAt input.shared.address lane)
    _ ?_)
  · refine Finset.sum_congr rfl fun g _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ac_rfl
  · intro g live
    have h := decodes g
    rw [ite_eq_left live] at h
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun lane _ => ?_
    have inside : (decoded (vertexIndex g)).baseWord + lane.val < 2 ^ geometry.ports.logRamWords := by
      have := h.baseBound
      omega
    rw [h.cycleAt_eq, h.headAt_eq, point_index _ h.cycleBound, point_index _ inside]
    unfold pushedTable
    ac_rfl

private theorem rankPair_store (i : ℕ) : (rankPair geometry .store i).kind.isStore = true := by
  unfold rankPair
  cases (geometry.census .store).unrank i with
  | none => rfl
  | some f =>
    have stores : ∀ p ∈ Straddle.Family.store.pairs, p.kind.isStore = true := by decide
    exact stores (Straddle.Family.store.pair f.1) (List.get_mem _ _)

private theorem increment_lanes (r : Fin geometry.ports.logCycles → F128) :
    incrementSum (liveRecords geometry .store decoded)
        (writeWeights (liveRecords geometry .store decoded) input.shared.address
          input.shared.wordBits r) =
      ∑ i ∈ Finset.range (geometry.live .store), ∑ l : Fin 2,
        pointWeight r (decoded i).cycle *
          pointWeight input.shared.address ((decoded i).baseWord + l.val) *
          wordLift input.shared.wordBits (deltaLane (decoded i) l.val) := by
  let records := liveRecords geometry .store decoded
  have factors (g : Fin records.length) (p : Fin records[g].accesses.length) (l z : ℕ) :
      writeWeights records input.shared.address input.shared.wordBits r g p l z =
        pointWeight r records[g].cycle *
          pointWeight input.shared.address (records[g].accesses[p].base + l) *
          pointWeight input.shared.wordBits z := by
    simp [writeWeights]
  have atBit (z : Fin 64) : pointWeight input.shared.wordBits z.val =
      Protocol.eq input.shared.wordBits (Protocol.bits z) := by
    rw [pointWeight, dite_eq_left (show z.val < 2 ^ 6 from z.isLt)]
    rfl
  rw [incrementSum, Ports.Epoch1.laneSum, Finset.sum_range]
  refine Fintype.sum_equiv (finCongr (live_length geometry .store decoded)) _ _ fun i => ?_
  unfold records at factors
  simp only [factors, live_get, ofCrossing, rankPair_store, ite_true, finCongr_apply,
    Fin.val_cast, atBit, wordLift, Protocol.lift, Straddle.wordBits, Straddle.boolF,
    Finset.mul_sum, mul_assoc]
  rw [singleAccess, Finset.sum_range]
  all_goals first | rfl | rw [live_get]; rfl

/-- **`PortWrite_P` on a decoded store table** is the increment sum of the live records under the
write-address weight at $r_5$, plus $\mu$ times that at $r_4$ for a protected writer.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_write` -/
theorem portWrite_eq (params : Parameters geometry .store) (fits : geometry.Fits .store)
    (decodes : RanksDecode geometry .store (tables .store) decoded) :
    (portWriteMember geometry .store input params).sum tables =
      incrementSum (liveRecords geometry .store decoded)
          (writeWeights (liveRecords geometry .store decoded) input.shared.address
            input.shared.wordBits input.shared.value) +
        params.protectionWeight.getD 0 *
          incrementSum (liveRecords geometry .store decoded)
            (writeWeights (liveRecords geometry .store decoded) input.shared.address
              input.shared.wordBits input.shared.read) := by
  rw [portWrite_sum, increment_lanes, increment_lanes, Finset.sum_comm, Finset.mul_sum,
    ← Finset.sum_add_distrib]
  refine Eq.trans ?_ (sum_live geometry .store fits
    (fun g => ∑ lane : Fin 2, (tables .store g).deltaAt input.shared.wordBits lane *
      ((tables .store g).cycleAt input.shared.value +
        params.protectionWeight.getD 0 * (tables .store g).cycleAt input.shared.read) *
      (tables .store g).headAt input.shared.address lane) _ ?_)
  · refine Finset.sum_congr rfl fun g _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ac_rfl
  · intro g live
    have h := decodes g
    rw [ite_eq_left live] at h
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun lane _ => ?_
    have inside : (decoded (vertexIndex g)).baseWord + lane.val < 2 ^ geometry.ports.logRamWords := by
      have := h.baseBound
      omega
    rw [h.deltaAt_eq rfl, h.cycleAt_eq, h.cycleAt_eq, h.headAt_eq,
      point_index _ h.cycleBound, point_index _ h.cycleBound, point_index _ inside,
      mul_add, add_mul]
    exact congrArg₂ (· + ·) (by ac_rfl) (by ac_rfl)

/-- **`PortWrite_P` on a decoded store table is the write-address openings**
$\mathrm{WA}_P(a, b, r_5) + \mu\,\mathrm{WA}_P(a, b, r_4)$ of its live records: its target when
the memory batches send the true openings.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_target` -/
theorem portWrite_eq_openings (params : Parameters geometry .store) (fits : geometry.Fits .store)
    (decodes : RanksDecode geometry .store (tables .store) decoded) :
    (portWriteMember geometry .store input params).sum tables =
      threePartValue input.shared.address input.shared.wordBits input.shared.value
          (fun k z j => writeBits (liveRecords geometry .store decoded) k.val z.val j.val) +
        params.protectionWeight.getD 0 *
          threePartValue input.shared.address input.shared.wordBits input.shared.read
            (fun k z j => writeBits (liveRecords geometry .store decoded) k.val z.val j.val) := by
  have bounds := liveRecords_bounds geometry .store tables decoded fits decodes
  have written : IncrementsWritten (liveRecords geometry .store decoded) :=
    incrementsWritten_ofCrossing _
  rw [portWrite_eq geometry input tables decoded params fits decodes,
    writeOpening_eq_incrementSum CharTwo.add_self_eq_zero _ _ _ _ written
      (fun record member => (bounds record member).1)
      (fun record member => (bounds record member).2),
    writeOpening_eq_incrementSum CharTwo.add_self_eq_zero _ _ _ _ written
      (fun record member => (bounds record member).1)
      (fun record member => (bounds record member).2)]

end BinaryJoltQed.Piop.Reduce.Ports.Epoch1
