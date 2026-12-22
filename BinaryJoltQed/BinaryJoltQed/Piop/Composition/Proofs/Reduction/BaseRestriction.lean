import BinaryJoltQed.Piop.Composition.Defs.Reduction.FromMemory
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BasePoint
import BinaryJoltQed.Piop.Memory.Read.Proofs.Mirrors
import BinaryJoltQed.Piop.Memory.Read.Proofs.Rounds

/-!
# Restricting placed base checks through the read rounds

The address comes first, as in
`crates/binary-jolt-verifier/src/stages/memory/read/ram_read_checking.rs::RamReadChecking::derive_opening_points`.
A failed completion fixes one row certificate before the next coordinate is drawn.
Its mirror terms have individual degree at most two and its padding term is constant.
The carry check is independent of the point.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Verifier.Transcript (F128)
open Spec.Epoch1 (PlacedHeader)
open Reduce.Ports hiding portBoundsMember portOneHotMember
open Reduce.Ports.Epoch1
open private coefficients_iff from BinaryJoltQed.Piop.Composition.Proofs.Reduction.BasePoint
open private certificate_poly from BinaryJoltQed.Piop.Reduce.Ports.Proofs.ZicclsmDecode
open private sliceVanishes sliceVanishes_card_le from BinaryJoltQed.Piop.Memory.Read.Proofs.Mirrors

/-- Fix the two coefficient vectors at a failing row. The same vectors test all
other addresses, with mirrors omitted exactly for the one-bit digits. -/
private theorem failed_test {n : ℕ} (a : Fin (pointerWidth n) → Bool) (s : F128)
    (x : Fin n → F128) (bad : ¬ BaseTestAt a s x) :
    ∃ q : MvPolynomial (Fin n) F128, (∀ i, q.degreeOf i ≤ 2) ∧
      MvPolynomial.eval x q ≠ 0 ∧ ∀ y, BaseTestAt a s y → MvPolynomial.eval y q = 0 := by
  obtain ⟨w, hw⟩ := not_forall.mp (mt (coefficients_iff a s x).mp bad)
  obtain ⟨b, hb⟩ := not_forall.mp hw
  obtain ⟨q, deg, ev⟩ := certificate_poly (n := n) a s w b
  exact ⟨q, deg, fun hz => hb ((ev x).symm.trans hz),
    fun y h => (ev y).trans ((coefficients_iff a s y).mpr h w b)⟩

variable {frame : PlacedHeader} {bits : PlacedBits frame}

/-- A missing address separates the whole placed predicate by a single polynomial.
A failed carry excludes every address, so the constant one suffices in that case. -/
theorem BasePoint.failure_polynomial {x : Fin frame.logKRam → F128}
    (bad : ¬ BasePoint frame bits x) :
    ∃ q : MvPolynomial (Fin frame.logKRam) F128, (∀ i, q.degreeOf i ≤ 2) ∧
      MvPolynomial.eval x q ≠ 0 ∧ ∀ y, BasePoint frame bits y → MvPolynomial.eval y q = 0 := by
  by_contra noPoly
  apply bad
  intro f occ g
  constructor
  · by_contra fail
    exact noPoly ⟨1, fun _ => by simp, by simp, fun _ h => (fail (h f occ g).1).elim⟩
  · by_contra fail
    obtain ⟨q, deg, ne, zero⟩ := failed_test (placedRows frame bits f g).baseAux
      (selector (.ofPlaced frame) f g) x fail
    exact noPoly ⟨q, deg, ne, fun y h => zero y (h f occ g).2⟩

/-- All completions of the address coordinates already drawn must pass.
Coordinates beyond the address width impose no further conditions. -/
def BaseRestriction (frame : PlacedHeader) (bits : PlacedBits frame) (fixed : List F128) : Prop :=
  ∀ x : Fin frame.logKRam → F128,
    (∀ i, i.val < fixed.length → x i = fixed.getD i.val 0) → BasePoint frame bits x

namespace BaseRestriction

theorem initial : BaseRestriction frame bits [] ↔ ∀ x, BasePoint frame bits x :=
  ⟨fun h x => h x (by simp), fun h x _ => h x⟩

theorem keep (fixed : List F128) (h : BaseRestriction frame bits fixed) (r : F128) :
    BaseRestriction frame bits (fixed ++ [r]) := by
  intro x hx
  apply h x
  intro i hi
  rw [hx i (by simp; omega)]
  simp only [List.getD_eq_getElem?_getD, List.getElem?_append_left hi]

/-- Every successful extension must kill the same residual on its entire slice.
This costs at most two exceptional values in total, regardless of the row count. -/
theorem bound (fixed : List F128) (bad : ¬ BaseRestriction frame bits fixed) :
    {r | BaseRestriction frame bits (fixed ++ [r])}.ncard ≤ 2 := by
  classical
  unfold BaseRestriction at bad
  obtain ⟨x, badX⟩ := not_forall.mp bad
  obtain ⟨hx, fail⟩ := not_imp.mp badX
  obtain ⟨q, deg, ne, zero⟩ := BasePoint.failure_polynomial fail
  have miss : ¬ sliceVanishes q 0 fixed := by
    intro h
    exact ne (h x (by simpa only [Nat.zero_add] using hx))
  have sub : {r | BaseRestriction frame bits (fixed ++ [r])} ⊆
      {r | sliceVanishes q 0 (fixed ++ [r])} := by
    intro r hr y hy
    exact zero y (hr y (by simpa only [Nat.zero_add] using hy))
  exact (Set.ncard_le_ncard sub).trans (sliceVanishes_card_le q 0 fixed deg miss)

/-- The base side condition fits the existing cubic read-round budget. -/
theorem carries (frame : PlacedHeader) (bits : PlacedBits frame) :
    Memory.Read.CarriesThroughRounds (BaseRestriction frame bits) :=
  ⟨keep, fun l bad => (bound l bad).trans (by decide)⟩

/-- As soon as the address is complete, the prefix specifies a unique test point. -/
theorem of_length (fixed : List F128) (len : frame.logKRam ≤ fixed.length) :
    BaseRestriction frame bits fixed ↔
      BasePoint frame bits (fun i => fixed.getD i.val 0) := by
  refine ⟨fun h => h _ (fun _ _ => rfl), ?_⟩
  intro h x hx
  have same : x = fun i => fixed.getD i.val 0 :=
    funext fun i => hx i (i.isLt.trans_le len)
  exact same.symm ▸ h

/-- The final statement of the read rounds, before the report. -/
theorem at_rounds {config : Memory.Read.ReadConfig} (ram : frame.logKRam = config.logKRam)
    (point : Memory.Read.FixedChallenges (config.logKRam + config.logT) 0) :
    BaseRestriction frame bits point.val ↔
      BasePoint frame bits (Memory.Read.pointAddress (config := config) point ∘ Fin.cast ram) := by
  have len := point.property
  exact of_length (frame := frame) (bits := bits) point.val (by omega)

/-- Appending any number of cycle challenges leaves exactly the address test.
The cast uses only the equality of the two address widths. -/
theorem at_address {n : ℕ} (ram : frame.logKRam = n) (address : Fin n → F128)
    (rest : List F128) :
    BaseRestriction frame bits (List.ofFn address ++ rest) ↔
      BasePoint frame bits (address ∘ Fin.cast ram) := by
  subst n
  refine (of_length (frame := frame) (bits := bits) (List.ofFn address ++ rest) (by simp)).trans ?_
  have same : (fun i : Fin frame.logKRam => (List.ofFn address ++ rest).getD i.val 0) =
      address := by
    funext i
    simp [List.getD_eq_getElem?_getD, List.getElem?_append_left, i.isLt]
  exact iff_of_eq (congrArg (BasePoint frame bits) same)

open Interactive Interaction Verifier Router.Cycles Integer.Bridge
open Reduce.Cycles (TableView)
open Ports.Epoch1 (CommittedRecord)

/-- The configured read certificate's final list uses the very address passed
to the late port checks. The premise ranges over the full late vector at this
one input, and cannot be recovered from a single sampled zero. -/
theorem of_late {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles} {links : CycleKeys host}
    {view : TableView admitted oracles.bundle} {placement : Placement view}
    {native : Memory.Bytecode.NativeConfiguration admitted}
    {data : PlacedBits placement.frame} (cycle : CycleResult host links placement)
    (records : StraddleFamily → oracles.bundle.Data → List CommittedRecord)
    (claims : MemoryClaims (geometry := portGeometry placement.frame) native view
      ((Crossings.fromRouter cycle.after).sources records))
    (all : ∀ z, EqAt (cycle.ports records (native := native) claims)
      (placedRows placement.frame data) z) :
    let read := Memory.Read.ConfiguredOutput.native
      (Epoch1.readPlan (portGeometry placement.frame)).toPortPlan claims.read
    BaseRestriction placement.frame data (List.ofFn (Fin.append read.aRam read.r₄)) := by
  intro read
  rw [List.ofFn_fin_append]
  have point := late_base_point (frame := placement.frame) (bits := data)
    (I := cycle.ports records (native := native) claims) all
  exact (at_address (frame := placement.frame) (bits := data) placement.ram read.aRam
    (List.ofFn read.r₄)).mpr point

end BaseRestriction

end BinaryJoltQed.Piop.Composition.Epoch1
