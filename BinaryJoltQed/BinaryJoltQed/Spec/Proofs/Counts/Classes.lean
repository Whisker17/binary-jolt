import BinaryJoltQed.Constraints.Run.Defs.Honest.Epoch1
import BinaryJoltQed.Constraints.Run.Proofs.Counts

/-!
# Crossing classes of a machine run

A crossing access has a class exactly when it has a family, and its class lies in that family's
catalogue. The crossing count of a family is therefore the sum of its class counts. An honest
epoch-1 witness has exactly one record of the cycle's class per crossing cycle, so its records of
each class number the run's crossings of that class.
-/

namespace BinaryJoltQed.Constraints.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Rv64i.StraddleRecord (recordsAt)
open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Piop.Reduce.Ports (StraddlePair)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

/-- The class catalogue of a family has no repeated pair. -/
theorem familyPairs_nodup (fam : StraddleFamily) : (familyPairs fam).Nodup := by
  cases fam <;> decide

/-- Every class in a family's catalogue belongs to that family. -/
theorem pairFamily_of_mem {fam : StraddleFamily} {pair : StraddlePair}
    (h : pair ∈ familyPairs fam) : pairFamily pair = fam := by
  have all : ∀ p ∈ familyPairs fam, pairFamily p = fam := by cases fam <;> decide
  exact all pair h

/-- The catalogue includes every offset at which the kind crosses a word. -/
private theorem pair_mem (kind : Bytecode.AccessKind) {off : ℕ}
    (bound : off < 8) (cross : 8 < off + kind.width) :
    (⟨kind, off⟩ : StraddlePair) ∈ familyPairs (pairFamily ⟨kind, off⟩) := by
  have listed : ∀ o : Fin 8, 8 < o.val + kind.width →
      (⟨kind, o.val⟩ : StraddlePair) ∈ familyPairs (pairFamily ⟨kind, o.val⟩) := by
    cases kind <;> decide
  exact listed ⟨off, bound⟩ cross

/-- At a located crossing the row selects a kind of the access's width and family. -/
private theorem crossing_spec {K : ℕ} (w : Window K) (σ : State K) (i : Instr) :
    match crossingPair w σ i with
    | none => crossingFamily w σ i = none
    | some pair => crossingFamily w σ i = some (pairFamily pair) ∧
        pair ∈ familyPairs (pairFamily pair) := by
  cases i <;> try rfl
  case load op rd rs1 imm | store op rd rs1 imm =>
    simp only [crossingPair, crossingFamily]
    cases loc : w.locate (σ.read rs1 + sext imm) op.width with
    | none => rfl
    | some pos =>
      obtain ⟨idx, off⟩ := pos
      have bound := ((locate_spec w _ op.width idx off (by cases op <;> decide)).mp loc).2.1
      by_cases cross : 8 < off + op.width
      · simp only [ite_eq_left cross, Instr.accessKind]
        first
        | by_cases discard : rd = 0 <;> simp only [discard, ↓reduceIte] <;>
            cases op <;> simp only [LoadOp.width] at cross <;>
            first | exact ⟨rfl, pair_mem _ bound cross⟩ | omega
        | cases op <;> exact ⟨rfl, pair_mem _ bound cross⟩
      · simp [cross]

/-- An access has a class exactly when it crosses a word, and the class names the family of the
crossing. A byte load to `x0` has no class and cannot cross. -/
theorem crossingFamily_eq_map_crossingPair {K : ℕ} (w : Window K) (σ : State K) (i : Instr) :
    crossingFamily w σ i = (crossingPair w σ i).map pairFamily := by
  have spec := crossing_spec w σ i
  cases h : crossingPair w σ i <;> rw [h] at spec
  · exact spec
  · exact spec.1

/-- The class of a crossing access lies in the catalogue of its family: its offset is below eight
and the access extends past the word. -/
theorem crossingPair_mem {K : ℕ} {w : Window K} {σ : State K} {i : Instr} {pair : StraddlePair}
    (h : crossingPair w σ i = some pair) : pair ∈ familyPairs (pairFamily pair) := by
  have spec := crossing_spec w σ i
  rw [h] at spec
  exact spec.2

/-- The crossing count of a family is the sum of its class counts. -/
theorem crossingCount_eq_sum {K : ℕ} (prog : Program) (w : Window K) (σ₀ : State K) (T : ℕ)
    (fam : StraddleFamily) :
    crossingCount prog w σ₀ T fam =
      ((familyPairs fam).map (crossingClassCount prog w σ₀ T)).sum := by
  rw [← List.sum_toFinset _ (familyPairs_nodup fam)]
  change _ = ∑ pair ∈ (familyPairs fam).toFinset, crossingClassCount prog w σ₀ T pair
  simp only [crossingCount, crossingClassCount, filter_range_count]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  obtain stopped | ⟨σ, before⟩ := (run prog w j σ₀).eq_none_or_eq_some
  · simp [stopped]
  obtain missing | ⟨i, fetch⟩ := (prog σ.pc).eq_none_or_eq_some
  · simp [before, missing]
  obtain absent | ⟨pair, h⟩ := (crossingPair w σ i).eq_none_or_eq_some
  · simp [before, fetch, crossingFamily_eq_map_crossingPair, absent]
  simp only [before, fetch, Option.bind_some, crossingFamily_eq_map_crossingPair, h]
  by_cases hf : pairFamily pair = fam
  · subst fam
    rw [Finset.sum_eq_single_of_mem pair (List.mem_toFinset.mpr (crossingPair_mem h))]
    · simp
    · intro other _ ne
      simp [Ne.symm ne]
  · rw [Finset.sum_eq_zero]
    · simp [hf]
    · intro other mem
      have ne : pair ≠ other := by
        rintro rfl
        exact hf (pairFamily_of_mem (List.mem_toFinset.mp mem))
      simp [ne]

/-- In an honest epoch-1 witness of a run whose state exists at every cycle below `T`, the
records of class `pair` number exactly the crossings of that class. Each crossing cycle has one
record, of its class, and no other cycle has one. -/
theorem Epoch1.HonestEncoding.classRecords {cfg : Configuration} {encode : IntegerEncoder}
    {widths : ChunkWidths} {pub : PublicRows (logKRam widths) (logKBytecode widths)}
    {prog : Program} {w : Window (2 ^ logKRam widths)} {σ₀ : State (2 ^ logKRam widths)}
    {T : ℕ} {table : Fin T → Fin 256 → Bool} {straddle : List StraddleRecord}
    {integer : List MRecord}
    (honest : Epoch1.HonestEncoding cfg encode widths pub prog w σ₀ T table straddle integer)
    (total : ∀ j < T, (run prog w j σ₀).isSome) (pair : StraddlePair) :
    (straddle.filter (·.pair == pair)).length = crossingClassCount prog w σ₀ T pair := by
  unfold crossingClassCount
  rw [filter_length_by_index straddle StraddleRecord.cycle honest.straddleInTrace,
    filter_range_count]
  refine Finset.sum_congr rfl fun j hj => ?_
  have lt := Finset.mem_range.mp hj
  obtain ⟨σ, before⟩ := Option.isSome_iff_exists.mp (total j lt)
  obtain ⟨i, _, _, _, fetch, _, _, _, _, _, _, records⟩ := honest.cycles ⟨j, lt⟩ σ before
  simp only [before, fetch, Option.bind_some]
  rw [crossingFamily_eq_map_crossingPair] at records
  cases h : crossingPair w σ i with
  | none =>
    simp only [h, Option.map_none, recordsAt] at records
    rw [records]
    rfl
  | some p =>
    simp only [h, Option.map_some] at records
    obtain ⟨r, singleton, _, _⟩ := records
    have same := honest.classes ⟨j, lt⟩ σ i p before fetch h r (by simp [singleton])
    unfold recordsAt at singleton
    by_cases e : p = pair <;> simp [singleton, same, e]

end BinaryJoltQed.Constraints.Run
