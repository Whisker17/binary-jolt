import BinaryJoltQed.Piop.Integer.EndpointStatements
import BinaryJoltQed.Piop.Integer.Proofs.Stage

/-!
# Primitive evaluations at the front of the registered list

Evaluating the primitive reads on live records gives the registered claims for the sources with
direct openings.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Hosted Records Bridge Verifier.Transcript

namespace Endpoints

/-- Truth of a single endpoint on the given records. -/
def Valid (plan : ConfiguredLayout) (records : MOpcode → ℕ → MRecord) (claim : MEndpoint) :=
  claim.value = claim.evaluate plan records

/-- The native and advice filters together preserve every claim. -/
theorem ofList_holds (xs : List MEndpoint) (plan : ConfiguredLayout)
    (records : MOpcode → ℕ → MRecord) :
    (MEndpoints.ofList xs).Holds plan records ↔ ∀ c ∈ xs, Valid plan records c := by
  unfold MEndpoints.Holds MEndpoints.ofList Valid
  simp only [List.mem_append, List.mem_filter]
  refine forall_congr' fun c => ?_
  cases c.source.router <;> simp

/-- Truth of the concatenated registrations is truth of both registrations. -/
theorem append_holds (front sparse : MEndpoints) (plan : ConfiguredLayout)
    (records : MOpcode → ℕ → MRecord) :
    (front.append sparse).Holds plan records ↔
      front.Holds plan records ∧ sparse.Holds plan records := by
  simp only [MEndpoints.Holds, MEndpoints.append, List.mem_append]
  grind

/-- All primitive reads are in the word domain, and flags use only column zero. -/
private theorem readBound (op : MOpcode) (column : List (RecordSource × ℕ))
    (hc : column ∈ columnReads op) (term : RecordSource × ℕ) (ht : term ∈ column) :
    term.2 < 2 ^ wordBits ∧ (∀ f, term.1 = .flag f → term.2 = 0) := by
  obtain ⟨view, _, hv⟩ := List.mem_flatMap.mp hc
  obtain ⟨bit, hb, rfl⟩ := List.mem_map.mp hv
  have width : op.width ≤ 64 := by cases op <;> simp [MOpcode.width]
  rw [List.mem_range] at hb
  cases view <;> simp [ViewKind.bitWidth] at hb <;>
    simp [RecordSource.viewReads] at ht <;> norm_num [wordBits] <;> grind

variable (plan : ConfiguredLayout) (weight : Fin (2 ^ plan.system.logBits) → F128)
    (entry : MOpcode × RecordSource)

/-- The live-read functional distributes over a sum of bit tables. -/
private noncomputable def readSum :
    (ℕ → ℕ → ℕ → F128) →+ F128 where
  toFun := sourceSum plan weight entry
  map_zero' := by
    unfold sourceSum
    apply Finset.sum_eq_zero
    intro slot _
    split <;> simp
  map_add' x y := by
    unfold sourceSum
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun slot _ => ?_
    cases plan.layout.slotRecord slot with
    | none => simp
    | some pair =>
      obtain ⟨op, index⟩ := pair
      simp only [Pi.add_apply, ite_add_zero, List.sum_map_add, mul_add]

/-- A coefficient can be multiplied into every read before summing. -/
private theorem readSum_mul (read : ℕ → ℕ → ℕ → F128) (v : F128) :
    sourceSum plan weight entry read * v =
      readSum plan weight entry (fun s i b => read s i b * v) := by
  change _ = sourceSum plan weight entry (fun s i b => read s i b * v)
  unfold sourceSum
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun slot _ => ?_
  cases plan.layout.slotRecord slot with
  | none => simp
  | some pair =>
    obtain ⟨op, index⟩ := pair
    simp only [ite_mul, zero_mul, ← List.sum_map_mul_right, mul_assoc]

-- CHECK: crates/binary-jolt-verifier/src/bitz/leaves/source.rs::LeafSource::reads
-- identifies each bit read by the native router or the advice commitment.
/-- Move the record and word sums inside the live-read functional. Only the
primitive bits named by the source are read, including bit zero for a flag. -/
theorem primitiveReadSum (records : MOpcode → ℕ → MRecord)
    (read : MRecord → Fin (2 ^ wordBits) → F128)
    (reads : ∀ (r : MRecord) (b : Fin (2 ^ wordBits)),
      (∀ f, entry.2 = .flag f → b.val = 0) →
      read r b = bitValue (entry.2.read r entry.1.width b)) :
    (∑ index ∈ Finset.range (plan.layout.counts entry.1), ∑ bit : Fin (2 ^ wordBits),
      sourceSum plan weight entry (fun _ i b => if i = index ∧ b = bit.val then 1 else 0) *
        read (records entry.1 index) bit) =
    sourceSum plan weight entry (fun _ i b =>
      bitValue (entry.2.read (records entry.1 i) entry.1.width b)) := by
  simp only [readSum_mul, ← map_sum]
  change sourceSum _ _ _ _ = _
  unfold sourceSum
  refine Finset.sum_congr rfl fun slot _ => ?_
  cases plan.layout.slotRecord slot with
  | none => rfl
  | some pair =>
    obtain ⟨op, i⟩ := pair
    by_cases active : op = entry.1 ∧ i < plan.layout.counts op
    · obtain ⟨rfl, live⟩ := active
      simp only [live, and_self, ↓reduceIte]
      apply congrArg List.sum
      refine List.map_congr_left fun col hc => congrArg (_ * ·) ?_
      apply congrArg List.sum
      refine List.map_congr_left fun term ht => ?_
      by_cases same : term.1 = entry.2
      · have member : col.1 ∈ columnReads entry.1 := by
          rw [(List.mem_zipIdx hc).2.2]
          exact List.getElem_mem _
        obtain ⟨bound, flag⟩ := readBound _ _ member term ht
        let b : Fin (2 ^ wordBits) := ⟨term.2, bound⟩
        have eq (j : Fin (2 ^ wordBits)) : term.2 = j.val ↔ b = j := by rw [Fin.ext_iff]
        simpa [same, Finset.sum_apply, eq, ite_mul, ite_and, live, b] using
          reads (records entry.1 i) b (fun f h => flag f (same.trans h))
      · simp [same]
    · simp [active]

/-- Moving the two sums inside the live-read functional recovers each primitive read. -/
private theorem primitiveEvaluation (records : MOpcode → ℕ → MRecord)
    (source : MSource) (value : F128)
    (reads : ∀ (r : MRecord) (b : Fin (2 ^ wordBits)),
      (∀ f, entry.2 = .flag f → b.val = 0) →
      source.read r b = bitValue (entry.2.read r entry.1.width b)) :
    MEndpoint.evaluate ⟨entry.1, source, fun index bit =>
      sourceSum plan weight entry (fun _ i b => if i = index ∧ b = bit.val then 1 else 0),
      value⟩ plan records =
    sourceSum plan weight entry (fun _ i b =>
      bitValue (entry.2.read (records entry.1 i) entry.1.width b)) := by
  exact primitiveReadSum plan weight entry records (fun r b => source.read r b) reads

/-- The primitive source identity transfers to precisely the pieces with direct openings. -/
theorem front_holds (stage : IntegerStage) (records : MOpcode → ℕ → MRecord)
    (w : Fin (2 ^ stage.plan.system.logBits) → F128) (values : Fin stage.sources.pieceCount → F128) :
    (frontEndpoints stage w values).Holds stage.plan records ↔
      ∀ piece, (stage.sources.kind piece).IsDecoder = false →
        values piece = ∑ bit, stage.catalogue.binding.weight w piece bit *
          bitValue (stage.plan.bitsOf records bit) := by
  rw [frontEndpoints, ofList_holds, List.forall_mem_filterMap]
  refine forall_congr' fun piece => ?_
  rw [imp_iff_right (List.mem_finRange piece), stage.catalogue.kind,
    primitive_source_value stage records w piece]
  generalize stage.catalogue.entry piece = pair
  obtain ⟨op, src⟩ := pair
  cases src with
  | gap | quotient => simp [RecordSource.kind, PieceKind.IsDecoder]
  | word field =>
    have kind : (RecordSource.word field).kind.IsDecoder = false := by cases field <;> rfl
    simp only [kind, forall_const, Option.some.injEq, forall_eq', Valid]
    rw [primitiveEvaluation stage.plan w (op, .word field) records (.word field) _ (by
      intro r b _
      rfl)]
  | flag field =>
    simp only [RecordSource.kind, PieceKind.IsDecoder, forall_const, Option.some.injEq,
      forall_eq', Valid]
    rw [primitiveEvaluation stage.plan w (op, .flag field) records (.flag field) _ (by
      intro r b h
      rw [MSource.read, ite_eq_left (h field rfl)]
      rfl)]

end Endpoints

end BinaryJoltQed.Piop.Integer
