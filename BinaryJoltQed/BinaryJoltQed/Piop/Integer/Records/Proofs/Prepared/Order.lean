import BinaryJoltQed.Piop.Integer.Records.Defs.Prepared

/-!
# The read plan before the integer challenges

Membership and all native claims share a single sorted enumeration of the cycle
sources, with a gather index for every claim.

## Main definitions

The planned endpoints and their composition are in `Records/Defs/Prepared.lean`.

## Main results

* `prepared_order` constructs the source indices of the planned endpoints.
* `prepared_eq` identifies any increasing enumeration with the same sources.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open Bridge (SourceId)

/-- Each router code occurs in the full catalogue. -/
private theorem catalogue_mem (source : SourceId) : source ∈ sourceCatalogue := by
  cases source <;> simp [sourceCatalogue]
  all_goals rename_i chunk; fin_cases chunk <;> simp

/-- A placement without a pointer requires no M reads.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
theorem prepared_empty (counts : MOpcode → ℕ) (empty : (MOpcode.all.map counts).sum = 0) :
    preparedComposition counts = [] := by
  simp [preparedComposition, empty]

/-- With a pointer, the verifier selects precisely the membership and endpoint sources.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
theorem prepared_mem (counts : MOpcode → ℕ) (source : SourceId)
    (reserved : 0 < (MOpcode.all.map counts).sum) :
    source ∈ preparedComposition counts ↔
      source = .advice ∨ source = .imm ∨ source ∈ (plannedEndpoints counts).map Prod.snd := by
  simp only [preparedComposition, ite_eq_left reserved, List.mem_filter, catalogue_mem, true_and,
    decide_eq_true_eq]

/-- The catalogue orders the selected sources strictly, even for repeated endpoints.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
private theorem prepared_sorted (counts : MOpcode → ℕ) :
    (preparedComposition counts).Pairwise (fun x y => x.code < y.code) := by
  unfold preparedComposition
  split
  · apply List.Pairwise.filter
    decide
  · exact .nil

/-- With a pointer, the order by code and the set of sources determine the complete list.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
theorem prepared_eq (counts : MOpcode → ℕ) (sources : List SourceId)
    (reserved : 0 < (MOpcode.all.map counts).sum)
    (sorted : sources.Pairwise (fun x y => x.code < y.code))
    (same : ∀ source, source ∈ sources ↔
      source = .advice ∨ source = .imm ∨ source ∈ (plannedEndpoints counts).map Prod.snd) :
    sources = preparedComposition counts := by
  let : Std.Antisymm (fun x y : SourceId => x.code < y.code) :=
    ⟨fun _ _ h k => False.elim (Nat.lt_asymm h k)⟩
  let : Std.Irrefl (fun x y : SourceId => x.code < y.code) := ⟨fun _ => Nat.lt_irrefl _⟩
  exact sorted.eq_of_mem_iff (prepared_sorted counts)
    fun source => (same source).trans (prepared_mem counts source reserved).symm

-- CHECK: crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic
-- constructs the indices before registration. The zero weights and values below describe
-- only the source identities, as in bitz/sparse.rs::planned_native_sources.
/-- Every nonempty reservation has a read plan. Each planned endpoint has an index, and
only the two membership sources may have no endpoint.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
theorem prepared_order_for (counts : MOpcode → ℕ) (reserved : 0 < (MOpcode.all.map counts).sum)
    (endpoints : List (MOpcode × SourceId))
    (same : ∀ source, source ∈ endpoints.map Prod.snd ↔
      source ∈ (plannedEndpoints counts).map Prod.snd) :
    ∃ count, ∃ order : Bridge.SourceOrder count,
      List.ofFn order.source = preparedComposition counts ∧
      List.ofFn (fun i => ((order.endpoint i).opcode, order.source (order.endpointSource i))) =
        endpoints := by
  have members (source : SourceId) : source ∈ preparedComposition counts ↔
      source = .advice ∨ source = .imm ∨ source ∈ endpoints.map Prod.snd := by
    rw [prepared_mem counts source reserved, same]
  have increasing := prepared_sorted counts
  generalize preparedComposition counts = sources at members increasing ⊢
  have sorted : StrictMono fun index => (sources.get index).code :=
    fun _ _ h => List.pairwise_iff_get.mp increasing _ _ h
  have injective : Function.Injective sources.get :=
    fun _ _ h => sorted.injective (congrArg SourceId.code h)
  have locate (index : Fin endpoints.length) :
      ∃ i, sources.get i = (endpoints.get index).2 := by
    apply List.mem_iff_get.mp
    exact (members _).mpr (.inr (.inr
      (List.mem_map_of_mem (f := Prod.snd) (endpoints.get_mem index))))
  choose index correct using locate
  obtain ⟨advice, ha⟩ := List.mem_iff_get.mp ((members .advice).mpr (.inl rfl))
  obtain ⟨imm, hi⟩ := List.mem_iff_get.mp ((members .imm).mpr (.inr (.inl rfl)))
  let endpoint := fun i : Fin endpoints.length =>
    (⟨(endpoints.get i).1, (endpoints.get i).2, fun _ _ => 0, 0⟩ : Bridge.PrimitiveEndpoint)
  have recover : (fun i => ((endpoint i).opcode, sources.get (index i))) = endpoints.get :=
    funext fun i => Prod.ext rfl (correct i)
  refine ⟨sources.length, ⟨endpoints.length, endpoint, sources.get, sorted, index, correct,
    advice, ha, imm, hi, ?_⟩, List.ofFn_get sources,
    (congrArg List.ofFn recover).trans (List.ofFn_get endpoints)⟩
  intro j
  rcases (members _).mp (sources.get_mem j) with h | h | h
  · exact .inr (.inl (injective (h.trans ha.symm)))
  · exact .inr (.inr (injective (h.trans hi.symm)))
  · obtain ⟨entry, mem, eq⟩ := List.mem_map.mp h
    obtain ⟨i, rfl⟩ := List.mem_iff_get.mp mem
    exact .inl ⟨i, injective ((correct i).trans eq)⟩

/-- The gather indices recover the opcode and source at every position in the inventory.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
theorem prepared_order (counts : MOpcode → ℕ) (reserved : 0 < (MOpcode.all.map counts).sum) :
    ∃ count, ∃ order : Bridge.SourceOrder count,
      List.ofFn order.source = preparedComposition counts ∧
      List.ofFn (fun i => ((order.endpoint i).opcode, order.source (order.endpointSource i))) =
        plannedEndpoints counts :=
  prepared_order_for counts reserved _ (fun _ => Iff.rfl)

-- keep: (b) a reserved DIVW slot still compares before sign extension with no live records.
example :
    let divw : MOpcode := .inr .divw
    let capacity := fun op : MOpcode => if op = divw then 1 else 0
    let sparse : List SourceId := [.rs2, .rs2, .keysDiffer, .shouldBranch, .rs2,
      .rdOut, .positionOneHot 0, .positionOneHot 1]
    plannedEndpoints capacity =
      (plannedLeaves divw).map (divw, ·) ++ sparse.map (divw, ·) := by
  intro divw capacity sparse
  have single : liveBlocks capacity = [⟨divw, 1, 0, 0⟩] := by rfl
  rw [plannedEndpoints, single, List.flatMap_cons, List.flatMap_nil, List.append_nil]
  exact congrArg ((plannedLeaves divw).map (divw, ·) ++ ·)
    (show plannedSparseEndpoints capacity = sparse.map (divw, ·) from rfl)

end BinaryJoltQed.Piop.Integer.Records
