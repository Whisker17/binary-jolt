import BinaryJoltQed.Piop.Integer.PhaseStatements
import BinaryJoltQed.Piop.Hosted.Proofs.Statements
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Statements
import BinaryJoltQed.Piop.Integer.Proofs.Cycle
import BinaryJoltQed.Piop.Integer.Proofs.Endpoint.Ranks
import BinaryJoltQed.Piop.Integer.Proofs.Payload
import BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse
import BinaryJoltQed.Piop.CubicRounds

/-!
# Proofs for sparse checks, hosted members and the bridge draws

## Main definitions

The propositions are in `Piop/Integer/PhaseStatements.lean`.

## Main results

* `sparseInput_of_front`: `SparseInputOfFront`.
* `sparseBatch_exists`: `SparseBatchExists`.
* `sparseInput_of_prologue`: `SparseInputOfPrologue`.
* `integerMember_terms_agree`: `IntegerMemberTermsAgree`.
* `integerHost_complete`: `IntegerHostComplete`.
* `integerHost_round_by_round_sound`: `IntegerHostRoundByRoundSound`.
* `integerHost_knowledge_sound`: `IntegerHostKnowledgeSound`.
* `sparseReplay_refines`: `SparseReplayRefines`.
* `coverageReplay_refines`: `CoverageReplayRefines`.
* `preparationReplay_refines`: `PreparationReplayRefines`.
* `emptyCoverage_knowledge_sound`: `EmptyCoverageKnowledgeSound`.
* `emptyPreparation_knowledge_sound`: `EmptyPreparationKnowledgeSound`.
* `emptyBridgeReplay_refines`: `EmptyBridgeReplayRefines`.
* `sparseRouting_exists`: `SparseRoutingExists`.
* `registered_leaf_value`: `RegisteredLeafValue`.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction Hosted Records Bridge Verifier.Transcript
open Verifier.Stages (runReplay_bind_ok)

/-- Translating a level into a sufficiently large payload preserves its weighted sum. -/
private theorem translated_claim {n : ℕ} (levels : ExponentSchedule n)
    (payload : levels.Payload) (level : Fin levels.nonterminalCount)
    (claim : AuxiliaryClaim levels level) (size : ℕ)
    (fits : tableOffset levels levels.nonterminalCount ≤ size) :
    (∑ s ∈ Finset.range size, packedWeight levels level claim s *
      packedAuxiliary levels payload s) =
      ∑ i, claim.weight i * bitValue (levels.tablesOf payload level i) := by
  have step (i : ℕ) : tableOffset levels (i + 1) =
      tableOffset levels i + 2 ^ levels.logBits (i + 1) := by
    simp [tableOffset, List.range_succ]
  have mono : Monotone (tableOffset levels) := monotone_nat_of_le_succ fun i => by
    rw [step]
    exact Nat.le_add_right _ _
  have bound := (mono level.isLt).trans fits
  rw [step] at bound
  let place := fun i : Fin (2 ^ levels.logBits (level.val + 1)) => tableOffset levels level + i.val
  symm
  refine Finset.sum_of_injOn place (fun i _ j _ h => Fin.ext (Nat.add_left_cancel h)) ?_ ?_ ?_
  · intro i _
    exact Finset.mem_range.mpr ((Nat.add_lt_add_left i.isLt _).trans_le bound)
  · intro s _ outside
    unfold packedWeight
    dsimp only
    split
    · rename_i inside
      exact False.elim (outside ⟨⟨_, inside.2⟩, Finset.mem_univ _, Nat.add_sub_of_le inside.1⟩)
    · exact zero_mul _
  · intro i _
    simp [place, packedWeight, packedAuxiliary, ExponentSchedule.tablesOf, i.isLt]

/-- The front and the record checks supply the sparse input. -/
theorem sparseInput_of_front : SparseInputOfFront := by
  intro stage earlier split data shape input front route checks
  obtain ⟨decoders, _, _, auxiliary⟩ := front.2
  refine ⟨checks, ?_, ?_⟩
  · intro j
    have bound : j.val < (List.finRange shape.decoderPieces.length).length := by simp
    have left := route.decoder.length_eq.symm ▸ bound
    have pair := route.decoder.get left bound
    simp only [List.get_eq_getElem, List.getElem_finRange] at pair
    have mem := List.getElem_mem (l := (stage.claims split).decoder) left
    obtain ⟨_, value, _, block, present, opcode, project⟩ := pair
    obtain ⟨index, found⟩ := List.mem_iff_getElem?.mp present
    have dec := (route.valid.2.1 _ (List.getElem_mem (l := shape.decoderPieces) j.isLt)).1
    refine ⟨index, block, found, opcode, opcode.symm ▸ dec, ?_⟩
    have records : (stage.sourcesForSparse shape data).records index =
        recordAt stage.plan.layout.counts (stage.plan.recordsOf (stage.witness data.1))
          block.opcode := by
      funext i
      have dims := (Endpoints.dimensions stage.plan block (route.blocks ▸ present)).1
      simp [IntegerStage.sourcesForSparse, ConfiguredLayout.sparseSources, SparseSources.records,
        found, dims, recordAt]
    rw [records]
    exact value.symm.trans ((decoders _ mem).trans (project _))
  · intro aux found c
    have weights := route.weights
    have count : aux.claimCount = stage.levels.nonterminalCount := by
      have length : shape.auxiliaryClaims = stage.levels.nonterminalCount := by
        simpa only [List.length_ofFn] using congrArg List.length weights
      simpa [SparseShape.auxiliaryClaims, found] using length
    let level := Fin.cast count c
    have weight := congrArg (fun xs => xs[c.val]?) weights
    have value := congrArg (fun xs => xs[c.val]?) route.values
    have valid : c.val < shape.auxiliaryClaims := by
      simp [SparseShape.auxiliaryClaims, found]
    have live : c.val < stage.levels.nonterminalCount := level.isLt
    simp only [List.getElem?_ofFn, c.isLt, valid, live, ↓reduceDIte, Option.some.injEq] at weight value
    dsimp only
    erw [weight]
    exact value.trans ((auxiliary level).trans
      (translated_claim stage.levels data.2 level _ _ (route.capacity aux found).2).symm)

section Interpolation

open MvPolynomial

variable {K : Type} [Field K] {n : ℕ}

/-- Substitute one coordinate into a univariate polynomial. -/
private noncomputable def inCoordinate (i : Fin n) (p : Polynomial K) :
    MvPolynomial (Fin n) K :=
  ∑ k ∈ Finset.range (p.natDegree + 1), C (p.coeff k) * X i ^ k

/-- The substituted polynomial evaluates at just the selected coordinate. -/
private theorem eval_inCoordinate (i : Fin n) (p : Polynomial K) (x : Fin n → K) :
    eval x (inCoordinate i p) = p.eval (x i) := by
  simp [inCoordinate, Polynomial.eval_eq_sum_range]

/-- Substitution contributes no degree in any other coordinate. -/
private theorem degree_inCoordinate (i j : Fin n) (p : Polynomial K) :
    (inCoordinate i p).degreeOf j ≤ if j = i then p.natDegree else 0 := by
  refine (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun k hk => ?_)
  refine (degreeOf_C_mul_le _ _ _).trans ?_
  by_cases same : j = i
  · simpa [same] using Nat.le_of_lt_succ (Finset.mem_range.mp hk)
  · simp [same, degreeOf_X_pow_of_ne k same]

/-- Interpolating on the whole field also handles bounds larger than its cardinality. -/
private theorem interpolation_nodes [Fintype K] [DecidableEq K] (d : ℕ) :
    ∃ s : Finset K, s.card - 1 ≤ d ∧
      ∀ p : Polynomial K, p.natDegree ≤ d → ∀ x,
        (Lagrange.interpolate s id p.eval).eval x = p.eval x := by
  classical
  by_cases enough : d + 1 ≤ (Finset.univ : Finset K).card
  · obtain ⟨s, _, size⟩ := Finset.exists_subset_card_eq enough
    refine ⟨s, by omega, fun p bound x => ?_⟩
    have small : p.degree < (s.card : WithBot ℕ) :=
      Polynomial.degree_le_natDegree.trans_lt (by exact_mod_cast (show p.natDegree < s.card by omega))
    exact congrArg (Polynomial.eval x)
      (Lagrange.eq_interpolate (Function.injective_id.injOn) small).symm
  · refine ⟨Finset.univ, by omega, fun p _ x => ?_⟩
    exact Lagrange.eval_interpolate_at_node _ Function.injective_id.injOn (Finset.mem_univ x)

/-- Interpolate one free coordinate at a time, leaving degree zero on fixed coordinates. -/
private theorem interpolate_face [Fintype K] (f : (Fin n → K) → K) (d : Fin n → ℕ)
    (lines : ∀ x i, ∃ p : Polynomial K, p.natDegree ≤ d i ∧
      ∀ a, f (Function.update x i a) = p.eval a)
    (free : Finset (Fin n)) (base : Fin n → K) :
    ∃ p : MvPolynomial (Fin n) K,
      (∀ j, p.degreeOf j ≤ if j ∈ free then d j else 0) ∧
      ∀ x, (∀ j ∉ free, x j = base j) → eval x p = f x := by
  classical
  induction free using Finset.induction_on generalizing base with
  | empty =>
    refine ⟨C (f base), by simp, fun x fixed => ?_⟩
    rw [eval_C, show x = base from funext fun j => fixed j (by simp)]
  | @insert i free fresh ih =>
    obtain ⟨nodes, size, interpolate⟩ := interpolation_nodes (K := K) (d i)
    choose poly degree evaluates using fun a => ih (Function.update base i a)
    refine ⟨∑ a ∈ nodes, poly a * inCoordinate i (Lagrange.basis nodes id a), ?_, ?_⟩
    · intro j
      refine (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun a ha => ?_)
      refine (degreeOf_mul_le _ _ _).trans ((Nat.add_le_add (degree a j)
        (degree_inCoordinate _ _ _)).trans ?_)
      by_cases same : j = i
      · simpa [same, fresh, Lagrange.natDegree_basis Function.injective_id.injOn ha] using size
      · simp [same]
    · intro x fixed
      obtain ⟨line, bound, agrees⟩ := lines x i
      have sample (a : K) : eval x (poly a) = line.eval a := by
        rw [← agrees]
        have onFace := evaluates a (Function.update x i a) (by
          intro j outside
          by_cases same : j = i
          · simp [same]
          · simp [same, fixed j (by simp [same, outside])])
        have independent : (poly a).degreeOf i = 0 := Nat.eq_zero_of_le_zero (by
          simpa [fresh] using degree a i)
        rw [← onFace]
        refine eval₂Hom_congr' rfl ?_ rfl
        intro j hj _
        have ne : j ≠ i := by
          rintro rfl
          exact (mem_vars_iff_degreeOf_ne_zero.mp hj) independent
        simp [ne]
      have value := interpolate line bound (x i)
      rw [← agrees, Function.update_eq_self] at value
      simpa only [Lagrange.interpolate_apply, Polynomial.eval_finsetSum, Polynomial.eval_mul,
        Polynomial.eval_C, map_sum, map_mul, eval_inCoordinate, sample] using value

end Interpolation

/-- Public member data, with the two oracle-dependent functions erased. -/
private def template (m : HostedMemberData) : HostedMemberData :=
  { m with summand := fun _ => 0, endpoints := fun _ _ => 0 }

/-- Neither changing the records nor changing the payload affects the public data. -/
private theorem fixed_templates (shape : SparseShape) (input : PrologueInput shape)
    (draws : Fin shape.drawCount → F128) (a b : SparseSources shape) :
    (shape.sparseMembers input a draws).map template =
      (shape.sparseMembers input b draws).map template := by
  unfold SparseShape.sparseMembers
  rw [List.map_append, List.map_append, List.map_flatMap, List.map_flatMap]
  refine congrArg₂ List.append ?_ ?_
  · apply List.flatMap_congr
    intro i _
    cases shape.blocks[i]? with
    | none => rfl
    | some block =>
      simp only [SparseShape.blockMembers, List.map_append]
      refine congrArg₂ List.append ?_ ?_
      · split <;> simp only [List.map_cons, List.map_nil, template, comparisonMember]
      · split <;> simp only [List.map_cons, List.map_nil, template, decoderMember]
  · split <;> simp only [List.map_cons, List.map_nil, template, auxiliaryMember]

/-- The message size and terminal depend only on the public comparison target. -/
private theorem fixed_wire (flags : List Bool) (xs : List HostedMemberData) :
    (List.zipWith wireMember flags xs).map template =
      List.zipWith (fun flag m => template (wireMember flag m)) flags (xs.map template) := by
  rw [List.map_zipWith, List.zipWith_map_right]
  congr 1

/-- A wire format is valid when it preserves the terminal and every round has positive degree. -/
private def ValidWire (flag : Bool) (m : HostedMemberData) : Prop :=
  (∀ j, 0 < m.degrees j) ∧
    (TerminalMatchesSummand m → TerminalMatchesSummand (wireMember flag m))

/-- The comparison target determines the number of values on the wire. -/
private theorem comparison_wire (op : MOpcode) (n : ℕ) (records : ℕ → MRecord)
    (tau : Fin n → F128) (xi : Fin 6 → F128) (alpha beta : F128) (live : ℕ) :
    ValidWire ((comparisonOf op).target != .signedDivisor)
      (comparisonMember op n records tau xi alpha beta live) := by
  refine ⟨?_, fun h => h⟩
  intro j
  dsimp only [comparisonMember]
  split_ifs <;> decide

/-- The omission flags follow the same block order as the prologue, including empty blocks. -/
private theorem wire_alignment (shape : SparseShape) (input : PrologueInput shape)
    (sources : SparseSources shape) (draws : Fin shape.drawCount → F128) :
    List.Forall₂ ValidWire (omittedSigns shape) (shape.sparseMembers input sources draws) := by
  unfold omittedSigns SparseShape.sparseMembers
  apply List.rel_append
  · rw [List.range_eq_range', ← List.zipIdx_map_snd, List.flatMap_map]
    let flags := fun block : Block =>
      (if SparseShape.hasComparison block.opcode then
        [(comparisonOf block.opcode).target != .signedDivisor] else []) ++
      (if SparseShape.hasDecoder block.opcode then [false] else [])
    suffices aligned : ∀ entries : List (Block × ℕ), entries ⊆ shape.blocks.zipIdx →
        List.Forall₂ ValidWire ((entries.map Prod.fst).flatMap flags)
          (entries.flatMap fun e => match shape.blocks[e.2]? with
          | none => []
          | some block => shape.blockMembers input sources draws e.2 block) by
      have pairs := aligned shape.blocks.zipIdx (by rfl)
      rw [List.zipIdx_map_fst] at pairs
      exact pairs
    intro entries subset
    induction entries with
    | nil => exact .nil
    | cons entry rest ih =>
      obtain ⟨block, i⟩ := entry
      obtain ⟨_, bound, eq⟩ := List.mem_zipIdx (subset (List.mem_cons_self ..))
      simp only [Nat.zero_add, Nat.sub_zero] at bound eq
      rw [List.map_cons, List.flatMap_cons, List.flatMap_cons]
      refine List.rel_append ?_ (ih fun _ h => subset (List.mem_cons_of_mem _ h))
      have found : shape.blocks[i]? = some block := by rw [List.getElem?_eq_getElem bound, eq]
      simp only [flags, found, SparseShape.blockMembers]
      apply List.rel_append
      · split
        · exact .cons (comparison_wire ..) .nil
        · exact .nil
      · split
        · refine .cons ⟨?_, fun h => h⟩ .nil
          intro j
          dsimp only [decoderMember]
          split <;> decide
        · exact .nil
  · split
    · rename_i empty
      simp [empty]
    · rename_i aux found
      simp only [found, Option.toList_some, List.map_cons, List.map_nil]
      exact .cons ⟨fun _ => Nat.zero_lt_succ _, fun h => h⟩ .nil

/-- A property of each correctly shortened member holds throughout the wire list. -/
private theorem forall_wire {flags : List Bool} {xs : List HostedMemberData}
    (aligned : List.Forall₂ ValidWire flags xs) (P : HostedMemberData → Prop)
    (step : ∀ flag m, m ∈ xs → ValidWire flag m → P (wireMember flag m)) :
    ∀ m ∈ List.zipWith wireMember flags xs, P m := by
  induction aligned with
  | nil => simp
  | cons valid _ ih =>
    rw [List.zipWith_cons_cons, List.forall_mem_cons]
    exact ⟨step _ _ (by simp) valid, ih fun f m h => step f m (List.mem_cons_of_mem _ h)⟩

/-- A represented member at one host index, evaluated on the given oracle data. -/
private noncomputable def description {bundle : OracleBundle} (batch : SparseBatch bundle)
    (data : bundle.Data) (i : Fin batch.shapes.length) : HostedMemberData :=
  ⟨(batch.shapes.get i).windowLength, (batch.shapes.get i).degrees, batch.claims i,
    fun x => MvPolynomial.eval x ((batch.members i).summand data),
    (batch.shapes.get i).outputCount, (batch.members i).outputs data, batch.register i, batch.terminal i⟩

/-- A member with this public template has a bounded polynomial and the stated output arity. -/
private theorem realize_member (spec m : HostedMemberData) (same : template m = template spec)
    (bounded : DegreesBounded m) :
    ∃ p : MvPolynomial (Fin spec.variableCount) F128,
      (∀ j, p.degreeOf j ≤ spec.degrees j) ∧
      ∃ outputs : (Fin spec.variableCount → F128) → Fin spec.endpointCount → F128,
        m = { spec with summand := fun x => MvPolynomial.eval x p, endpoints := outputs } := by
  obtain ⟨poly, degree, evaluates⟩ := interpolate_face m.summand m.degrees bounded Finset.univ 0
  have represents : (fun x => MvPolynomial.eval x poly) = m.summand :=
    funext fun x => evaluates x (by simp)
  obtain ⟨n, d, c, f, k, out, register, term⟩ := m
  cases spec
  simp only [template, HostedMemberData.mk.injEq] at same
  obtain ⟨rfl, hd, rfl, _, rfl, _, hr, ht⟩ := same
  cases hd
  cases hr
  cases ht
  exact ⟨poly, fun j => by simpa using degree j, out, by rw [represents]⟩

/-- Assemble the members in wire order, with a common public shape for all oracle inputs. -/
private theorem realize_batch (bundle : OracleBundle) (specs : List HostedMemberData)
    (actual : bundle.Data → List HostedMemberData)
    (positive : ∀ m ∈ specs, ∀ j, 0 < m.degrees j)
    (fixed : ∀ data, (actual data).map template = specs.map template)
    (bounded : ∀ data, ∀ m ∈ actual data, DegreesBounded m) :
    ∃ batch : SparseBatch bundle,
      (∀ i, (batch.shapes.get i).defers = false ∧
        ∀ view, (batch.members i).expectedFinalClaim view =
          batch.terminal i view.windowPoint view.ownOutputs) ∧
      ∀ data, actual data = List.ofFn (description batch data) := by
  induction specs generalizing actual with
  | nil =>
    refine ⟨⟨[], noMembers, fun i => i.elim0, fun i => i.elim0, fun i => i.elim0⟩, fun i => i.elim0, ?_⟩
    intro data
    simpa using fixed data
  | cons spec specs ih =>
    have split (data : bundle.Data) : ∃ m ms, actual data = m :: ms ∧
        template m = template spec ∧ ms.map template = specs.map template := by
      have eq := fixed data
      cases found : actual data with
      | nil => simp [found] at eq
      | cons m ms => exact ⟨m, ms, rfl, by simpa [found] using eq⟩
    choose head tail list_eq head_eq tail_eq using split
    simp only [list_eq, List.forall_mem_cons] at bounded
    obtain ⟨positive, rest⟩ := List.forall_mem_cons.mp positive
    obtain ⟨batch, correct, descriptions⟩ := ih tail rest tail_eq (fun data => (bounded data).2)
    choose poly degree outputs represented using fun data =>
      realize_member spec (head data) (head_eq data) (bounded data).1
    let shape : MemberShape := ⟨spec.variableCount, spec.degrees, positive, spec.endpointCount, false⟩
    let member : HostedMember bundle shape :=
      ⟨poly, degree, outputs, fun view => spec.terminal view.windowPoint view.ownOutputs⟩
    let combined : SparseBatch bundle := {
      shapes := shape :: batch.shapes
      members := fun i => Fin.cases (motive := fun j =>
        HostedMember bundle ((shape :: batch.shapes).get j)) member batch.members i
      claims := Fin.cons spec.inputClaim batch.claims
      register := fun i => Fin.cases (motive := fun j =>
        (Fin ((shape :: batch.shapes).get j).windowLength → F128) →
          (Fin ((shape :: batch.shapes).get j).outputCount → F128) → List SparsePending)
        spec.register batch.register i
      terminal := fun i => Fin.cases (motive := fun j =>
        (Fin ((shape :: batch.shapes).get j).windowLength → F128) →
          (Fin ((shape :: batch.shapes).get j).outputCount → F128) → F128)
        spec.terminal batch.terminal i }
    refine ⟨combined, ?_, ?_⟩
    · intro i
      refine Fin.cases ?_ (fun j => ?_) i
      · exact ⟨rfl, fun _ => rfl⟩
      · exact correct j
    · intro data
      rw [list_eq, represented, descriptions]
      exact (List.ofFn_succ (n := batch.shapes.length) (f := description combined data)).symm

/-- The host can use the prologue's members with the stated degrees and message sizes. -/
theorem sparseBatch_exists : SparseBatchExists := by
  intro bundle shape input sources draws valid
  let wire := fun s => List.zipWith wireMember (omittedSigns shape)
    (shape.sparseMembers input s draws)
  let base : SparseSources shape := ⟨fun _ _ => dummyRecord (.inl .mul), fun _ => 0⟩
  have positive : ∀ m ∈ wire base, ∀ j, 0 < m.degrees j := by
    apply forall_wire (wire_alignment shape input base draws)
    intro flag m _ spec
    cases flag <;> exact spec.1
  have fixed (data : bundle.Data) : (wire (sources data)).map template = (wire base).map template := by
    unfold wire
    rw [fixed_wire, fixed_wire, fixed_templates shape input draws (sources data) base]
  have bounded (data : bundle.Data) : ∀ m ∈ wire (sources data), DegreesBounded m := by
    apply forall_wire (wire_alignment shape input (sources data) draws)
    intro flag m mem _
    have degree := sparseMembers_degreesBounded shape valid input (sources data) draws m mem
    cases flag <;> exact degree
  obtain ⟨batch, correct, descriptions⟩ := realize_batch bundle (wire base)
    (fun data => wire (sources data)) positive fixed bounded
  exact ⟨batch, correct, fun data =>
    ⟨(wire_alignment shape input (sources data) draws).length_eq, descriptions data⟩⟩

/-- Integer bit patterns enumerate exactly the host's Boolean assignments, low bit first. -/
private theorem cube_sum_eq {n : ℕ} (p : MvPolynomial (Fin n) F128) :
    Records.cubeSum (fun x => MvPolynomial.eval x p) = Hosted.cubeSum p := by
  unfold Records.cubeSum Hosted.cubeSum
  rw [← finFunctionFinEquiv.symm.sum_comp (fun b : Fin n → Fin 2 =>
    MvPolynomial.eval ((![0, 1] : Fin 2 → F128) ∘ b) p)]
  refine Finset.sum_congr rfl fun i _ => ?_
  suffices h : (fun j : Fin n => boolField (i.val.testBit j)) =
      (![0, 1] : Fin 2 → F128) ∘ finFunctionFinEquiv.symm i by rw [h]
  funext j
  simp only [Function.comp_apply, boolField, Nat.testBit_eq_decide_div_mod_eq,
    decide_eq_true_eq, ← finFunctionFinEquiv_symm_apply_val]
  generalize finFunctionFinEquiv.symm i j = b
  fin_cases b <;> rfl

/-- Each host index selects its corresponding sparse member. -/
private theorem represented_member {bundle : OracleBundle} {shape : SparseShape}
    {input : PrologueInput shape} {sources : bundle.Data → SparseSources shape}
    {draws : Fin shape.drawCount → F128} {batch : SparseBatch bundle}
    (rep : batch.Represents shape input sources draws) (data : bundle.Data)
    (i : Fin batch.shapes.length) (P : HostedMemberData → Prop)
    (step : ∀ flag m, m ∈ shape.sparseMembers input (sources data) draws →
      ValidWire flag m → P (wireMember flag m)) : P (description batch data i) := by
  apply forall_wire (wire_alignment shape input (sources data) draws) P step
  rw [(rep.2 data).2]
  exact List.mem_ofFn.mpr ⟨i, rfl⟩

/-- The prologue supplies all the host's integer claims and the separate sign checks. -/
theorem sparseInput_of_prologue : SparseInputOfPrologue := by
  intro bundle nativeShape native shape input sources draws batch data claims rep output honest
  refine ⟨⟨?_, ?_⟩, output.2⟩
  · intro i
    exact (Fin.append_left claims batch.claims i).trans (honest i)
  · intro i
    have truth := represented_member rep data i MemberClaimHolds (by
      intro flag m mem _
      cases flag <;> exact output.1 m mem)
    exact (Fin.append_right claims batch.claims i).trans
      (truth.symm.trans (cube_sum_eq ((batch.members i).summand data)))

/-- Each integer terminal agrees with its summand at the host point. -/
theorem integerMember_terms_agree : IntegerMemberTermsAgree := by
  intro bundle shape shapes native members integer
  cases integer with
  | absent => exact ⟨fun i => i.elim0, rfl⟩
  | cycles view plan weights pending agrees =>
    exact ⟨cycleMember_termsAgree native view plan weights pending agrees, rfl⟩
  | bytecode view certificate weights bitPoint cyclePoint draws =>
    exact ⟨recordMember_terms_agree view certificate weights bitPoint cyclePoint draws native, rfl⟩
  | outer sparse input sources draws batch valid rep =>
    constructor
    · intro i _ data point
      have terminal := represented_member rep data i TerminalMatchesSummand (by
        intro flag m mem wire
        exact wire.2 (sparseMembers_terminalMatch sparse valid input (sources data) draws m mem))
      rw [(rep.1 i).2]
      exact terminal (tailPoint (batch.shapes.get i).windowLength point)
    · unfold deferralCount
      rw [List.filter_eq_nil_iff.mpr]
      · rfl
      · intro member mem
        obtain ⟨i, rfl⟩ := List.mem_iff_get.mp mem
        rw [(rep.1 i).1]
        decide

/-- The integer batches are perfectly complete. -/
theorem integerHost_complete : IntegerHostComplete := by
  intro bundle shape shapes native members terms integer
  obtain ⟨agreement, count⟩ := integerMember_terms_agree native members integer
  exact host_complete native members ⟨terms, agreement⟩ (by simp [count])

/-- Round-by-round soundness of the integer batches. -/
theorem integerHost_round_by_round_sound : IntegerHostRoundByRoundSound := by
  intro bundle shape shapes native members terms integer
  exact host_round_by_round_sound native members
    ⟨terms, (integerMember_terms_agree native members integer).1⟩

/-- Knowledge soundness of the integer batches. -/
theorem integerHost_knowledge_sound : IntegerHostKnowledgeSound := by
  intro bundle shape shapes native members terms integer
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (integerHost_round_by_round_sound native members terms integer)

/-- Each successful round removes the next coordinate of the replay point. -/
private theorem round_draws {n : ℕ} {point : Fin n → F128} {stream unused : List F128}
    (accepted : (drawRoundPoint n).runReplay stream = .ok (point, unused)) :
    stream = List.ofFn point ++ unused := by
  induction n generalizing stream with
  | zero => cases accepted; simp
  | succ n ih =>
    rw [drawRoundPoint] at accepted
    obtain ⟨first, rest, draw, accepted⟩ := runReplay_bind_ok accepted
    cases stream with
    | nil => cases draw
    | cons head tail =>
      cases draw
      obtain ⟨remaining, _, drawn, returned⟩ := runReplay_bind_ok accepted
      cases returned
      rw [List.ofFn_cons, List.cons_append, ← ih drawn]
      rfl

/-- Sparse replay consumes exactly the prologue's draws.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify` -/
theorem sparseReplay_refines : SparseReplayRefines := by
  intro bundle shape input data draws nonce stream unused accepted
  simp only [runSparse] at accepted
  obtain ⟨⟨⟩, rest, phase, accepted⟩ := runReplay_bind_ok accepted
  have unchanged : stream = rest := by
    by_cases empty : shape.prologueLoss = 0
    · rw [ite_eq_left empty] at phase
      split at phase <;> cases phase
      rfl
    · rw [ite_eq_right empty] at phase
      exact nonce_draws phase
  rw [unchanged]
  constructor
  · exact Bridge.ReplayProofs.grouped_draws accepted
  · have evaluate (count : ℕ) (values : Fin count → F128) :
        (sparseDraw (PrologueInput shape) bundle count input).eval data
          (sparseTranscript count values) = ([], updateOutput input count values, data) := by
      cases count <;> rfl
    exact evaluate _ _

/-- Registration replay groups the same endpoint and membership claims by source.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
theorem coverageReplay_refines : CoverageReplayRefines := by
  intro bundle view data values nonce stream unused output accepted
  unfold runCoverage at accepted
  obtain ⟨⟨⟩, _, phase, accepted⟩ := runReplay_bind_ok accepted
  rw [nonce_draws phase]
  obtain ⟨point, _, first, rest⟩ := runReplay_bind_ok accepted
  obtain ⟨coefficients, _, second, result⟩ := runReplay_bind_ok rest
  cases result
  exact ⟨by rw [round_draws first, round_draws second, List.append_assoc], rfl⟩

/-- Preparation replay checks coverage and produces the same record and read claims.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
theorem preparationReplay_refines : PreparationReplayRefines := by
  intro bundle view data certificate point readCount input contribution nonce stream unused output accepted
  unfold runPreparation at accepted
  split at accepted
  case isFalse => cases accepted
  rename_i covered
  obtain ⟨_, _, absorb, rest⟩ := runReplay_bind_ok accepted
  cases absorb
  obtain ⟨⟨⟩, _, phase, rest⟩ := runReplay_bind_ok rest
  rw [nonce_draws phase]
  obtain ⟨pointer, _, first, rest⟩ := runReplay_bind_ok rest
  obtain ⟨reads, _, second, result⟩ := runReplay_bind_ok rest
  cases result
  refine ⟨by rw [round_draws first, round_draws second, List.append_assoc], ?_, ?_⟩
  · exact List.forall_mem_cons.mpr ⟨decide_eq_true covered, fun _ h => nomatch h⟩
  · change ((input, RecordPreparation.mk contribution
        (Fin.append pointer reads ∘ Fin.castAdd readCount)
        (Fin.append pointer reads ∘ Fin.natAdd (pointerDrawCount view certificate))), data) = _
    simp only [Function.comp_def, Fin.append_left, Fin.append_right]

/-- A script with no messages or draws is sound if passing its checks implies the input language. -/
private theorem checked_sound {bundle : OracleBundle} {Stmt : Type}
    (script : Choreo.OracleScript Stmt bundle Unit bundle OracleProtocolSpec.done)
    (language : Set (Stmt × bundle.Data))
    (checked : ∀ stmt data, (∀ check ∈ ((script stmt).eval data ⟨⟩).1, check.holds = true) →
      (stmt, data) ∈ language) :
    (Choreo.oracleVerifier script).rbrSoundnessUsing language Set.univ
      ⟨Choreo.uniformDraw OracleProtocolSpec.done⟩ (fun _ => 0) := by
  rw [OracleVerifier.rbrSoundnessUsing_iff]
  refine ⟨{
    toFun := fun _ _ input => input ∈ language
    emptyTranscript := fun _ h => h
    proverMove := fun _ _ _ _ h _ => h
    fullTranscript := ?_ }, ?_⟩
  · rintro path history ⟨stmt, data⟩ outside accepted
    rw [Choreo.oracleVerifier_validAcceptance_iff] at accepted
    exact outside (checked stmt data accepted.1)
  · intro input outside move next path receiver history
    exact le_of_eq (prEvent_eq_zero_of_forall_not _ _ fun _ h => outside h.2)

/-- With no M table, registration accepts exactly zero endpoints. -/
theorem emptyCoverage_knowledge_sound : EmptyCoverageKnowledgeSound := by
  intro bundle count
  refine Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (checked_sound (emptyCoverageProtocol (O := bundle) count) {_input | count = 0} ?_)
  intro values data checks
  exact of_decide_eq_true (checks ⟨_, decide (count = 0)⟩ (List.mem_cons_self ..))

/-- With no M contribution the verifier still checks the other counts. -/
theorem emptyPreparation_knowledge_sound : EmptyPreparationKnowledgeSound := by
  intro bundle sourceCount readCount
  refine Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (checked_sound (emptyRecordPreparation (O := bundle) (sourceCount := sourceCount)
      (readCount := readCount)) {input | input.1.otherCounts = input.1.advice} ?_)
  intro input data checks
  have covered : 0 + input.otherCounts = input.advice :=
    of_decide_eq_true (checks ⟨_, decide (0 + input.otherCounts = input.advice)⟩ (List.mem_cons_self ..))
  exact (zero_add _).symm.trans covered

/-- Both empty checks preserve the stream and agree with their protocols. -/
theorem emptyBridgeReplay_refines : EmptyBridgeReplayRefines := by
  intro bundle data endpointCount sourceCount readCount values input stream registration preparation
  refine ⟨?_, ?_, rfl, rfl⟩
  · change _ ↔ ∀ check ∈ ([⟨"native endpoints require a live M table", decide (endpointCount = 0)⟩] :
      List Choreo.VerifierCheck),
      check.holds = true
    by_cases empty : endpointCount = 0 <;>
      simp [runEmptyCoverage, empty, failWith, FS.runReplay, pure]
  · change _ ↔ ∀ check ∈ ([⟨"advice coverage", decide (0 + input.otherCounts = input.advice)⟩] :
      List Choreo.VerifierCheck), check.holds = true
    by_cases covered : input.otherCounts = input.advice <;>
      simp [runEmptyPreparation, covered, failWith, FS.runReplay, pure]

/-- Every split of the configured leaves has a sparse input. -/
theorem sparseRouting_exists : SparseRoutingExists := by
  intro stage query leaf coefficients splits claims
  let split : stage.Split := ⟨query, leaf, coefficients, splits⟩
  exact ⟨stage.sparseShape split, stage.sparseInput split, (configured_routing stage split).1⟩

/-- A nonzero local coefficient must come from a column that reads this source bit. -/
private theorem coefficient_support (layout : ConfiguredLayout)
    (weight : Fin (2 ^ layout.system.logBits) → F128) (entry : MOpcode × RecordSource)
    (index bit : ℕ)
    (nonzero : sourceSum layout weight entry (fun _ i b =>
      if i = index ∧ b = bit then 1 else 0) ≠ 0) :
    ∃ column ∈ columnReads entry.1, (entry.2, bit) ∈ column := by
  by_contra absent
  apply nonzero
  refine Finset.sum_eq_zero fun slot _ => ?_
  cases layout.layout.slotRecord slot with
  | none => rfl
  | some pair =>
    obtain ⟨op, i⟩ := pair
    dsimp only
    split
    · rename_i active
      obtain ⟨rfl, _⟩ := active
      apply List.sum_eq_zero
      rw [List.forall_mem_map]
      intro col present
      apply mul_eq_zero_of_right
      apply List.sum_eq_zero
      rw [List.forall_mem_map]
      rintro ⟨source, b⟩ read
      split_ifs with same hit
      · have mem : col.1 ∈ columnReads entry.1 := by
          rw [(List.mem_zipIdx present).2.2]
          exact List.getElem_mem _
        change source = entry.2 at same
        have column : b = bit := hit.2
        exact (absent ⟨col.1, mem, by rwa [same, column] at read⟩).elim
      all_goals rfl
    · rfl

/-- Every logical flag read is at column zero, including the gap's high bit. -/
private theorem flag_column (op : MOpcode) (field : RecordFlag) (bit : ℕ)
    (used : ∃ column ∈ columnReads op, (RecordSource.flag field, bit) ∈ column) : bit = 0 := by
  obtain ⟨column, mem, read⟩ := used
  obtain ⟨view, _, mapped⟩ := List.mem_flatMap.mp mem
  obtain ⟨_, _, rfl⟩ := List.mem_map.mp mapped
  cases view <;> simp [RecordSource.viewReads] at read <;> grind

/-- A routed leaf is a front endpoint whose source agrees on every logical read. -/
private theorem primitive_endpoint (stage : IntegerStage) (records : MOpcode → ℕ → MRecord)
    (weight : Fin (2 ^ stage.plan.system.logBits) → F128) (piece : Fin stage.sources.pieceCount)
    (router : CycleSource) (routed : (stage.catalogue.entry piece).2.router = some router) :
    let entry := stage.catalogue.entry piece
    let value := ∑ bit, stage.catalogue.binding.weight weight piece bit *
      bitValue (stage.plan.bitsOf records bit)
    ∃ source : MSource,
      Endpoints.Valid stage.plan records ⟨entry.1, source, fun index bit =>
        sourceSum stage.plan weight entry fun _ i b => if i = index ∧ b = bit.val then 1 else 0,
        value⟩ ∧
      ∀ (r : MRecord) (bit : Fin (2 ^ wordBits)),
        (∃ column ∈ columnReads entry.1, (entry.2, bit.val) ∈ column) →
        source.read r bit = bitValue (entry.2.read r entry.1.width bit) := by
  let values := fun p => ∑ bit, stage.catalogue.binding.weight weight p bit *
    bitValue (stage.plan.bitsOf records bit)
  have trueClaims := (Endpoints.front_holds stage records weight values).mpr (fun _ _ => rfl)
  rw [frontEndpoints, Endpoints.ofList_holds, List.forall_mem_filterMap] at trueClaims
  have valid := trueClaims piece (List.mem_finRange piece)
  generalize stage.catalogue.entry piece = entry at routed valid ⊢
  obtain ⟨op, src⟩ := entry
  cases src with
  | quotient | gap => contradiction
  | word field => exact ⟨.word field, valid _ rfl, fun _ _ _ => rfl⟩
  | flag field =>
    refine ⟨.flag field, valid _ rfl, ?_⟩
    intro r bit used
    rw [MSource.read, ite_eq_left (flag_column op field bit used)]
    rfl

/-- A native split has the same value after mapping it onto the bridge tiles. -/
theorem registered_leaf_value : RegisteredLeafValue := by
  intro stage view plan data piece weight source entry records routed live agree mapped
  obtain ⟨primitive, valid, reads⟩ :=
    primitive_endpoint stage records weight piece (plan.source source) routed
  let claim : MEndpoint := ⟨entry.1, primitive, fun index bit =>
    sourceSum stage.plan weight entry fun _ i b => if i = index ∧ b = bit.val then 1 else 0,
    ∑ bit, stage.catalogue.binding.weight weight piece bit * bitValue (stage.bits data.1 bit)⟩
  let table := fun (rank : Fin (2 ^ view.logRecords)) (bit : Fin (2 ^ wordBits)) =>
    if rank.val < view.live then view.virtualSource source data rank bit else 0
  have onTiles := Endpoints.virtualEvaluation view stage.plan claim records table live (by
    intro rank hr index found bit nonzero
    have used := coefficient_support stage.plan weight entry index bit nonzero
    exact (ite_eq_left hr).trans ((agree rank hr index found bit used).trans (reads _ bit used).symm))
  have supported : WeightsOnLive view.live mapped := by
    intro rank bit outside
    exact ite_eq_right (Nat.not_lt.mpr outside)
  refine ⟨supported, Eq.trans ?_ (onTiles.trans valid.symm)⟩
  refine Finset.sum_congr rfl fun rank _ => Finset.sum_congr rfl fun bit _ => ?_
  by_cases hr : rank.val < view.live
  · have same : mapped rank bit = claim.onTiles stage.plan rank bit := by
      change (if rank.val < view.live then sourceSum stage.plan weight entry
        (fun _ i b => if stage.plan.rankRecord rank = some (entry.1, i) ∧ b = bit.val
          then 1 else 0) else 0) = _
      rw [ite_eq_left hr, MEndpoint.onTiles]
      have zero : sourceSum stage.plan weight entry (fun _ _ _ => 0) = 0 := by
        refine Finset.sum_eq_zero fun slot _ => ?_
        split <;> simp
      cases stage.plan.rankRecord rank with
      | none => simp only [reduceCtorEq, false_and, ↓reduceIte, zero]
      | some pair =>
        obtain ⟨op, index⟩ := pair
        by_cases matchesOp : op = entry.1
        · simp only [matchesOp, claim, Option.some.injEq, Prod.mk.injEq, true_and, ↓reduceIte]
          simp only [eq_comm (a := index)]
        · simp only [claim, Option.some.injEq, Prod.mk.injEq, matchesOp, false_and, ↓reduceIte, zero]
    rw [same]
    simp [table, hr]
  · simp [supported rank bit (Nat.le_of_not_lt hr), table, hr]

end BinaryJoltQed.Piop.Integer
