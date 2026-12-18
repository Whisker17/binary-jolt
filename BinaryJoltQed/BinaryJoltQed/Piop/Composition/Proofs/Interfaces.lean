import BinaryJoltQed.Piop.Composition.Statements
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Configured
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Configured
import BinaryJoltQed.Piop.Memory.Read.Defs.PortLanguages
import BinaryJoltQed.Piop.Memory.Value.Defs.Languages
import BinaryJoltQed.Piop.Memory.Value.Proofs.Relation
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Columns
import BinaryJoltQed.Piop.Router.Cycles.Proofs.Languages
import BinaryJoltQed.Piop.Router.Cycles.Proofs.OpeningValues
import BinaryJoltQed.Piop.Router.Slots.Defs.Languages
import BinaryJoltQed.Piop.Router.Slots.Proofs.Configured

/-!
# Agreement of consecutive batches

Each projection passes openings at the points where the prover reported them.

## Main definitions

`RouterClaims` and `MemoryClaims` keep the fields needed by the later batches.

## Main results

* `outer_terms` and `slots_of_outer` connect the native terminal to the five routers.
* `cycles_of_slots` identifies the five input sums at the same slot point.
* `gather_openings` identifies the openings shared with the gather.
* `value_of_read` keeps the port writes and protection contribution in the RAM history.
* `original_agrees` and `extended_agrees` identify the last queries to the original sheets.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Hosted Verifier.Transcript Integer.Bridge Router Memory Reduce.Ports

variable {bundle : OracleBundle} {admitted : Verifier.Admitted}
  {domain : Slots.TraceDomain} {oracles : Slots.MachineOracles domain}
  (tables : Slots.MachineTables oracles) (load : Bool) (tau : Fin (6 + domain.logT) → F128)

open Protocol
open EvalContext (mleAt slice)
open private extend_eq extend_constant from BinaryJoltQed.Piop.Router.Cycles.Proofs.OpeningValues

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

/-- Fixing all the row and cycle coordinates evaluates the interpolated lane at that point. -/
private theorem outer_factor_eval (point : Fin (6 + domain.logT) → F128)
    (factor : Fin 64 → Fin (2 ^ domain.logT) → F128) :
    Slots.outerFactor (domain := domain) ⟨List.ofFn point, by simp⟩ factor =
      MvPolynomial.eval point (MvPolynomial.MLE'
        (Protocol.SpartanOuter.rowCycleCube (logT := domain.logT) factor ∘
          finFunctionFinEquiv.symm)) := by
  have fixed : (Spartan.columnPoint (List.ofFn point) (Fin.elim0 : Fin 0 → F128) :
      Fin (6 + domain.logT) → F128) = point := by
    funext i
    simp [Spartan.columnPoint, List.getD, i.isLt]
  rw [Slots.outerFactor, Spartan.eval_restrictTable_zero, fixed,
    CompPoly.CMlPolynomialEval.eval_ofFn_eq_MvPolynomial_MLE']
  rfl

-- CHECK: crates/binary-jolt-verifier/src/claims/spartan_outer.rs::SpartanOuterSymbolic::output_expression
/-- The verifier's terminal evaluates the equality factor and the three multilinear
lane factors at the native tail point. -/
theorem outer_terms : NativeTermsAgree (outerNative tables load tau) := by
  intro data point claim
  have cubic : ∀ i, (outerPolynomial tables load tau data).degreeOf i ≤ 3 := by
    intro i
    unfold outerPolynomial
    refine (MvPolynomial.degreeOf_mul_le i _ _).trans (Nat.add_le_add
      (MvPolynomial.MLE_degreeOf _ i) (show _ ≤ 2 from ?_))
    refine (MvPolynomial.degreeOf_add_le i _ _).trans (max_le ?_ ?_)
    · exact (MvPolynomial.degreeOf_mul_le i _ _).trans
        (Nat.add_le_add (MvPolynomial.MLE_degreeOf _ i) (MvPolynomial.MLE_degreeOf _ i))
    · exact (MvPolynomial.MLE_degreeOf _ i).trans (by decide)
  have equality : MvPolynomial.eval point (MvPolynomial.MLE'
      (fun index => Protocol.eq tau (Protocol.bits index))) = Protocol.eq tau point := by
    rw [← CompPoly.CMlPolynomialEval.eval_ofFn_eq_MvPolynomial_MLE',
      Cycles.eval_table_eq_mleAt, extend_eq]
  simp only [outerNative, boundedPolynomial, ite_eq_left cubic]
  simp [Slots.NativeRouting.configured, outer_factor_eval, outerPolynomial, equality]

-- CHECK: crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream
/-- A true joint report gives the native slot input even when a sparse member extends
the window beyond the native rounds. -/
theorem slots_of_outer {shapes : List MemberShape} (members : HostedMembers oracles.bundle shapes)
    (result : HostOutput (outerShape domain.logT) shapes) (data : oracles.bundle.Data)
    (reported : (result, data) ∈ hostOutputLanguage (outerNative tables load tau) members) :
    (slotInput (domain := domain) (shapes := shapes) result, data) ∈
      Slots.inputLanguage (Slots.NativeRouting.configured tables load) := by
  let point := tailPoint (6 + domain.logT) result.1
  let input := slotInput (domain := domain) (shapes := shapes) result
  have fixed : input.outerPoint = ⟨List.ofFn point, by simp [point]⟩ := by
    apply Subtype.ext
    change List.ofFn (fun i : Fin 6 => point (Fin.castAdd domain.logT i)) ++
      List.ofFn (fun i => point (Fin.natAdd 6 i)) = _
    rw [← List.ofFn_fin_append, Fin.append_castAdd_natAdd]
  have values : result.2.2.1 = (outerNative tables load tau).values data point := reported.1
  change (result.2.2.1 0, result.2.2.1 1, result.2.2.1 2) =
    (Slots.NativeRouting.configured tables load).factorTriple input.outerPoint data
  rw [fixed, values]
  rfl

variable {geometry : PortGeometry} {view : Reduce.Cycles.TableView admitted bundle}
  (native : Bytecode.NativeConfiguration admitted) (trace : bundle.Data → BitTable admitted)
  (records : bundle.Data → List Rv64i.StraddleRecord)

open private mleAt_two_digits mleAt_three_digits mleAt_append from
  BinaryJoltQed.Piop.Router.Cycles.Proofs.Languages

/-- The configured selector separates over the disjoint digits of the slot point. -/
private theorem selector_product (x : Fin 17 → F128) (witness : BitTable admitted)
    (r : Tables.LaneRouter) (j : Fin (2 ^ admitted.logT)) :
    mleAt (fun i => x (r.selectSlot i))
      (fun a => Tables.select admitted.widths (fieldTable witness) native.pub r a j) =
      selectors native x witness r 0 j * selectors native x witness r 1 j *
        selectors native x witness r 2 j := by
  cases r with
  | variant =>
    have hPoint : (fun i => x (Tables.LaneRouter.variant.selectSlot i)) = slice x 10 6 := by
      funext i; fin_cases i <;> rfl
    rw [hPoint]
    simp [selectors]
    rfl
  | memory =>
    have hPoint : (fun i => x (Tables.LaneRouter.memory.selectSlot i)) =
        Fin.append (slice x 6 3) (slice x 11 4) := by funext i; fin_cases i <;> rfl
    rw [hPoint]
    simp [selectors]
    exact mleAt_two_digits _ _ (fun a => Tables.posTable (fieldTable witness) 0 a j)
      (fun b => Tables.accessKind admitted.widths (fieldTable witness) native.pub b j)
  | shift =>
    have hPoint : (fun i => x (Tables.LaneRouter.shift.selectSlot i)) =
        Fin.append (Fin.append (slice x 6 3) (slice x 9 3)) (slice x 12 3) := by
      funext i; fin_cases i <;> rfl
    rw [hPoint]
    exact mleAt_three_digits _ _ _ (fun a => Tables.posTable (fieldTable witness) 0 a j)
      (fun b => Tables.posTable (fieldTable witness) 1 b j)
      (fun c => Tables.shiftKind admitted.widths (fieldTable witness) native.pub c j)
  | compare =>
    have hPoint : (fun i => x (Tables.LaneRouter.compare.selectSlot i)) =
        Fin.append (Fin.append (slice x 6 3) (slice x 9 3)) (slice x 14 3) := by
      funext i; fin_cases i <;> rfl
    rw [hPoint]
    exact mleAt_three_digits _ _ _ (fun a => Tables.posTable (fieldTable witness) 0 a j)
      (fun b => Tables.posTable (fieldTable witness) 1 b j)
      (fun c => Tables.keyKind admitted.widths (fieldTable witness) native.pub c j)
  | branch =>
    have hEmpty (p : Fin 0 → F128) (f : Fin (2 ^ 0) → F128) : mleAt p f = f 0 := by
      simp [mleAt, Protocol.eq]
    refine (hEmpty _ _).trans ?_
    simp [Tables.select, selectors]

open CPoly

/-- On Boolean cycles each restricted polynomial reads the corresponding table entry. -/
private theorem cycle_sum (columns : Fin 5 → Fin (2 ^ admitted.logT) → F128) :
    (∑ v : Fin admitted.logT → Fin 2,
      (Cycles.cycleProduct (Cycles.FixedCycleCoordinates.initial admitted) columns).eval
        (![0, 1] ∘ v)) = ∑ j, ∏ i, columns i j := by
  rw [← finFunctionFinEquiv.sum_comp (fun j => ∏ i, columns i j)]
  refine Finset.sum_congr rfl fun v _ => ?_
  have grid : (![0, 1] : Fin 2 → F128) ∘ v = fun i => ((v i : ℕ) : F128) := by
    funext i
    change (![0, 1] : Fin 2 → F128) (v i) = _
    generalize v i = bit
    fin_cases bit <;> simp
  rw [grid, Fin.prod_univ_five]
  simp only [Cycles.cycleProduct, Cycles.restrictedCycleTable, Cycles.FixedCycleCoordinates.initial,
    CMvPolynomial.eval_mul, Spartan.eval_restrictTable_boolean, Spartan.columnPoint_nil,
    CompPoly.CMlPolynomialEval.eval_ofFn_boolean]

-- CHECK: crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::CycleGeometry::term
/-- The cycle sums use the five folds in catalogue order. They read the same straddle
records and the same public bytecode as the slot batch. -/
theorem cycles_of_slots (load advice store : Bool) (phase : Option Cycles.LinkPhase)
    (linked : Cycles.LinkedStatement Unit phase)
    (slots : Slots.Output ⟨admitted.logT⟩) (data : bundle.Data)
    (reported : (slots, data) ∈ Slots.outputLanguage (Slots.NativeRouting.configured
      (machineTables (bundle := bundle) native trace records) load)) :
    let input : Cycles.Input admitted :=
      ⟨slots.input.cyclePoint, slots.claims.slotPoint,
        fun index => slots.claims.folds (Cycles.memberCatalogueRouter index)⟩
    (linked, data) ∈ (routers (bundle := bundle) native trace records input load advice store
      phase).toMemberBatch.inputLanguage := by
  intro input index
  have folds := ((Slots.configured_languages_iff_tables _ _
    (machineTables (bundle := bundle) native trace records) load data).2 slots).mp reported
  change (∑ v : Fin admitted.logT → Fin 2,
    (Cycles.cycleProduct (Cycles.FixedCycleCoordinates.initial admitted)
      (factors native trace records input load index data)).eval (![0, 1] ∘ v)) =
    slots.claims.folds (Cycles.memberCatalogueRouter index)
  rw [cycle_sum, folds]
  unfold Slots.MachineTables.foldAt
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Fin.prod_univ_five]
  let router := Cycles.memberCatalogueRouter index
  let selected := selectors native slots.claims.slotPoint (trace data) router.toLane
  let col := factors native trace records input load index data
  change col 0 j * col 1 j * selected 0 j * selected 1 j * selected 2 j =
    col 0 j * col 1 j * mleAt (fun i => slots.claims.slotPoint (router.toLane.selectSlot i))
      (fun a => Tables.select admitted.widths (fieldTable (trace data)) native.pub router.toLane a j)
  rw [selector_product native]
  simp only [selected, mul_assoc]

variable {shape : Spec.Shape} {inst : Spec.Instance shape}

open Integer (multilinearAt)
open private equality_weight from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Configured

/-- The bridge and the native router use the same little-endian interpolation weights. -/
private theorem bridge_mle {n : ℕ} (point : Fin n → F128) (table : Fin (2 ^ n) → F128) :
    multilinearAt point table = mleAt point table := by
  simp only [mleAt, multilinearAt, equality_weight]

open private initial_table from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter
open private extend_add extend_scale extend_indicator extend_word extend_sum extend_pair from
  BinaryJoltQed.Piop.Router.Cycles.Proofs.OpeningValues

open EvalContext (eqAt)
open Router.Cycles

/-- A decoded record comes from a family whose capacity reserves at least one slot. -/
private theorem decoded_family (inst : Spec.Instance shape) (w : Witness shape)
    (r : Rv64i.StraddleRecord) (mem : r ∈ inst.decodeStraddle w) :
    (PortGeometry.ofAdmitted inst.admitted).occupied
      (if r.kind.isStore then .store else .load) = true := by
  unfold Spec.Instance.decodeStraddle at mem
  obtain ⟨fam, _, live⟩ := List.mem_flatMap.mp mem
  obtain ⟨slot, hs, entry⟩ := List.mem_filterMap.mp live
  obtain ⟨pair, found, encoded⟩ := Option.bind_eq_some_iff.mp entry
  have listed := List.mem_of_find?_eq_some found
  have kinds : ∀ pair ∈ fam.port.pairs,
      (if pair.kind.isStore then StraddleFamily.store else .load) = fam.port := by
    cases fam <;> decide
  have which : (if r.kind.isStore then StraddleFamily.store else .load) = fam.port := by
    split at encoded
    · cases encoded
      exact kinds pair listed
    · contradiction
  rw [which]
  have hdr : fam.port.headerFamily = fam := by cases fam <;> rfl
  have bound := List.mem_range.mp hs
  simp only [PortGeometry.ofAdmitted, (Spec.acceptedFields inst).1, hdr]
  simpa [bne_iff_ne] using Nat.ne_zero_of_lt bound

/-- Omitted families contribute zero at every cycle, even for arbitrary sheets. -/
private theorem absent_count (inst : Spec.Instance shape) (w : Witness shape) (store : Bool)
    (missing : (PortGeometry.ofAdmitted inst.admitted).occupied
      (if store then .store else .load) ≠ true) {T : ℕ} (j : Fin T) :
    (Constraints.Run.familyCount (inst.decodeStraddle w) store j : F128) = 0 := by
  have empty : ((Rv64i.StraddleRecord.recordsAt (inst.decodeStraddle w) j.val).filter
      fun r => r.kind.isStore == store) = [] := by
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro r h
    obtain ⟨atCycle, kind⟩ := List.mem_filter.mp h
    apply missing
    rw [← beq_iff_eq.mp kind]
    exact decoded_family inst w r (List.mem_filter.mp atCycle).1
  simp only [Constraints.Run.familyCount, empty, List.length_nil, Nat.cast_zero]

/-- A family count occupies a single index of the Variant source. -/
private theorem count_extension {n : ℕ} (inst : Spec.Instance shape) (w : Witness shape)
    (store : Bool) (x : Fin 10 → F128) (r : Fin n → F128) (k : ℕ) (hk : k < 2 ^ 10) :
    mleAt r (fun j => mleAt x (fun s => if s.val = k then
      Constraints.Run.familyCount (inst.decodeStraddle w) store j else 0)) =
    (if (PortGeometry.ofAdmitted inst.admitted).occupied (if store then .store else .load)
    then eqAt x k * mleAt r (Constraints.Run.familyCount (inst.decodeStraddle w) store) else 0) := by
  have single (c : F128) : mleAt x (fun s => if s.val = k then c else 0) = eqAt x k * c := by
    rw [← extend_indicator x k hk]
    simp only [mleAt, Finset.sum_mul, mul_assoc, ite_mul, zero_mul, one_mul]
  simp only [single, extend_scale]
  by_cases missing : (PortGeometry.ofAdmitted inst.admitted).occupied
      (if store then .store else .load) = true
  · rw [ite_eq_left missing]
  · rw [ite_eq_right missing]
    simp only [show (Constraints.Run.familyCount (inst.decodeStraddle w) store :
        Fin (2 ^ n) → F128) = fun _ => 0 from funext (absent_count inst w store missing),
      extend_constant, mul_zero]

/-- The high two bits select the three words of Memory, leaving the fourth zero. -/
private theorem memory_digit (x : Fin 6 → F128) (y : Fin 2 → F128)
    (a b c : Fin 64 → F128) :
    mleAt (Fin.append x y) (fun s =>
      let bit : Fin 64 := ⟨s.val % 64, Nat.mod_lt _ (by decide)⟩
      if s.val / 64 = 0 then a bit else if s.val / 64 = 1 then b bit
      else if s.val / 64 = 2 then c bit else 0) =
    eqAt y 0 * mleAt x a + eqAt y 1 * mleAt x b + eqAt y 2 * mleAt x c := by
  rw [← extend_word x y 0 (by decide), ← extend_word x y 1 (by decide),
    ← extend_word x y 2 (by decide), ← extend_add, ← extend_add]
  apply congrArg (mleAt _)
  funext s
  have high : (Tables.slice s 6 2).val = s.val / 64 := by
    change s.val / 64 % 4 = s.val / 64
    exact Nat.mod_eq_of_lt (by omega)
  have low : Tables.slice s 0 6 = ⟨s.val % 64, Nat.mod_lt _ (by decide)⟩ := by
    apply Fin.ext
    simp [Tables.slice]
  rw [high, low]
  split_ifs <;> first | omega | simp

section Sources

variable (x : Fin 17 → F128) (r : Fin admitted.logT → F128) (w : BitTable admitted)
  (recs : List Rv64i.StraddleRecord)

/-- Only the load family contributes the third Memory word. -/
private theorem memory_source (load : Bool) :
    let v := nativeValues native recs x r w
    let y := slice x 9 2
    mleAt r (cycleFactor admitted (Constraints.Run.source admitted.widths (fieldTable w)
      recs native.pub true load .memory) (fun i => x (Slots.sourceSlot true .memory i))) =
    eqAt y 0 * v.ramRead + eqAt y 1 * v.rdPre + eqAt y 2 *
      (if load then tableAt admitted (Tables.incTable (fieldTable w)) (slice x 0 6) r else 0) := by
  have pt : (fun i => x (Slots.sourceSlot true .memory i)) =
      Fin.append (slice x 0 6) (slice x 9 2) := by funext i; fin_cases i <;> rfl
  unfold cycleFactor
  erw [pt]
  let ram := Constraints.Run.ramRead admitted.widths (fieldTable w) recs native.pub
  let rd := Tables.rdPre admitted.widths (fieldTable w) native.pub
  let inc := Tables.incTable (fieldTable w)
  let word := fun (table : Fin 64 → Fin (2 ^ admitted.logT) → F128) (j : Fin (2 ^ admitted.logT)) =>
    mleAt (slice x 0 6) fun a => table a j
  let y := slice x 9 2
  have digit (j : Fin (2 ^ admitted.logT)) :
      mleAt (Fin.append (slice x 0 6) y) (fun s =>
        Constraints.Run.source admitted.widths (fieldTable w) recs native.pub true load .memory s j) =
      eqAt y 0 * word ram j + eqAt y 1 * word rd j + eqAt y 2 *
        mleAt (slice x 0 6) (fun a => if load then inc a j else 0) := by
    refine Eq.trans ?_ (memory_digit (slice x 0 6) y (fun a => ram a j) (fun a => rd a j)
      (fun a => if load then inc a j else 0))
    apply congrArg (mleAt _)
    funext s
    simp only [Constraints.Run.source, ite_and, ram, rd, inc]
  change mleAt r (fun j => mleAt (Fin.append (slice x 0 6) y) (fun s =>
    Constraints.Run.source admitted.widths (fieldTable w) recs native.pub true load .memory s j)) = _
  simp only [digit, extend_add, extend_scale]
  cases load <;> simp only [Bool.false_eq_true, ↓reduceIte, extend_constant] <;> rfl

/-- The Variant source reads eight words, the raw variant bits and one constant address. -/
private theorem variant_source :
    mleAt r (cycleFactor admitted (Tables.source admitted.widths (fieldTable w) native.pub
      .variant) (fun i => x (Slots.sourceSlot true .variant i))) =
      (∑ n, variantWordWeight x n * variantWordValues (nativeValues native recs x r w) n) +
        (nativeValues native recs x r w).variantBits + variantOneWeight x := by
  have hPoint : (fun i => x (Slots.sourceSlot true .variant i)) = slice x 0 10 := by
    funext i; fin_cases i <;> rfl
  have hSplit : slice x 0 10 = Fin.append (slice x 0 6) (slice x 6 4) := by
    funext i; fin_cases i <;> rfl
  have hWord (n : Fin 8) (j : Fin (2 ^ admitted.logT)) :
      mleAt (slice x 0 10) (fun s =>
        (if (Tables.slice s 6 4).val = n.val then 1 else 0) *
          Tables.variantWord admitted.widths (fieldTable w) native.pub n
            (Tables.slice s 0 6) j) =
      variantWordWeight x n * mleAt (slice x 0 6) (fun a =>
        Tables.variantWord admitted.widths (fieldTable w) native.pub n a j) := by
    rw [hSplit]
    exact extend_word (slice x 0 6) (slice x 6 4) n.val (by omega) (fun a =>
      Tables.variantWord admitted.widths (fieldTable w) native.pub n a j)
  unfold cycleFactor
  erw [hPoint]
  simp only [Tables.LaneRouter.sourceBits, Tables.source]
  simp only [extend_add, extend_sum, hWord, extend_indicator (slice x 0 10) 768 (by decide),
    extend_scale, extend_constant]
  rw [Fin.sum_univ_eight, Fin.sum_univ_eight]
  rfl

/-- Compare selects three words and the bit-zero entry of the fourth word. -/
private theorem compare_source (load : Bool) :
    let values := nativeValues native recs x r w
    mleAt r (cycleFactor admitted (Constraints.Run.source admitted.widths (fieldTable w)
      recs native.pub true load
      .compare) (fun i => x (Slots.sourceSlot true .compare i))) =
      compareWordWeight x 0 * values.rs1 + compareWordWeight x 1 * values.rs2 +
        compareWordWeight x 2 * values.imm + compareOneWeight x := by
  change mleAt r (cycleFactor admitted (Tables.source admitted.widths (fieldTable w)
    native.pub .compare) (fun i => x (Slots.sourceSlot true .compare i))) = _
  have hPoint : (fun i => x (Slots.sourceSlot true .compare i)) =
      Fin.append (slice x 0 6) (slice x 12 2) := by funext i; fin_cases i <;> rfl
  have hWord (n : Fin 3) (j : Fin (2 ^ admitted.logT)) :=
    extend_word (slice x 0 6) (slice x 12 2) n.val (by omega) (fun a =>
      Tables.compareWord admitted.widths (fieldTable w) native.pub n a j)
  have hOne : mleAt (Fin.append (slice x 0 6) (slice x 12 2)) (fun s =>
      if (Tables.slice s 6 2).val = 3 ∧ (Tables.slice s 0 6).val = 0 then 1 else 0) =
      compareOneWeight x := by
    rw [compareOneWeight, mul_comm, ← extend_indicator (slice x 0 6) 0 (by decide),
      ← extend_word _ _ 3 (by decide)]
    simp only [ite_mul, one_mul, zero_mul, ite_and]
  unfold cycleFactor
  erw [hPoint]
  simp only [Tables.LaneRouter.sourceBits, Tables.source]
  simp only [extend_add, extend_sum, hWord, hOne, extend_scale, extend_constant]
  rw [Fin.sum_univ_three]
  rfl

/-- Branch selects the fall-through PC or PC plus immediate at slot six. -/
private theorem branch_source (load : Bool) :
    mleAt r (cycleFactor admitted (Constraints.Run.source admitted.widths (fieldTable w)
      recs native.pub true load
      .branch) (fun i => x (Slots.sourceSlot true .branch i))) =
      branchWordWeight x 0 * (nativeValues native recs x r w).fallThroughPC +
      branchWordWeight x 1 * (nativeValues native recs x r w).pcPlusImm := by
  change mleAt r (cycleFactor admitted (Tables.source admitted.widths (fieldTable w)
    native.pub .branch) (fun i => x (Slots.sourceSlot true .branch i))) = _
  have hPoint : (fun i => x (Slots.sourceSlot true .branch i)) =
      Fin.append (slice x 0 6) (slice x 6 1) := by funext i; fin_cases i <;> rfl
  have hPair (j : Fin (2 ^ admitted.logT)) := extend_pair (slice x 0 6) (slice x 6 1)
    (fun a => Tables.ft admitted.widths (fieldTable w) native.pub a j)
    (fun a => Tables.pcImm admitted.widths (fieldTable w) native.pub a j)
  unfold cycleFactor
  erw [hPoint]
  simp only [Tables.LaneRouter.sourceBits, Tables.source, hPair, extend_add, extend_scale]
  rfl

/-- Shift reads the second register directly. -/
private theorem shift_source (load : Bool) :
    mleAt r (cycleFactor admitted (Constraints.Run.source admitted.widths (fieldTable w)
      recs native.pub true load
      .shift) (fun i => x (Slots.sourceSlot true .shift i))) = (nativeValues native recs x r w).rs2 := by
  change mleAt r (cycleFactor admitted (Tables.source admitted.widths (fieldTable w)
    native.pub .shift) (fun i => x (Slots.sourceSlot true .shift i))) = _
  have hPoint : (fun i => x (Slots.sourceSlot true .shift i)) = slice x 0 6 := by
    funext i; fin_cases i <;> rfl
  unfold cycleFactor
  erw [hPoint]
  rfl

/-- The Variant opening adds the load and store counts to the ordinary eight words. -/
private theorem variant_counts (inst : Spec.Instance shape) (sheets : Witness shape) (load : Bool) :
    let records := inst.decodeStraddle sheets
    let v := nativeValues native records x r w
    let occ := (PortGeometry.ofAdmitted inst.admitted).occupied
    let count := fun (store : Bool) (k : ℕ) =>
      if occ (if store then .store else .load)
      then eqAt (slice x 0 10) k * mleAt r (Constraints.Run.familyCount records store) else 0
    mleAt r (cycleFactor admitted (Constraints.Run.source admitted.widths (fieldTable w)
      records native.pub true load .variant) (fun i => x (Slots.sourceSlot true .variant i))) =
      (∑ n, variantWordWeight x n * variantWordValues v n) + v.variantBits + variantOneWeight x +
        (count false (64 * 13) + count true (64 * 14)) := by
  have pt : (fun i => x (Slots.sourceSlot true .variant i)) = slice x 0 10 := by
    funext i; fin_cases i <;> rfl
  have ordinary := variant_source native x r w (inst.decodeStraddle sheets)
  dsimp only
  rw [← ordinary]
  unfold cycleFactor
  erw [pt]
  simp only [Constraints.Run.source, Constraints.Run.sourceBits, Tables.LaneRouter.sourceBits,
    extend_add,
    count_extension inst sheets false _ r (64 * 13) (by decide),
    count_extension inst sheets true _ r (64 * 14) (by decide), add_assoc]

end Sources

/-- Keeping the source width with its slot map lets the mask specialize both together. -/
private noncomputable def source_column (zicclsm load : Bool) (router : Protocol.Router)
    (x : Fin 17 → F128) (w : BitTable admitted) (recs : List Rv64i.StraddleRecord) :=
  cycleFactor admitted
    (Constraints.Run.source admitted.widths (fieldTable w) recs native.pub zicclsm load router.toLane)
    (fun i => x (Slots.sourceSlot zicclsm router i))

/-- The Variant selector multiplies the ordinary words and the two counts alike. -/
private theorem variant_distribute (weight words counts selector : F128) :
    weight * (words + counts) * selector =
      weight * (words * selector + selector * counts) := by
  rw [mul_assoc, add_mul, mul_comm counts]

/-- The five products at the cycle point use precisely the reported native cells. -/
private theorem router_product (mask : shape.configuration.mask = 3) (rows : NativeRows inst native)
    (read : bundle.Data → Witness shape) (input : Cycles.Input admitted) (advice : Bool)
    (point : Fin admitted.logT → F128) (data : bundle.Data) (index : Fin 5) :
    let occ := (PortGeometry.ofAdmitted inst.admitted).occupied
    let records := inst.decodeStraddle ∘ read
    let f := factors native trace records input (occ .load) index data
    let values := routerValues native trace records input (occ .load) advice (occ .store) point data
    mleAt point (f 0) * mleAt point (f 1) * mleAt point (f 2) *
      mleAt point (f 3) * mleAt point (f 4) =
      Protocol.eq input.outerCyclePoint point * routerTerm input.slotPoint values index := by
  intro occ records f values
  let router := memberCatalogueRouter index
  let sel := selectors native input.slotPoint (trace data) router.toLane
  change mleAt point (equalityTable admitted input.outerCyclePoint) *
    mleAt point (source_column native native.configuration.zicclsm (occ .load) router
      input.slotPoint (trace data) (records data)) *
    mleAt point (sel 0) * mleAt point (sel 1) * mleAt point (sel 2) = _
  have he : mleAt point (equalityTable admitted input.outerCyclePoint) =
      Protocol.eq input.outerCyclePoint point := extend_eq _ _
  rw [he, (configured rows mask).2]
  have variant := variant_counts native input.slotPoint point (trace data) inst (read data)
  have shift := shift_source native input.slotPoint point (trace data) (inst.decodeStraddle (read data))
  have compare := compare_source native input.slotPoint point (trace data) (inst.decodeStraddle (read data))
  have branch := branch_source native input.slotPoint point (trace data) (inst.decodeStraddle (read data))
  have memory := memory_source native input.slotPoint point (trace data) (inst.decodeStraddle (read data))
  dsimp only [sel, router, values, records, occ]
  fin_cases index <;>
    simp [source_column, memberCatalogueRouter, Protocol.Router.toLane, selectors, extend_constant,
      routerTerm, routerValues, memberOutput, CycleValues.incrementValue,
      variant, memory, shift, compare, branch, -mul_eq_mul_left_iff]
  · exact variant_distribute _ _ _ _
  all_goals
    simp only [mul_assoc]
    rfl

-- CHECK: crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::verify
/-- The configured terminal recovers the five summands. Mask 3 fixes the width of
the Memory source. Only the families of this header can have nonzero counts. -/
theorem router_terminal (mask : shape.configuration.mask = 3) (rows : NativeRows inst native)
    (read : bundle.Data → Witness shape) (input : Cycles.Input admitted)
    (placement : PortPlacement (PortGeometry.ofAdmitted inst.admitted) view) (advice : Bool) :
    let configured := nativeRouter (PortGeometry.ofAdmitted inst.admitted) native trace
      (inst.decodeStraddle ∘ read) placement.tables input advice
    configured.OutputContract ∧ configured.batch.toMemberBatch.HonestOpenings ∧
      configured.batch.toMemberBatch.TerminalAgrees := by
  refine ⟨fun _ _ _ => ⟨rfl, rfl, rfl⟩, fun _ _ _ => rfl, ?_⟩
  intro linked point opening data reported index
  let occ := (PortGeometry.ofAdmitted inst.admitted).occupied
  let records := inst.decodeStraddle ∘ read
  change opening = routerValues native trace records input (occ .load) advice (occ .store)
    point data at reported
  subst opening
  refine (router_product native trace mask rows read input advice point data index).symm.trans ?_
  change _ = (Cycles.cycleProduct (FixedCycleCoordinates.initial admitted)
    (factors native trace records input (occ .load) index data)).eval point
  simp only [Cycles.cycleProduct, restrictedCycleTable, FixedCycleCoordinates.initial,
    CMvPolynomial.eval_mul, initial_table, bridge_mle, records, occ]

-- CHECK: crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::LinkDraws::terms
/-- Both links use the native destination opening. Only the load link needs the
increment. This applies also when no gather precedes the links. -/
theorem shared_words (placement : PortPlacement geometry view) (input : Cycles.Input admitted)
    (advice : Bool) (linked : Cycles.LinkedStatement Unit (linkPhase geometry))
    (point : Fin admitted.logT → F128) (data : bundle.Data) :
    (links geometry native trace placement.tables input).NativeWordsAgree linked point
      (routerValues native trace records input (geometry.occupied .load) advice
        (geometry.occupied .store) point data) data := by
  constructor
  · intro _
    exact (Cycles.eval_table_eq_mleAt _ point).symm
  · intro present
    rw [CycleValues.incrementValue, dite_eq_left present]
    exact (Cycles.eval_table_eq_mleAt _ point).symm

/-- The prefix and the slot router fix the same six low coordinates. -/
private theorem low_bits (slot : Fin 17 → F128) :
    (fun i : Fin 6 => slot (Fin.castLE (by decide) i)) = slice slot 0 6 := by
  funext i
  fin_cases i <;> rfl

/-- Interpolating a native word or scalar at the gather prefix gives its router opening. -/
private theorem gather_sources (bridge : BridgeView bundle) (record : SlotRecord bridge)
    (point : Fin bridge.logT → F128) (data : bundle.Data) :
    NativeValuesAgree bridge data record.pending.bitPoint point
      (routerValues bridge.bytecode bridge.trace bridge.straddles record.projectInput
        bridge.straddleLoad true bridge.straddleStore point data).expanded := by
  have bits : record.pending.bitPoint = slice record.projectInput.slotPoint 0 6 := by
    funext i
    fin_cases i <;> rfl
  refine ⟨routerValues bridge.bytecode bridge.trace bridge.straddles record.projectInput
    bridge.straddleLoad true bridge.straddleStore point data, rfl, ?_⟩
  have at_bits (table : Fin (2 ^ wordBits) → Fin (2 ^ bridge.logT) → F128) :
      atBitPoint record.pending.bitPoint table =
        fun cycle => mleAt (slice record.projectInput.slotPoint 0 6)
          (fun bit => table bit cycle) := by
    funext cycle
    rw [bits]
    exact bridge_mle _ (fun bit => table bit cycle)
  simp only [bridge_mle, at_bits, BridgeView.nativeSource, extend_constant]
  rfl

-- CHECK: crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles
/-- The gather reads the shared native values. The bridge read plan supplies only
the additional openings and the straddle families contribute no advice count. -/
theorem gather_openings (live : LivePlan inst) {read : bundle.Data → Witness shape}
    (bridge : BridgeView bundle) (matched : live.Matches read bridge)
    (placement : PortPlacement (portGeometry inst bridge.straddleLoad bridge.straddleStore)
      (committedTable bridge))
    (coverage : CoverageOutput bridge.logRecords bridge.sourceCount bridge.registration.endpointCount)
    (record : SlotRecord bridge) (reads : List BridgeRead)
    (ordered : ReadPlanMatches bridge reads.get) :
    (gatherHost inst bridge placement coverage record reads).OpeningsAgree := by
  refine ⟨ordered, ?_, ?_⟩
  · intro linked point opening data reported
    change opening = routerValues bridge.bytecode bridge.trace bridge.straddles
      record.projectInput bridge.straddleLoad true bridge.straddleStore point data at reported
    subst opening
    exact ⟨gather_sources bridge record point data, shared_words bridge.bytecode bridge.trace
      bridge.straddles placement record.projectInput true linked point data⟩
  · intro output data reported _
    change output.native.2.1 = routerValues bridge.bytecode bridge.trace bridge.straddles
      record.projectInput bridge.straddleLoad true bridge.straddleStore output.native.1 data at reported
    change output.native.2.1.adviceValue = multilinearAt output.native.1
      (bridge.adviceTable data) ∧ 0 = multilinearAt output.native.1 (bridge.otherCountTable data)
    rw [reported, bridge_mle, bridge_mle]
    exact ⟨rfl, (extend_constant output.native.1 0).symm⟩

/-- Both branches of the read protocol report the native openings over the port history. -/
private theorem reported_read_values {config : Read.ReadConfig} {plan : Read.PortPlan}
    {bits : bundle.Data → Read.ReadBits config} {hooks : Read.PortHooks config bundle plan}
    {output : Read.ConfiguredOutput config plan} {data : bundle.Data}
    (reported : (output, data) ∈ Read.configuredOutputLanguage config bundle bits plan hooks) :
    let read := Read.ConfiguredOutput.native plan output
    read.values = Read.portTrueValues config hooks (bits data) data read.p read.γp read.aRam read.r₄ := by
  cases plan with
  | nil => exact reported
  | cons _ _ => exact reported.values

/-- The address prefix and cycle suffix recover the original read point. -/
private theorem value_points (placement : PortPlacement geometry view)
    (router : RouterClaims admitted geometry) (read : Read.ReadOutput (readConfig native)) :
    let input := Value.projectInput (valueView native placement router) read
    input.aRam = read.aRam ∧ input.r₄ = read.r₄ := by
  constructor
  · funext i
    exact Fin.append_left read.aRam read.r₄ i
  · funext i
    exact Fin.append_right read.aRam read.r₄ i

-- CHECK: crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators
/-- The three values reported at the read point satisfy the value identities.
The two batches must read the same native sheet and use the same word-bit point. -/
theorem value_of_read (placement : PortPlacement geometry view)
    (router : RouterClaims admitted geometry) (data : bundle.Data)
    (output : Read.ConfiguredOutput (readConfig native) (memoryPlan geometry))
    (sameTrace : (valueTables native placement).trace data = fieldTable (trace data))
    (point : (Read.ConfiguredOutput.native (memoryPlan geometry) output).p =
      fun index => router.slot (Fin.castLE (by decide) index))
    (reported : (output, data) ∈ Read.configuredOutputLanguage (readConfig native) bundle
      trace (memoryPlan geometry) (readHooks native placement)) :
    (Value.projectInput (valueView native placement router)
      (Read.ConfiguredOutput.native (memoryPlan geometry) output), data) ∈
        Value.inputLanguage (valueTables native placement) := by
  let read := Read.ConfiguredOutput.native (memoryPlan geometry) output
  have reg : Value.registerPoint (valueTables native placement) read.aRam =
      Read.registerPoint (config := readConfig native) read.aRam := by
    funext i
    have bound : (readConfig native).logKRam - 5 + i.val < (readConfig native).logKRam := by
      have : 5 ≤ (readConfig native).logKRam := (readConfig native).ramBound
      omega
    change EvalContext.coord read.aRam ((readConfig native).logKRam - 5 + i.val) = _
    rw [EvalContext.coord, dite_eq_left bound]
    rfl
  have history : Read.portProtectedRamVal (readConfig native) (readHooks native placement)
      (trace data) data read.γp = Value.portRamValTable (valueTables native placement) read.γp data := by
    funext k i j
    unfold Read.portProtectedRamVal Read.portRamVal Value.portRamValTable Tables.protectedRamVal
    rw [sameTrace, add_right_comm]
    rfl
  have opened : read.values = Read.portTrueValues (readConfig native) (readHooks native placement)
      (trace data) data read.p read.γp read.aRam read.r₄ := reported_read_values reported
  apply (Value.inputLanguage_iff_portValueClaims _ _ _).mpr
  let input := Value.projectInput (valueView native placement router) read
  have hp : input.p = read.p := point.symm
  obtain ⟨ha, hr⟩ := value_points native placement router read
  rw [Value.ValueInput.aReg, ha, hr, hp, reg]
  change (read.values.registersVal = _) ∧ (read.values.ramVal = _) ∧ (read.values.ramFinal = _)
  rw [opened]
  simp only [Read.portTrueValues, Read.trueValues, history, Value.portRamFinalTable,
    sameTrace, Read.portRamFinal, Read.threePartValue, Read.twoPartValue, mleAt,
    Finset.mul_sum, mul_assoc]
  exact ⟨rfl, rfl, rfl⟩

open private folds_at from BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Configured
open private sum_table from BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Columns

-- CHECK: crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream
/-- The reported native values give the eight openings of the last reduction.
The bytecode host keeps its input points, and the two memory batches use the same
word-bit point as the router. The value table reads the original trace sheet. -/
theorem native_openings (placement : PortPlacement geometry view)
    (claims : MemoryClaims native placement) {occupancy : Bytecode.Occupancy}
    (output : Bytecode.ConfiguredOutput admitted native occupancy) (data : bundle.Data)
    (sameTrace : (valueTables native placement).trace data = fieldTable (trace data))
    (point : claims.reads.p = fun index => claims.router.slot (Fin.castLE (by decide) index))
    (points : output.points = (claims.bytecode occupancy).base.points)
    (router : claims.router.values = nativeValues native (records data) claims.router.slot
      claims.router.cycle (trace data))
    (reads : (claims.read, data) ∈ Read.configuredOutputLanguage (readConfig native) bundle
      trace (memoryPlan geometry) (readHooks native placement))
    (values : (Value.pendingOutput (valueView native placement claims.router)
      (claims.reads, claims.value), data) ∈ Value.outputLanguage (valueTables native placement))
    (address : (output, trace data) ∈ Bytecode.configuredOutputLanguage admitted native occupancy) :
    Reduce.Cycles.CanonicalClaimsHold (claims.nativeInput output) (fieldTable (trace data)) := by
  have folds : Reduce.Cycles.foldOf (claims.nativeInput output) = fun group =>
      mleAt output.aBc (Bytecode.configuredFoldTable admitted native occupancy
        output.points output.coefficients group) := by
    funext group
    cases group <;> simp only [Reduce.Cycles.foldOf, MemoryClaims.nativeInput, bytecodeFolds,
      Vector.getElem_ofFn] <;> rfl
  have readValues : claims.reads.values = Read.portTrueValues (readConfig native)
      (readHooks native placement) (trace data) data claims.reads.p claims.reads.γp
      claims.reads.aRam claims.reads.r₄ := reported_read_values reads
  have valueValues : claims.value.values = Value.nativeValuesAt (valueTables native placement)
      claims.reads.aRam (fun i => claims.router.slot (Fin.castLE (by decide) i))
      claims.value.r₅ data := by
    have reported := values.1
    dsimp only [Value.pendingOutput] at reported
    rw [(value_points native placement claims.router claims.reads).1] at reported
    exact reported
  unfold Reduce.Cycles.CanonicalClaimsHold
  rw [folds]
  have unpack {n : ℕ} (p : Fin n → F128) : Reduce.Cycles.pointOf (Vector.ofFn p) = p := by
    funext i
    simp [Reduce.Cycles.pointOf]
  simp only [MemoryClaims.nativeInput, unpack]
  erw [unpack claims.reads.r₄, unpack claims.value.r₅, unpack claims.reads.aRam]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have addr : output.addressClaim = Bytecode.configuredAddressClaimAt admitted native occupancy
        output.points output.coefficients output.aBc (trace data) := address.1
    rw [addr, Bytecode.configured_address_claim_eq_opening admitted native occupancy output.points
      output.coefficients output.aBc (trace data), folds_at native occupancy output.points
      output.coefficients output.aBc, points]
    rfl
  · rw [readValues]
    rfl
  · rw [valueValues]
    change mleAt claims.value.r₅ (Value.ramAddressTable (valueTables native placement) data
      claims.reads.aRam) = _
    unfold Value.ramAddressTable
    rw [sameTrace]
    exact sum_table claims.reads.aRam claims.value.r₅
      (Tables.ramRa admitted.widths (fieldTable (trace data)))
  · rw [router]
    exact sum_table (slice claims.router.slot 0 10) claims.router.cycle
      (Tables.variantBits admitted.widths (fieldTable (trace data)))
  · rw [router]
    exact sum_table (slice claims.router.slot 6 3) claims.router.cycle
      (Tables.posTable (fieldTable (trace data)) 0)
  · rw [router]
    exact sum_table (slice claims.router.slot 9 3) claims.router.cycle
      (Tables.posTable (fieldTable (trace data)) 1)
  · rw [router]
    rfl
  · rw [valueValues, ← point]
    change mleAt claims.value.r₅ (Value.incrementTable (valueTables native placement) data
      claims.reads.p) = _
    unfold Value.incrementTable
    rw [sameTrace, point, low_bits]
    exact sum_table (slice claims.router.slot 0 6) claims.value.r₅
      (Tables.incTable (fieldTable (trace data)))

/-- Interpolating a rectangular array gives the same value in either order. -/
private theorem swap_mle {m n : ℕ} (x : Fin m → F128) (y : Fin n → F128)
    (table : Fin (2 ^ m) → Fin (2 ^ n) → F128) :
    (mleAt x fun i => mleAt y (table i)) = mleAt y fun j => mleAt x fun i => table i j := by
  simp only [mleAt, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _

/-- Splitting the column index at bit eight recovers the in-sheet column and sheet number. -/
private theorem column_answer {sheets cycles : ℕ} (hs : sheets = shape.placement.logSheets)
    (ht : cycles = shape.logT) (data : Witness shape)
    (x : Fin (8 + sheets) → F128) (r : Fin cycles → F128) :
    (original shape).answer data (columnQuery shape x r) =
      mleAt x fun z => mleAt r fun j => if cell (shape := shape) data j z then 1 else 0 := by
  subst sheets cycles
  let low := slice x 0 8
  let high := slice x 8 shape.placement.logSheets
  have split : Fin.append low high = x := by
    funext i
    refine Fin.addCases (fun k => ?_) (fun k => ?_) i
    · rw [Fin.append_left]
      simp [low, slice, EvalContext.coord, show k.val < 8 + shape.placement.logSheets by omega]
      rfl
    · rw [Fin.append_right]
      simp [high, slice, EvalContext.coord, k.isLt]
      rfl
  have full : slice r 0 shape.logT = r := by
    funext i
    simp [slice, EvalContext.coord, i.isLt]
  change (multilinearAt high fun sheet => multilinearAt (slice r 0 shape.logT) fun cycle =>
    multilinearAt low fun column => Integer.Records.boolField (data sheet cycle column)) = _
  simp only [bridge_mle, full]
  conv => rhs; arg 1; rw [← split]
  rw [mleAt_append]
  have index (a : Fin (2 ^ 8)) (b : Fin (2 ^ shape.placement.logSheets))
      (j : Fin (2 ^ shape.logT)) :
      cell (shape := shape) data j (Tables.concat a b) = data b j a := by
    unfold cell
    have div : (a.val + 256 * b.val) / 256 = b.val := by omega
    congr 1 <;> apply Fin.ext
    · change (a.val + 256 * b.val) / 256 % _ = _
      rw [div, Nat.mod_eq_of_lt b.isLt]
    · exact Nat.mod_eq_of_lt j.isLt
    · change (a.val + 256 * b.val) % 256 = _
      omega
  simp_rw [index]
  rw [swap_mle low high (fun a b => mleAt r fun j => if data b j a then 1 else 0)]
  exact congrArg (mleAt high) (funext fun sheet => swap_mle r low (fun j a =>
    Integer.Records.boolField (data sheet j a)))

-- CHECK: crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::bits_at
/-- Without live M records the last query uses the native cycle dimension and all
the committed sheets of the header. -/
theorem original_agrees (rows : NativeRows inst native) :
    (originalAccess (traceView shape admitted)).Agrees := by
  intro data x r
  exact column_answer (shape := shape) rfl rows.1 data x r

-- CHECK: crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream
/-- The column query of the two-oracle branch still reads the original sheets. -/
theorem extended_agrees (live : LivePlan inst) (bridge : BridgeView live.front.stage.extended)
    (matched : live.Matches Prod.fst bridge) : (extendedAccess live bridge).Agrees := by
  intro data x r
  refine (column_answer (shape := shape) matched.sheets matched.native.1 data.1 x r).trans ?_
  apply congrArg (mleAt x)
  funext z
  apply congrArg (mleAt r)
  funext j
  exact congrArg (fun b : Bool => if b then (1 : F128) else 0)
    (matched.cells data j (Openings.committedColumn (committedTable bridge) z)).symm

end BinaryJoltQed.Piop.Composition
