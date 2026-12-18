import BinaryJoltQed.Piop.Reduce.Ports.Statements

/-!
# Locating the shared endpoint in the hosted batch

The first member of each occupied family outputs the linear reads for the whole family.
The other members have no outputs. The prefix of earlier claims shifts these positions
without changing the sums or the member windows.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Interactive Verifier Verifier.Transcript Hosted

/-- A reported tensor evaluates to the corresponding honest endpoint field. -/
def TensorValue : Prop :=
  ∀ {O : OracleBundle} {admitted : Admitted} {geometry : PortGeometry}
    {view : Cycles.TableView admitted O} (placement : PortPlacement geometry view)
    (data : O.Data) (_hbinary : placement.Binary data) (input : PortInput geometry)
    (draws : ParameterDraws geometry) (family : StraddleFamily)
    (point : Fin (geometry.recordBits family + 1) → F128)
    (index : Fin (endpointPlan geometry family).length),
    (∑ cycle : Fin (2 ^ admitted.logT), ∑ column : Fin view.committedColumns,
      endpointOutputs input (familyParameters geometry draws family)
        (placement.tablesOf fun row bit => row.val == cycle.val && bit.val == column.val)
        point index * view.cells data cycle column) =
      endpointOutputs input (familyParameters geometry draws family) (placement.tables data)
        point index

/-- The family terminals agree with their summands given the honest block of linear reads. -/
def FamilyTerminals : Prop :=
  ∀ {O : OracleBundle} (g : PortGeometry) (f : StraddleFamily) (view : O.Data → PortTables g)
    (input : PortInput g) (params : FamilyParameters g f) (data : O.Data) {n : ℕ}
    (point : Fin n → F128), g.recordBits f + 1 ≤ n →
    ∀ values : List F128,
      (∀ i : Fin (endpointPlan g f).length, values.getD i.val 0 =
        endpointOutputs input params (view data) (tailPoint (g.recordBits f + 1) point) i) →
      ∀ c ∈ familyMemberClaims g f (pointerReads g f) view input params,
        c.1.terminal (endpointRead input params (tailPoint (g.recordBits f + 1) point 0)
          (fun i => values.getD i 0)) (tailPoint c.1.windowLength point) =
        MvPolynomial.eval (tailPoint c.1.windowLength point) (c.1.summand data)

namespace HostPorts

variable {O : OracleBundle} {g : PortGeometry} {shape : NativeShape}

/-- Transporting a member along a shape equality preserves its packed claim. -/
private lemma packCast (c : HostedClaim O) (s : MemberShape) (hs : s = c.shape) :
    (⟨s, Eq.mpr (congrArg (HostedMember O) hs) c.member, c.target⟩ : HostedClaim O) = c := by
  subst s
  rfl

/-- Repacking a hosted member with its shape and target recovers the original claim. -/
private lemma pack (l : List (HostedClaim O)) (i : Fin (claimShapes l).length) :
    (⟨(claimShapes l).get i, claimMembers l i, claimTargets l i⟩ : HostedClaim O) =
      l[i.val]'(by simpa [claimShapes] using i.isLt) := by
  apply packCast _ _
  change (claimShapes l)[i.val]'i.isLt = _
  unfold claimShapes
  rw [List.getElem_map]
  rfl

/-- The native claims and the claims in the list are checked separately. -/
private lemma input_iff (l : List (HostedClaim O)) (native : NativePart O shape)
    (targets : Fin shape.claimCount → F128) (data : O.Data) :
    (batchTargets (shape := shape) targets l, data) ∈ hostInputLanguage native (claimMembers l) ↔
      (∀ i, targets i = cubeSum (native.summand i data)) ∧
      ∀ c ∈ l, c.target = cubeSum (c.member.summand data) := by
  simp only [hostInputLanguage, Set.mem_ofPred, batchTargets, Fin.append_left, Fin.append_right]
  refine and_congr_right fun _ => ?_
  let holds (c : HostedClaim O) := c.target = cubeSum (c.member.summand data)
  change (∀ i, holds ⟨_, claimMembers l i, claimTargets l i⟩) ↔ _
  simp only [pack]
  constructor
  · intro h c hc
    obtain ⟨j, rfl⟩ := List.mem_iff_get.mp hc
    exact h ⟨j.val, by simp [claimShapes]⟩
  · intro h i
    exact h _ (List.getElem_mem _)

/-- Earlier claims shift the block offsets, leaving each summand and target unchanged. -/
private lemma offset_iff (view : O.Data → PortTables g) (input : PortInput g)
    (draws : ParameterDraws g) (data : O.Data) (n : ℕ) :
    (∀ c ∈ portMemberClaims g (pointerReads g) view input draws n,
      c.target = cubeSum (c.member.summand data)) ↔
      ((input, draws), data) ∈ parameterOutputLanguage g (pointerReads g) view := by
  simp only [parameterOutputLanguage, Set.mem_ofPred, portMemberClaims,
    List.forall_mem_flatMap, List.forall_mem_map]
  rfl

end HostPorts

open HostPorts

/-- Splitting the list at the start of the port members separates the two input languages. -/
theorem deriveBatch : BatchInputIff := by
  intro O admitted g configuration occupancy record draws view shape native preceding data hNative
  dsimp only
  rw [input_iff, input_iff, batchClaims, List.forall_mem_append, offset_iff, and_assoc]

namespace HostPorts
variable {O : OracleBundle} {g : PortGeometry} {shape : NativeShape}

/-- A slot in a flattened list occurs in one of the constituent blocks. -/
private lemma findBlock {α β : Type} {F : α → List β} {l : List α} {i : ℕ} {b : β}
    (h : (l.flatMap F)[i]? = some b) :
    ∃ s a t j, l = s ++ a :: t ∧ i = (s.flatMap F).length + j ∧ (F a)[j]? = some b := by
  induction l generalizing i with
  | nil => simp at h
  | cons a l ih =>
    rw [List.flatMap_cons] at h
    by_cases hi : i < (F a).length
    · rw [List.getElem?_append_left hi] at h
      exact ⟨[], a, l, i, rfl, by simp, h⟩
    rw [List.getElem?_append_right (by omega)] at h
    obtain ⟨s, a', t, j, rfl, hij, h'⟩ := ih h
    refine ⟨a :: s, a', t, j, rfl, ?_, h'⟩
    rw [List.flatMap_cons, List.length_append]
    omega

/-- In a duplicate-free order the prefix before a family is unambiguous. -/
private lemma uniquePrefix {s t : List StraddleFamily} {f : StraddleFamily}
    (h : (s ++ f :: t).Nodup) : (s ++ f :: t).takeWhile (· != f) = s := by
  induction s with
  | nil => simp
  | cons a s ih =>
    rw [List.cons_append] at h ⊢
    have ha : a ≠ f := by
      intro he
      subst a
      exact h.notMem (by simp)
    simp [ha, ih (List.nodup_cons.mp h).2]

variable (view : O.Data → PortTables g) (input : PortInput g)
  (draws : ParameterDraws g) (pre : List (HostedClaim O))

/-- The claims of a single family in host order. -/
private def localClaims (f : StraddleFamily) :=
  familyMemberClaims g f (pointerReads g f) view input (familyParameters g draws f)

/-- The output index of a family in this batch. -/
private def position (f : StraddleFamily) :=
  familyPosition g (pointerReads g) view input draws pre.length f

/-- A member in the family with its position in the full batch. -/
private def entry (f : StraddleFamily) (j : ℕ) (c : PortMember O g f × F128) :=
  hostedClaim view input (familyParameters g draws f) (position view input draws pre f) j c

/-- A family contributes one numbered block. -/
private def block (f : StraddleFamily) :=
  (localClaims view input draws f).zipIdx.map fun e => entry view input draws pre f e.2 e.1

/-- The start position equals the size of the earlier record and family blocks. -/
private lemma start {s t : List StraddleFamily} {f : StraddleFamily}
    (h : occupiedFamilies g = s ++ f :: t) :
    position view input draws pre f =
      pre.length + (s.flatMap (block view input draws pre)).length := by
  have hn : (s ++ f :: t).Nodup := by
    rw [← h]
    exact List.Nodup.filter _ (by simp [StraddleFamily.store, StraddleFamily.load])
  unfold position familyPosition
  rw [h, uniquePrefix hn, List.length_flatMap]
  simp only [block, localClaims, List.length_map, List.length_zipIdx]

/-- Each port index belongs to a particular local claim at its family's offset. -/
private lemma locate {i : ℕ} {c : HostedClaim O} (hi : pre.length ≤ i)
    (hc : (batchClaims g (pointerReads g) view input draws pre)[i]? = some c) :
    ∃ f ∈ occupiedFamilies g, ∃ j a, (localClaims view input draws f)[j]? = some a ∧
      i = position view input draws pre f + j ∧ c = entry view input draws pre f j a := by
  change (pre ++ (occupiedFamilies g).flatMap (block view input draws pre))[i]? = some c at hc
  rw [List.getElem?_append_right hi] at hc
  obtain ⟨s, f, t, j, h, hj, hget⟩ := findBlock hc
  rw [block, List.getElem?_map, List.getElem?_zipIdx] at hget
  cases ha : (localClaims view input draws f)[j]? with
  | none => simp [ha] at hget
  | some a =>
    simp only [ha, Option.map_some, Nat.zero_add, Option.some.injEq] at hget
    refine ⟨f, by rw [h]; simp, j, a, ha, ?_, hget.symm⟩
    rw [start view input draws pre h]
    omega

/-- The first local claim is the link-weights member. -/
private def first (f : StraddleFamily) : PortMember O g f × F128 :=
  (linkWeightsMember g f (pointerReads g f) view input, (input.family f).linkWeight)

/-- The first block always belongs to the link-weights member, even after earlier records. -/
private lemma firstAt {f : StraddleFamily} (hf : f ∈ occupiedFamilies g) :
    (batchClaims g (pointerReads g) view input draws pre)[position view input draws pre f]? =
      some (entry view input draws pre f 0 (first view input f)) := by
  obtain ⟨s, t, h⟩ := List.mem_iff_append.mp hf
  change (pre ++ (occupiedFamilies g).flatMap (block view input draws pre))[_]? = _
  rw [start view input draws pre h, h, List.flatMap_append, List.flatMap_cons,
    List.getElem?_append_right (Nat.le_add_right ..), Nat.add_sub_cancel_left,
    List.getElem?_append_right le_rfl, Nat.sub_self]
  rfl

variable {l : List (HostedClaim O)} {n : ℕ}

/-- Host rounds cover every member window. -/
private lemma window_le {s : MemberShape} {L : List MemberShape}
    (h : s ∈ L) : s.windowLength ≤ hostRounds shape L := by
  induction L with
  | nil => simp at h
  | cons a L ih =>
    rcases List.mem_cons.mp h with rfl | ht
    · exact le_max_left ..
    · exact le_trans (ih ht) (le_max_right ..)

/-- Each occupied family has room for both its lane and its records. -/
private lemma fullWindow {f : StraddleFamily} (hf : f ∈ occupiedFamilies g) :
    g.recordBits f + 1 ≤ hostRounds shape (claimShapes
      (batchClaims g (pointerReads g) view input draws pre)) := by
  have hm := List.mem_iff_getElem?.mpr ⟨_, firstAt view input draws pre hf⟩
  exact window_le (List.mem_map_of_mem (f := HostedClaim.shape) hm)

/-- The output block belonging to one claim at the host point, as a list. -/
private def outputList (data : O.Data) (point : Fin n → F128) (c : HostedClaim O) :=
  List.ofFn (c.member.outputs data (tailPoint c.shape.windowLength point))

/-- All blocks in host order, including empty ones. -/
private def blocks (l : List (HostedClaim O))
    (outputs : (i : Fin (claimShapes l).length) → Fin ((claimShapes l).get i).outputCount → F128) :=
  List.ofFn fun i => List.ofFn (outputs i)

/-- Reading a block at a valid index gives the original output vector in list form. -/
private lemma getBlock (outputs : (i : Fin (claimShapes l).length) →
    Fin ((claimShapes l).get i).outputCount → F128) (i : Fin (claimShapes l).length) :
    (blocks l outputs).getD i.val [] = List.ofFn (outputs i) := by
  simp [blocks, List.getD_eq_getElem?_getD, i.isLt]

/-- Equality of the reported and honest vectors at an index, expressed without casts. -/
private lemma block_iff (outputs : (i : Fin (claimShapes l).length) →
    Fin ((claimShapes l).get i).outputCount → F128) (point : Fin n → F128) (data : O.Data)
    (i : Fin (claimShapes l).length) :
    outputs i = (claimMembers l i).outputs data
      (tailPoint ((claimShapes l).get i).windowLength point) ↔
    (blocks l outputs).getD i.val [] =
      outputList data point (l[i.val]'(by simpa [claimShapes] using i.isLt)) := by
  rw [getBlock, ← pack l i]
  exact List.ofFn_injective.eq_iff.symm

/-- At a valid index the reported list has the output count of that claim. -/
private lemma block_length (outputs : (i : Fin (claimShapes l).length) →
    Fin ((claimShapes l).get i).outputCount → F128) {j : ℕ} {c : HostedClaim O}
    (h : l[j]? = some c) : ((blocks l outputs).getD j []).length = c.shape.outputCount := by
  obtain ⟨hj, rfl⟩ := List.getElem?_eq_some_iff.mp h
  let i : Fin (claimShapes l).length := ⟨j, by simpa [claimShapes] using hj⟩
  rw [getBlock outputs i, List.length_ofFn]
  exact congrArg (fun c : HostedClaim O => c.shape.outputCount) (pack l i)

/-- The host tail restricted to its own length is unchanged. -/
private lemma sameTail (point : Fin n → F128) : tailPoint n point = point := by
  funext i
  simp [tailPoint]

/-- The link-weights block contains exactly the endpoint evaluations. -/
private lemma firstOutput (f : StraddleFamily) (point : Fin n → F128) (data : O.Data) :
    outputList data point (entry view input draws pre f 0 (first view input f)) =
    List.ofFn (endpointOutputs input (familyParameters g draws f) (view data)
      (tailPoint (g.recordBits f + 1) point)) := by
  dsimp only [outputList, entry, hostedClaim, first, linkWeightsMember, columnMember,
    ↓reduceIte]
  have bound (index : Fin (endpointPlan g f).length) : index.val < (endpointPlan g f).length :=
    index.isLt
  simp only [sameTail, Fin.val_cast, bound, ↓reduceDIte, Fin.eta]

/-- A valid list index with a given claim has that claim's output in the honest transcript. -/
private lemma honest_at (data : O.Data) (point : Fin (hostRounds shape (claimShapes l)) → F128)
    {j : ℕ} {c : HostedClaim O} (h : l[j]? = some c) :
    (blocks l (honestMemberOutputs shape (claimMembers l) data point)).getD j [] =
      outputList data point c := by
  obtain ⟨hj, rfl⟩ := List.getElem?_eq_some_iff.mp h
  let i : Fin (claimShapes l).length := ⟨j, by simpa [claimShapes] using hj⟩
  exact (block_iff _ point data i).mp rfl

/-- A family block has correct fields precisely when its list equals the honest list. -/
private lemma fields_iff {m : ℕ} (a : Fin m → F128) {b : List F128} (hb : b.length = m) :
    (∀ i : Fin m, b.getD i.val 0 = a i) ↔ b = List.ofFn a := by
  constructor
  · intro h
    refine List.ext_getElem (by simp [hb]) fun i hi hi' => ?_
    rw [List.getElem_ofFn, ← List.getD_eq_getElem _ 0 hi]
    exact h ⟨i, by omega⟩
  · rintro rfl i
    simp [List.getD_eq_getElem?_getD, i.isLt]

/-- Entry zero reports one field for each slot of the endpoint plan. -/
private lemma entryCount (f : StraddleFamily) (a : PortMember O g f × F128) :
    (entry view input draws pre f 0 a).shape.outputCount = (endpointPlan g f).length := by
  simp only [entry, hostedClaim, ↓reduceIte]

/-- Correct family blocks suffice for every port. All later members have empty outputs. -/
private lemma reported_iff (data : O.Data) (point : Fin n → F128)
    (outputs : (i : Fin (claimShapes
      (batchClaims g (pointerReads g) view input draws pre)).length) →
      Fin ((claimShapes (batchClaims g (pointerReads g) view input draws pre)).get i).outputCount →
      F128) :
    let claims := batchClaims g (pointerReads g) view input draws pre
    (∀ f ∈ occupiedFamilies g, ∀ j : Fin (endpointPlan g f).length,
      ((blocks claims outputs).getD (position view input draws pre f) []).getD j.val 0 =
        endpointOutputs input (familyParameters g draws f) (view data)
          (tailPoint (g.recordBits f + 1) point) j) ↔
    ∀ i : Fin (claimShapes claims).length, pre.length ≤ i.val →
      outputs i = (claimMembers claims i).outputs data
        (tailPoint ((claimShapes claims).get i).windowLength point) := by
  intro claims
  constructor
  · intro h i hi
    apply (block_iff outputs point data i).mpr
    have hj : i.val < claims.length := by simpa [claimShapes] using i.isLt
    have hget := List.getElem?_eq_getElem hj
    obtain ⟨f, hf, j, a, ha, hpos, hc⟩ := locate view input draws pre hi hget
    have hlen := block_length outputs hget
    rw [hc] at hlen ⊢
    cases j with
    | zero =>
      have hfirst : a = first view input f := by
        exact (Option.some.inj (ha.symm.trans (show
          (localClaims view input draws f)[0]? = some (first view input f) from rfl)))
      rw [hfirst, firstOutput, hpos, Nat.add_zero]
      rw [hpos, Nat.add_zero] at hlen
      rw [entryCount] at hlen
      exact (fields_iff _ hlen).mp (h f hf)
    | succ j =>
      have hzero : ((blocks claims outputs).getD i.val []).length = 0 := hlen
      have hempty : (outputList data point (entry view input draws pre f (j + 1) a)).length = 0 := by
        rw [outputList, List.length_ofFn]
        rfl
      exact (List.length_eq_zero_iff.mp hzero).trans (List.length_eq_zero_iff.mp hempty).symm
  · intro h f hf
    have hget := firstAt view input draws pre hf
    have hlen := block_length outputs hget
    rw [entryCount] at hlen
    refine (fields_iff _ hlen).mpr ?_
    rw [← firstOutput view input draws pre f]
    obtain ⟨hj, hclaim⟩ := List.getElem?_eq_some_iff.mp hget
    let i : Fin (claimShapes claims).length :=
      ⟨position view input draws pre f, by simpa [claims, claimShapes] using hj⟩
    have hi : pre.length ≤ i.val := Nat.le_add_right ..
    have hblock := (block_iff outputs point data i).mp (h i hi)
    rw [← hclaim]
    exact hblock

/-- A port member checks its terminal with the full ordered list of honest outputs. -/
private def agrees (data : O.Data) (point : Fin n → F128) (native : List F128)
    (values : List (List F128)) (c : HostedClaim O) : Prop :=
  let y := tailPoint c.shape.windowLength point
  c.member.expectedFinalClaim ⟨y, c.member.outputs data y, List.ofFn point, native, values⟩ =
    MvPolynomial.eval y (c.member.summand data)

/-- The lane is the first coordinate of the family's full window. -/
private lemma lane (m : ℕ) (point : Fin n → F128) (h : m + 1 ≤ n) :
    endpointLane m (List.ofFn point) = tailPoint (m + 1) point 0 := by
  have hm : n - (m + 1) < n := by omega
  simp [endpointLane, List.getD_eq_getElem?_getD, hm, tailPoint]

/-- All port terminals read their own family's honest block. -/
private lemma agreement (ht : FamilyTerminals) (data : O.Data) (native : List F128)
    (point : Fin (hostRounds shape (claimShapes
      (batchClaims g (pointerReads g) view input draws pre))) → F128)
    {i : ℕ} {c : HostedClaim O} (hi : pre.length ≤ i)
    (hc : (batchClaims g (pointerReads g) view input draws pre)[i]? = some c) :
    let l := batchClaims g (pointerReads g) view input draws pre
    agrees data point native (blocks l (honestMemberOutputs shape (claimMembers l) data point)) c := by
  intro l
  obtain ⟨f, hf, j, a, ha, -, rfl⟩ := locate view input draws pre hi hc
  have hw := fullWindow (shape := shape) view input draws pre hf
  have hv := honest_at data point (firstAt view input draws pre hf)
  rw [firstOutput] at hv
  dsimp only [agrees, entry, hostedClaim]
  rw [lane _ _ hw]
  apply ht g f view input (familyParameters g draws f) data point hw
  · rw [hv]
    intro index
    simp [List.getD_eq_getElem?_getD, index.isLt]
  · exact List.mem_iff_getElem?.mpr ⟨_, ha⟩

end HostPorts

/-- Tensor truth characterizes exactly the output vectors in the port suffix. -/
theorem deriveHold (ht : TensorValue) : PortClaimsHoldIff := by
  intro O admitted g view placement input draws shape pre data hb claims shapes members output
  refine Iff.trans ?_ (reported_iff placement.tables input draws pre data output.1 output.2.2.2.1)
  simp only [reportedPortClaims, portClaims, PortClaimsHold, List.forall_mem_flatMap]
  refine forall_congr' fun f => forall_congr' fun hf => ?_
  constructor
  · intro h j
    have hclaim := h _ (List.mem_ofFn.mpr ⟨j, rfl⟩)
    exact hclaim.symm.trans (ht placement data hb input draws f _ j)
  · intro h claim hc
    obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hc
    exact (ht placement data hb input draws f _ j).trans (h j).symm

/-- The host view of each port uses the correct family block after the record prefix. -/
theorem deriveTerms (ht : FamilyTerminals) : PortTermsAfterRecords := by
  intro O g view input draws shape native pre claims shapes members i hi data point
  have hj : i.val < claims.length := by simpa [shapes, claimShapes] using i.isLt
  have h := agreement (shape := shape) view input draws pre ht data
    (List.ofFn (native.values data (tailPoint shape.rounds point))) point hi
    (List.getElem?_eq_getElem hj)
  rw [← pack claims i] at h
  exact h

end BinaryJoltQed.Piop.Reduce.Ports
