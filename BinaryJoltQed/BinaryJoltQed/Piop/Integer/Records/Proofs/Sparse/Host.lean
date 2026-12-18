import BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse.Bounds

/-!
# Compiling the sparse list into a fixed sequence of host windows

Each sparse member occupies a fixed window of the host rounds. Reindexing the members and cube
points preserves the input claims.
-/

noncomputable section
namespace BinaryJoltQed.Piop.Integer.Records.SparseProof

open Interactive

/-- A prepared member separates the fields read from the oracle from the verifier's data. -/
private structure Slot (s : SparseShape) (sh : Hosted.MemberShape) where
  claim : SparseField
  summand : SparseSources s → (Fin sh.windowLength → SparseField) → SparseField
  outputs : SparseSources s → (Fin sh.windowLength → SparseField) → Fin sh.outputCount → SparseField
  register : (Fin sh.windowLength → SparseField) → (Fin sh.outputCount → SparseField) → List SparsePending
  terminal : (Fin sh.windowLength → SparseField) → (Fin sh.outputCount → SparseField) → SparseField
  degree : ∀ r, Bounded sh.degrees (summand r)
  correct : ∀ r x, terminal x (outputs r x) = summand r x
  immediate : sh.defers = false

variable {s : SparseShape} {sh : Hosted.MemberShape}

/-- Evaluate a prepared member on one set of sources. -/
private def Slot.read (a : Slot s sh) (r : SparseSources s) : HostedMemberData :=
  ⟨sh.windowLength, sh.degrees, a.claim, a.summand r, sh.outputCount, a.outputs r, a.register, a.terminal⟩

/-- Public dimensions are fixed before the input and draws determine the verifier's fields. -/
private structure Template (s : SparseShape) where
  shape : Hosted.MemberShape
  prepare : PrologueInput s → (Fin s.drawCount → SparseField) → Slot s shape

/-- A list admits a single sequence of templates for all inputs, draws and sources. -/
private def Compiles (f : PrologueInput s → SparseSources s → (Fin s.drawCount → SparseField) →
    List HostedMemberData) : Prop :=
  ∃ ts : List (Template s), ∀ u r x, (ts.map fun t => (t.prepare u x).read r) = f u r x

/-- The empty list requires no windows. -/
private theorem empty : Compiles (s := s) (fun _ _ _ => []) := ⟨[], fun _ _ _ => rfl⟩

/-- Concatenating templates preserves the verifier's order. -/
private theorem append {f g : PrologueInput s → SparseSources s → (Fin s.drawCount → SparseField) →
    List HostedMemberData} (a : Compiles f) (b : Compiles g) :
    Compiles (fun u r x => f u r x ++ g u r x) := by
  obtain ⟨left, hl⟩ := a
  obtain ⟨right, hr⟩ := b
  exact ⟨left ++ right, fun u r x => by rw [List.map_append, hl, hr]⟩

/-- Prepare the comparison with its public schedule and seven or eight endpoints. -/
private theorem compare_slot (op : MOpcode) (n live : ℕ) (r : SparseSources s → ℕ → MRecord)
    (tau : (Fin s.drawCount → SparseField) → Fin n → SparseField)
    (xi : (Fin s.drawCount → SparseField) → Fin 6 → SparseField)
    (a b : (Fin s.drawCount → SparseField) → SparseField) :
    Compiles (fun _ src x => [comparisonMember op n (r src) (tau x) (xi x) (a x) (b x) live]) := by
  let m := fun x records => comparisonMember op n records (tau x) (xi x) (a x) (b x) live
  let base := m 0 (fun _ => dummyRecord op)
  let shape : Hosted.MemberShape := ⟨12 + n, base.degrees, by
    intro j; simp only [base, m, comparisonMember]; split_ifs <;> decide, base.endpointCount, false⟩
  let slot := fun x => m x (fun _ => dummyRecord op)
  refine ⟨[⟨shape, fun _ x => ⟨0, fun src => (m x (r src)).summand,
    fun src => (m x (r src)).endpoints, (slot x).register, (slot x).terminal,
    fun src => comparison_bound op n (r src) (tau x) (xi x) (a x) (b x) live,
    fun src => comparison_terminal op n (r src) (tau x) (xi x) (a x) (b x) live, rfl⟩⟩],
    fun _ _ _ => rfl⟩

/-- A decoder's terminal is the kernel times the three reported factors. -/
private theorem decode_slot (op : MOpcode) (n live : ℕ) (r : SparseSources s → ℕ → MRecord)
    (ps : PrologueInput s → (Fin s.drawCount → SparseField) →
      List (DecoderPiece × SparseField × SparseField)) :
    Compiles (fun u src x => [decoderMember op n (r src) (ps u x) live]) := by
  let base := decoderMember op n (fun _ => dummyRecord op) [] live
  let shape : Hosted.MemberShape := ⟨base.variableCount, base.degrees, by
    intro j; simp only [base, decoderMember]; split <;> decide, 3, false⟩
  let slot := fun u x => decoderMember op n (fun _ => dummyRecord op) (ps u x) live
  exact ⟨[⟨shape, fun u x => ⟨(slot u x).inputClaim,
    fun src => (decoderMember op n (r src) (ps u x) live).summand,
    fun src => (decoderMember op n (r src) (ps u x) live).endpoints,
    (slot u x).register, (slot u x).terminal,
    fun src => decoder_bound op n (r src) live (ps u x), fun _ _ => rfl, rfl⟩⟩], fun _ _ _ => rfl⟩

/-- The upper table variables suffice to reconstruct the auxiliary terminal from partials. -/
private theorem auxiliary_slot (a : AuxiliaryGeometry) (fit : auxiliaryPartialBits ≤ a.variableCount)
    (weights : PrologueInput s → Fin a.claimCount → ℕ → SparseField)
    (gamma : (Fin s.drawCount → SparseField) → Fin a.claimCount → SparseField)
    (values : PrologueInput s → Fin a.claimCount → SparseField) :
    Compiles (fun u src x => [auxiliaryMember ⟨a.variableCount, a.claimCount, weights u⟩
      src.auxiliaryTable (gamma x) (values u)]) := by
  let shape : Hosted.MemberShape :=
    ⟨a.variableCount, fun _ => 2, fun _ => by decide, 2 ^ auxiliaryPartialBits, false⟩
  let m := fun u x t => auxiliaryMember ⟨a.variableCount, a.claimCount, weights u⟩ t (gamma x) (values u)
  refine ⟨[⟨shape, fun u x => ⟨(m u x 0).inputClaim, fun src => (m u x src.auxiliaryTable).summand,
    fun src => (m u x src.auxiliaryTable).endpoints, (m u x 0).register, (m u x 0).terminal,
    fun src => auxiliary_bound ⟨a.variableCount, a.claimCount, weights u⟩ src.auxiliaryTable
      (gamma x) (values u), ?_, rfl⟩⟩], fun _ _ _ => rfl⟩
  intro src point
  exact congrArg (_ * ·) (partials point src.auxiliaryTable fit)

/-- Compile the two optional members of a block in comparison-then-decoder order. -/
private theorem block_slots (i : ℕ) (b : Block) :
    Compiles (s := s) (fun u src x => s.blockMembers u src x i b) := by
  unfold SparseShape.blockMembers
  apply append
  · by_cases h : SparseShape.hasComparison b.opcode
    · simp only [ite_eq_left h]
      exact compare_slot b.opcode b.logCapacity b.records (fun src => src.records i)
        (fun x => drawRange x (s.blockStart i) _) (fun x => drawRange x (s.blockStart i + b.logCapacity) _)
        (fun x => drawAt x (s.blockStart i + b.logCapacity + 6))
        (fun x => drawAt x (s.blockStart i + b.logCapacity + 7))
    · simp only [ite_eq_right h]; exact empty
  · by_cases h : SparseShape.hasDecoder b.opcode
    · simp only [ite_eq_left h]
      apply decode_slot b.opcode b.logCapacity b.records (fun src => src.records i)
    · simp only [ite_eq_right h]; exact empty

/-- A fixed list of templates works for every sparse input. -/
private theorem compile (wf : s.WellFormed) : Compiles s.sparseMembers := by
  unfold SparseShape.sparseMembers
  apply append
  · induction List.range s.blocks.length with
    | nil => exact empty
    | cons i is ih =>
      simp only [List.flatMap_cons]
      apply append _ ih
      cases h : s.blocks[i]? with
      | none => simp only; exact empty
      | some b => exact block_slots i b
  · split
    · exact empty
    · next a h =>
      have count : s.auxiliaryClaims = a.claimCount := by simp [SparseShape.auxiliaryClaims, h]
      exact auxiliary_slot (s := s) a (wf.2.2 a h)
        (fun u c => u.auxiliaryWeight (Fin.cast count.symm c))
        (fun x c => drawAt x (s.sparseDraws + c.val))
        (fun u c => u.auxiliaryValues (Fin.cast count.symm c))

/-- Every realized member inherits the terminal and degree proofs of its slot. -/
theorem member_properties (wf : s.WellFormed) (u : PrologueInput s) (r : SparseSources s)
    (x : Fin s.drawCount → SparseField) (m : HostedMemberData) (hm : m ∈ s.sparseMembers u r x) :
    TerminalMatchesSummand m ∧ DegreesBounded m := by
  obtain ⟨ts, plan⟩ := compile wf
  rw [← plan] at hm
  obtain ⟨t, _, rfl⟩ := List.mem_map.mp hm
  exact ⟨(t.prepare u x).correct r, specialize (member := (t.prepare u x).read r)
    ((t.prepare u x).degree r)⟩

/-- Index prepared slots by the very list of shapes used by the host. -/
private theorem index_slots (ts : List (Template s)) (u : PrologueInput s)
    (x : Fin s.drawCount → SparseField) :
    let shapes := ts.map Template.shape
    ∃ slots : (i : Fin shapes.length) → Slot s (shapes.get i), ∀ r,
      List.ofFn (fun i => (slots i).read r) = ts.map fun t => (t.prepare u x).read r := by
  induction ts with
  | nil => exact ⟨fun i => Fin.elim0 i, fun _ => rfl⟩
  | cons t ts ih =>
    obtain ⟨tail, ht⟩ := ih
    let shapes := ts.map Template.shape
    let slots : (i : Fin (shapes.length + 1)) → Slot s ((t.shape :: shapes).get i) :=
      Fin.cases (t.prepare u x) (fun i => tail i)
    refine ⟨slots, fun r => ?_⟩
    change List.ofFn (n := shapes.length + 1) (fun i => (slots i).read r) = _
    rw [List.ofFn_succ, List.map_cons, ← ht]
    rfl

/-- Choose a polynomial for each oracle evaluation, preserving the exact ordered member data. -/
theorem host_exists : SparseHostExists := by
  intro s wf
  obtain ⟨ts, plan⟩ := compile wf
  let shapes := ts.map Template.shape
  refine ⟨shapes, ?_⟩
  intro bundle sources u x
  obtain ⟨slots, indexed⟩ := index_slots ts u x
  choose p degree value using fun (i : Fin shapes.length) (data : bundle.Data) =>
    (slots i).degree (sources data)
  let host : SparseHost bundle shapes :=
    ⟨fun i => ⟨p i, degree i, fun data => (slots i).outputs (sources data),
      fun v => (slots i).terminal v.windowPoint v.ownOutputs⟩,
      fun i => (slots i).claim, fun i => (slots i).register⟩
  have read (data : bundle.Data) (i : Fin shapes.length) :
      host.memberData data i = (slots i).read (sources data) := by
    have eq := funext (value i data)
    simp only [host, SparseHost.memberData, Slot.read]
    rw [← eq]
  refine ⟨host, ⟨fun data => ?_, fun i => ⟨(slots i).immediate, fun _ => rfl⟩⟩, ?_⟩
  · rw [← plan, ← indexed, funext (read data)]
  · intro nativeShape native i _ data point
    let tail := Hosted.tailPoint (shapes.get i).windowLength point
    exact ((slots i).correct (sources data) tail).trans (value i data tail).symm

/-- Reindexing the Boolean cube and the list identifies both input languages. -/
theorem input_iff : SparseHostInputIff := by
  intro s bundle sources u x shapes host realized data
  constructor
  · rw [← realized.1 data]
    simp only [SparseHost.InputHolds, List.mem_ofFn, forall_exists_index,
      forall_apply_eq_imp_iff, MemberClaimHolds, SparseHost.memberData, host_cube]
    exact forall_congr' fun _ => eq_comm
  · intro nativeShape native claims
    simp [Hosted.hostInputLanguage, SparseHost.InputHolds]

end BinaryJoltQed.Piop.Integer.Records.SparseProof
