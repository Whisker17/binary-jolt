import BinaryJoltQed.Spec.Statements
import BinaryJoltQed.Spec.Proofs.Geometry
import BinaryJoltQed.Spec.Proofs.RunHeader

/-!
# Proofs of the statements about the relation, canonical rows and the honest header

## Main definitions

The private helper `allowance` gives each registered record type its maximum count and assigns
zero to other types.

## Main statements

* `canonical_allowAbsent`: `CanonicalAllowAbsent`.
* `canonical_presentInterval`: `CanonicalPresentInterval`.
* `canonical_geometry`: `CanonicalGeometry`.
* `sailRelation_congr`: `SailRelationCongr`.
* `traceExponent_of_witness`: the witness and its admitted header agree on the trace byte.
* `honestHeader_admits`: `HonestHeaderAdmits`.
* `fitsCapacity_honestHeader`: `FitsCapacityHonestHeader`.
* `honestHeader_admitted`: `HonestHeaderAdmitted`.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

namespace BinaryJoltQed.Spec

open Verifier Rv64i Run

/-- Every record table of a canonical RV64IM_Zicclsm row accepts an empty table. -/
theorem canonical_allowAbsent : CanonicalAllowAbsent := by
  intro reg canonical
  rcases canonical with rfl | rfl <;> exact ⟨fun _ => rfl, fun _ => rfl⟩

/-- The record domains of a canonical RV64IM_Zicclsm row are closed downward. -/
theorem canonical_presentInterval : CanonicalPresentInterval := by
  have down (k i j : ℕ) (le : i ≤ j) (hit : exponentMask 0 k j = true) :
      exponentMask 0 k i = true := by
    simp only [exponentMask, decide_eq_true_eq] at hit ⊢
    exact ⟨Nat.zero_le _, le.trans hit.2⟩
  intro reg canonical
  rcases canonical with rfl | rfl
  · exact ⟨fun _ => down 20, fun _ => down 20⟩
  · exact ⟨fun _ => down 24, fun _ => down 26⟩

variable {reg : Registration} {t : ℕ}

/-- Missing types have zero allowance. Both canonical rows allow an absent table. -/
private def allowance (reg : Registration) (ty : Full.RecordType) : ℕ :=
  if ty ∈ reg.recordTypes then (reg.domainOf ty).maxRealRecords else 0

/-- The present-type count matches the wire length exactly when every entry has a domain. -/
private theorem coverage (canonical : CanonicalMask3 reg) {rs : Full.RecordEntries}
    (valid : rs.valid = true) :
    (reg.recordTypes.filter fun ty => (rs.get ty).isSome).length = rs.length ↔
      ∀ ty ∉ reg.recordTypes, rs.capacityOf ty = 0 := by
  let seen := reg.recordTypes.filter fun ty => (rs.get ty).isSome
  let keys := rs.map Full.RecordEntry.type
  have distinct : seen.Nodup := by
    apply List.Nodup.filter
    rcases canonical with rfl | rfl <;> decide
  have subset : seen.toFinset ⊆ keys.toFinset := by
    intro ty h
    obtain ⟨e, he⟩ := Option.isSome_iff_exists.mp
      (List.mem_filter.mp (List.mem_toFinset.mp h)).2
    have hit : (e.type == ty) = true :=
      List.find?_some (p := fun a : Full.RecordEntry => a.type == ty) he
    exact List.mem_toFinset.mpr (List.mem_map.mpr
      ⟨e, List.mem_of_find?_eq_some he, eq_of_beq hit⟩)
  have lens : seen.toFinset.card = seen.length := List.toFinset_card_of_nodup distinct
  have lenk : keys.toFinset.card = rs.length :=
    (List.toFinset_card_of_nodup (uniqueTypes valid)).trans (List.length_map ..)
  change seen.length = rs.length ↔ _
  rw [← lens, ← lenk]
  constructor
  · intro equal ty missing
    apply capacityAbsent
    intro mem
    have key : ty ∈ keys.toFinset := List.mem_toFinset.mpr mem
    rw [← Finset.eq_of_subset_of_card_le subset equal.ge] at key
    exact missing (List.mem_filter.mp (List.mem_toFinset.mp key)).1
  · intro absent
    apply congrArg Finset.card
    apply Finset.Subset.antisymm subset
    intro ty mem
    obtain ⟨e, he, rfl⟩ := List.mem_map.mp (List.mem_toFinset.mp mem)
    have hit := lookupEntry (uniqueTypes valid) he
    apply List.mem_toFinset.mpr
    refine List.mem_filter.mpr ⟨?_, by rw [hit]; rfl⟩
    by_contra missing
    have zero := absent _ missing
    simp only [Full.RecordEntries.capacityOf, hit, Option.map_some, Option.getD_some] at zero
    have ok := List.all_eq_true.mp (Bool.and_eq_true_iff.mp valid).1 _ he
    simp [Full.RecordEntry.valid, zero] at ok

/-- The canonical admission checks reduce to per-type bounds and a single total charge. -/
private theorem recordChecks (canonical : CanonicalMask3 reg) {rs : Full.RecordEntries}
    (valid : rs.valid = true) :
    recordsAdmitted reg t rs = true ↔
      (∀ ty, rs.capacityOf ty ≤ allowance reg ty) ∧ Full.capacityCharge rs ≤ 2 ^ t := by
  have allowed (ty) : (reg.domainOf ty).allowAbsent = true := by
    rcases canonical with rfl | rfl <;> cases ty <;> rfl
  have one (ty) : (reg.domainOf ty).admitsType rs ty = true ↔
      rs.capacityOf ty ≤ (reg.domainOf ty).maxRealRecords := by
    unfold RecordDomain.admitsType Full.RecordEntries.capacityOf
    cases rs.get ty <;> simp [allowed]
  simp only [recordsAdmitted, Bool.and_eq_true, valid, true_and, List.all_eq_true,
    one, beq_iff_eq, coverage canonical valid, decide_eq_true_eq]
  apply and_congr_left'
  constructor
  · rintro ⟨present, absent⟩ ty
    unfold allowance
    split
    · exact present ty (by assumption)
    · exact (absent ty (by assumption)).le
  · intro h
    exact ⟨fun ty mem => by simpa only [allowance, ite_eq_left mem] using h ty,
      fun ty mem => by simpa [allowance, mem] using h ty⟩

/-- Every single capacity is bounded by the total charge. -/
private theorem withinCharge (rs : Full.RecordEntries) (ty : Full.RecordType) :
    rs.capacityOf ty ≤ Full.capacityCharge rs := by
  unfold Full.RecordEntries.capacityOf
  cases eq : rs.get ty with
  | none => exact Nat.zero_le _
  | some e =>
    exact List.single_le_sum (l := rs.map Full.RecordEntry.capacity) (fun _ _ => Nat.zero_le _)
      e.capacity (List.mem_map.mpr ⟨e, List.mem_of_find?_eq_some eq, rfl⟩)

/-- Both rows certify the same address bounds and at most 26 trace bits. -/
private theorem canonicalSizes {a b : ℕ} (canonical : CanonicalMask3 reg)
    (trace : reg.sizes.traceBits t = true) (ram : reg.sizes.ramBits a = true)
    (bytecode : reg.sizes.bytecodeBits b = true) :
    (1 ≤ t ∧ t ≤ 26) ∧ (5 ≤ a ∧ a ≤ 20) ∧ (1 ≤ b ∧ b ≤ 20) := by
  rcases canonical with rfl | rfl <;>
    simp only [benchmarkFields, fixtureFields, exponentMask, decide_eq_true_eq] at * <;> omega

/-- The verifier can recompute placement and the BitZ plan once the record checks pass. -/
private theorem admitRecords {s : ConfiguredStatement reg.configuration}
    {h : Header reg.configuration t} {base : BaseAdmitted reg.configuration}
    (canonical : CanonicalMask3 reg) (valid : reg.ValidPublic)
    (checked : admitBase s t h.logKRam.toNat h.finalPc = .ok base)
    (trace : base.traceExponent = t)
    (dims : dimensionsAdmitted reg base.statement h = true)
    (caps : statementCapsAdmitted reg base.statement = true)
    (records : recordsAdmitted reg t h.records = true) :
    ∃ p a, selectedPlacement h s.program.logKBytecode = some p ∧
      admitHeader reg s h p (selectedPlan h.integerCapacity) = .ok a ∧ a.base = base := by
  have masks := dims
  simp only [dimensionsAdmitted, Bool.and_eq_true] at masks
  obtain ⟨⟨⟨⟨⟨traceMask, ramMask⟩, bytecodeMask⟩, _⟩, _⟩, _⟩ := masks
  obtain ⟨ht, ha, hb⟩ := canonicalSizes canonical traceMask ramMask bytecodeMask
  have charge : Full.capacityCharge h.records ≤ 2 ^ t :=
    of_decide_eq_true (Bool.and_eq_true_iff.mp records).2
  have lim : Packing.Limits h := ⟨ht, ha, fun f =>
    (withinCharge h.records f.recordType).trans charge⟩
  obtain ⟨p, _, placement, geometry⟩ := Packing.geometry canonical traceMask records lim hb
  have plan := planAccepted h.integerCapacity
    ((headerTotal h records).trans (Nat.pow_le_pow_right (by decide) ht.2))
  obtain ⟨a, ok, same⟩ := acceptedOfChecks valid checked trace dims caps records
    plan placement geometry
  refine ⟨p, a, ?_, ok, same⟩
  rw [← checkedStatement checked]
  exact placement.1

/-- Admission accepts every valid header whose capacities are at most an admitted one's. -/
theorem canonical_geometry : CanonicalGeometry := by
  intro reg t statement old h p b a canonical ok ram pc valid le
  obtain ⟨checked, dims, caps, records, _⟩ := admissionFacts ok
  have oldValid := records
  simp only [recordsAdmitted, Bool.and_eq_true] at oldValid
  obtain ⟨limits, charge⟩ := (recordChecks canonical oldValid.1.1.1).mp records
  apply admitRecords canonical a.validRegistration _ a.traceExponent _ caps
  · apply (recordChecks canonical valid).mpr
    refine ⟨fun ty => (le ty).trans (limits ty), le_trans ?_ charge⟩
    rw [← chargeTypes valid, ← chargeTypes oldValid.1.1.1]
    apply le_trans (Finset.sum_le_sum fun ty _ => le ty)
    exact Finset.sum_le_sum_of_ne_zero fun ty _ hn =>
      List.mem_toFinset.mpr (of_not_not fun miss => hn (capacityAbsent miss))
  · rw [ram, pc]
    exact checked
  · simpa only [dimensionsAdmitted, ram] using dims

/-- The run conditions read only the statement, source, configuration and exponents. -/
theorem sailRelation_congr : SailRelationCongr := by
  intro shape shape' inst inst' config same source traceEq ramEq n states
  have ok := (acceptedFields inst).2.2
  rw [traceEq, ramEq] at ok
  obtain ⟨hs, hw, hi, hp⟩ := baseAgreement ok (acceptedFields inst').2.2 config same
  rw [admissibleRun_iff, admissibleRun_iff]
  unfold FetchesListed WithinWindow HaltsAs sailInit
  rw [source]
  generalize inst.statement = s₁ at same ⊢
  generalize inst'.statement = s₂ at same ⊢
  generalize inst.base = b₁ at hs hw hi hp ⊢
  generalize inst'.base = b₂ at hs hw hi hp ⊢
  generalize shape.configuration = c₁ at config s₁ b₁ ⊢
  generalize shape'.configuration = c₂ at config s₂ b₂ ⊢
  subst c₂
  cases eq_of_heq same
  cases b₁
  cases b₂
  dsimp only at hs hw hi hp
  cases eq_of_heq hs
  subst_vars
  rfl

/-- The honest header retains the RAM exponent and reports the observed halt. -/
private theorem honestFields {shape : Shape} {inst : Instance shape} {n : ℕ}
    {h : Header shape.configuration shape.logT} (honest : honestHeader inst n = some h) :
    h.logKRam = shape.logKRam ∧ h.finalPc = haltPc inst n := by
  obtain ⟨_, _, rfl⟩ := Option.map_eq_some_iff.mp honest
  exact ⟨rfl, rfl⟩

/-- The admitted trace length is a power of two with an encodable exponent. -/
private theorem traceExponent_of_admission {shape : Shape} (inst : Instance shape) :
    honestTraceExponent (2 ^ shape.logT) = some shape.logT := by
  have lower := inst.base.layout.1.trace.1
  rw [inst.admitted.traceExponent] at lower
  have upper := (baseFields inst).2.2.2.1
  simp [honestTraceExponent, Nat.log_pow (by decide : 1 < 2), lower, Verifier.Decode.logTMax,
    upper]

-- CHECK: crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::trace_exponent
-- reads the cycle count independently of the number of committed sheets.
/-- Computing the exponent from any witness of the admitted shape gives the trace byte
of its header. In particular the honest table meets this check without a further premise. -/
theorem traceExponent_of_witness {shape : Shape} (inst : Instance shape)
    (witness : Instance.Sheets shape) :
    honestTraceExponent (cycleCount witness) = some inst.header.logT :=
  traceExponent_of_admission inst

/-- Both canonical catalogues bound each enabled type by a power of two. -/
private theorem roundedAllowance (canonical : CanonicalMask3 reg) (ty : Full.RecordType)
    {c r : ℕ} (fits : c ≤ allowance reg ty) (rounded : Full.ladderK 2 c = some r) :
    r ≤ allowance reg ty := by
  unfold allowance at *
  split at fits
  · rename_i mem
    rw [ite_eq_left mem]
    have limit : ∃ k ≤ 31, (reg.domainOf ty).maxRealRecords = 2 ^ k := by
      rcases canonical with rfl | rfl
      · exact ⟨20, by decide, by cases ty <;> rfl⟩
      · cases ty
        case m => exact ⟨24, by decide, rfl⟩
        all_goals exact ⟨26, by decide, rfl⟩
    obtain ⟨k, small, eq⟩ := limit
    rw [eq] at fits ⊢
    obtain ⟨_, hit, _, high⟩ := ladderBounds fits small
    cases Option.some.inj (rounded.symm.trans hit)
    exact high
  · have zero := Nat.eq_zero_of_le_zero fits
    subst c
    have hr : r = 0 := Option.some.inj (rounded.symm.trans rfl)
    rw [hr]
    exact Nat.zero_le _

/-- The run fits the original capacities, so rounding preserves every per-type domain. -/
private theorem honestRecordsAdmitted {shape : Shape} {inst : Instance shape} {n : ℕ}
    (canonical : CanonicalMask3 shape.registration) (relation : SailRelation inst n)
    {h : Header shape.configuration shape.logT} (honest : honestHeader inst n = some h)
    (charge : Full.capacityCharge h.records ≤ 2 ^ shape.logT) :
    recordsAdmitted shape.registration shape.logT h.records = true := by
  obtain ⟨bound, states, run, fits⟩ := relation
  obtain ⟨_, eq, valid, facts⟩ := honestRecordFacts inst bound
  cases Option.some.inj (honest.symm.trans eq)
  have old := inst.admitted.recordsValid
  have entries := old
  simp only [recordsAdmitted, Bool.and_eq_true] at entries
  have limit := ((recordChecks canonical entries.1.1.1).mp old).1
  refine (recordChecks canonical valid).mpr ⟨fun ty => ?_, charge⟩
  apply roundedAllowance canonical ty _ (facts ty).1
  apply le_trans _ (limit ty)
  cases ty with
  | m i =>
    exact ((facts (.m i)).2.2 rfl).symm.trans_le
      ((exactInteger run bound honest i).trans_le
        ((fits.integer i).trans (headerLive _ entries.1.1.1 i)))
  | straddleLoad => exact (crossingCensus run bound .load).2.1.trans_le (fits.straddle .load)
  | straddleStore => exact (crossingCensus run bound .store).2.1.trans_le (fits.straddle .store)
  | _ => exact Nat.zero_le _

/-- The total rounded charge determines whether the verifier accepts the default honest header.
`crates/binary-jolt-arith/src/family/capacity.rs::capacity_charge` -/
theorem honestHeader_admits : HonestHeaderAdmits := by
  intro shape inst n canonical relation
  constructor
  · rintro ⟨h, honest, charge⟩
    have records := honestRecordsAdmitted canonical relation honest charge
    obtain ⟨_, _, run, _⟩ := relation
    obtain ⟨ram, pc⟩ := honestFields honest
    obtain ⟨_, dims, caps, _⟩ := admissionFacts inst.accepted
    have checked : admitBase inst.statement shape.logT h.logKRam.toNat h.finalPc =
        .ok {inst.base with finalPc := haltPc inst n, finalChecked := haltChecked run} := by
      rw [ram, pc]
      exact recheckPc (acceptedFields inst).2.2 (haltChecked run)
    obtain ⟨p, a, selected, ok, _⟩ := admitRecords (h := h) canonical
      inst.admitted.validRegistration checked inst.admitted.traceExponent
      (by unfold dimensionsAdmitted; rw [ram]; exact dims) caps records
    rw [inst.bytecodeExponent] at selected
    exact ⟨h, honest, traceExponent_of_admission inst, p, a, selected, ok⟩
  · rintro ⟨h, honest, _, _, _, _, ok⟩
    have records := (admissionFacts ok).2.2.2.1
    exact ⟨h, honest, of_decide_eq_true (Bool.and_eq_true_iff.mp records).2⟩

/-- Every admissible run fits its honest header. -/
theorem fitsCapacity_honestHeader : FitsCapacityHonestHeader := by
  intro shape inst n states h b bound run honest valid
  have counts (i) := (exactInteger run bound honest i).symm.le
  refine ⟨counts, ?_, exactFamily run bound honest⟩
  intro plan mem
  have present : b = some plan := mem
  rw [present] at valid
  have selected : selectedPlan h.integerCapacity = some plan := of_decide_eq_true valid
  obtain ⟨_, eq, entries, _⟩ := honestRecordFacts inst bound
  cases Option.some.inj (honest.symm.trans eq)
  exact (Finset.sum_le_sum fun i _ => (counts i).trans (headerLive h entries i)).trans
    (selectedSlots selected)

/-- An instance with the default honest header exists exactly when the rounded capacities fit.
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities` -/
theorem honestHeader_admitted : HonestHeaderAdmitted := by
  intro shape inst n canonical relation
  constructor
  swap
  · rintro ⟨h, honest, _, placement, plan, inst', _, _, _, _⟩
    have records := (admissionFacts inst'.accepted).2.2.2.1
    exact ⟨h, honest, of_decide_eq_true (Bool.and_eq_true_iff.mp records).2⟩
  intro fits
  obtain ⟨h, honest, trace, placement, a, _, accepted⟩ :=
    (honestHeader_admits shape inst n canonical relation).mp fits
  obtain ⟨bound, states, run, _⟩ := relation
  obtain ⟨ram, pc⟩ := honestFields honest
  obtain ⟨checked, _, _, _, headerEq⟩ := admissionFacts accepted
  have baseEq : a.base =
      {inst.base with finalPc := haltPc inst n, finalChecked := haltChecked run} := by
    rw [ram, pc] at checked
    exact Except.ok.inj (checked.symm.trans (recheckPc (acceptedFields inst).2.2 (haltChecked run)))
  have source : SourceProgram shape.configuration a.base inst.source := by
    rw [baseEq]
    refine ⟨?_, inst.sourceProgram.listed, inst.sourceProgram.decodes⟩
    intro address instruction listed
    obtain ⟨k, row, index, lower, stored⟩ := inst.sourceProgram.lowers _ _ listed
    refine ⟨k, row, index, lower, ?_⟩
    cases stored
    constructor <;> assumption
  let plan := selectedPlan h.integerCapacity
  let next : Shape :=
    { shape with
      records := h.records
      placement := placement
      bitzPlan := plan }
  have header : next.header h.finalPc = h := by
    change Header.mk shape.logKRam h.finalPc h.records = h
    rw [← ram]
  let inst' : Instance next :=
    ⟨inst.statement, inst.source, h.finalPc, a, by rw [header]; exact accepted,
      inst.bytecodeExponent, source, inst.digestMatches⟩
  have run' := (sailRelation_congr shape next inst inst' rfl HEq.rfl rfl rfl rfl n states).mp run
  refine ⟨h, honest, trace, placement, plan, inst', rfl, rfl, header, ⟨bound, states, run', ?_⟩, ?_⟩
  · have valid := a.bitzPlanValid
    rw [headerEq] at valid
    change FitsCapacity a.header a.bitzPlan inst.source states
    rw [headerEq]
    exact fitsCapacity_honestHeader shape inst n states h _ bound run honest valid
  · obtain ⟨_, hp, _, _⟩ := run.halts
    change haltPc inst' n = h.finalPc
    rw [pc, loopFinal run.initial (fun j => (run.retires j).2.2) hp,
      loopFinal run'.initial (fun j => (run'.retires j).2.2) hp]

end BinaryJoltQed.Spec
