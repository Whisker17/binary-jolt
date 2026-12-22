import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.Commitment
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.AdmittedShape
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.FrontPacking
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Arithmetic.Front
import BinaryJoltQed.Piop.Integer.Records.Proofs.Admission.Plan
import BinaryJoltQed.Spec.Proofs.SlotBound

/-!
# The selected epoch-1 packing for the arithmetic reader

The decoder takes an M-only projection of the ordered entries. The original
frame still supplies the crossing tables, the offset of the M suffix and all
committed sheets. Selection uses the capacities before binding the live counts.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.PackingAdapter

open Integer Integer.Bridge
open Integer.Records hiding Shape
open Spec.Epoch1 (Shape Instance)
open Commitment (reader)
open private CrossingRegistration.AdmittedShape.choices from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.AdmittedShape
open private Integer.Records.Admission.selected_layout from
  BinaryJoltQed.Piop.Integer.Records.Proofs.Admission.Plan
open private Integer.canonical from BinaryJoltQed.Piop.Integer.Proofs.AdmittedPlacement

section Decoder

/-- The M IDs have the same offset in the two catalogues. Copy the optional
count verbatim, including the word for a present class with no live records. -/
def project (e : Full.Epoch1.RecordEntry) : Option Full.RecordEntry :=
  match e.type with
  | .m j => some ⟨.m j, e.capacity, e.count⟩
  | _ => none

def entries (rs : Full.Epoch1.RecordEntries) : Full.RecordEntries := rs.filterMap project

variable (rs : Full.Epoch1.RecordEntries)

/-- The decoder sees the M subsequence in wire order, with the same IDs and charge. -/
theorem order_charge :
    (entries rs).map (·.type.id) =
      (rs.filter (·.type.family == .integerM)).map (·.type.id) ∧
    Full.capacityCharge (entries rs) = Full.Epoch1.familyCapacity rs .integerM := by
  unfold entries Full.capacityCharge Full.Epoch1.familyCapacity
  induction rs with
  | nil => exact ⟨rfl, rfl⟩
  | cons e rs ih =>
    rcases e with ⟨ty, cap, count⟩
    simp only [List.filterMap_cons, List.filter_cons]
    cases ty with
    | m j =>
      have add (xs ys : List ℕ) (eq : xs.sum = ys.sum) :
          (cap :: xs).sum = (cap :: ys).sum := by rw [List.sum_cons, List.sum_cons, eq]
      exact ⟨congrArg (List.cons (6 + j.val)) ih.1, add _ _ ih.2⟩
    | _ => exact ih

private theorem only_m {e : Full.RecordEntry} (h : e ∈ entries rs) :
    ∃ j, e.type = .m j := by
  obtain ⟨x, _, hx⟩ := List.mem_filterMap.mp h
  rcases x with ⟨ty, cap, count⟩
  cases ty with
  | m j =>
    have eq : (⟨.m j, cap, count⟩ : Full.RecordEntry) = e := Option.some.inj hx
    exact ⟨j, congrArg Full.RecordEntry.type eq.symm⟩
  | _ => simp [project] at hx

theorem entries_valid (h : rs.valid = true) : (entries rs).valid = true := by
  obtain ⟨each, order⟩ := Bool.and_eq_true_iff.mp h
  apply Bool.and_eq_true_iff.mpr
  constructor
  · apply List.all_eq_true.mpr
    intro e he
    obtain ⟨x, hx, eq⟩ := List.mem_filterMap.mp he
    have ok := List.all_eq_true.mp each x hx
    rcases x with ⟨ty, cap, count⟩
    cases ty with
    | m j =>
      have same : (⟨.m j, cap, count⟩ : Full.RecordEntry) = e := Option.some.inj eq
      subst e
      exact ok
    | _ => simp [project] at eq
  · rw [(order_charge rs).1]
    exact (Spec.increasingIds _).mpr (((Spec.increasingIds _).mp order).sublist
      (List.filter_sublist.map _))

/-- Lookup commutes with projection even for an absent opcode. -/
theorem lookup (j : Fin 13) :
    Full.RecordEntries.get (entries rs) (.m j) =
      (Full.Epoch1.RecordEntries.get rs (.m j)).map
        (fun e => (⟨.m j, e.capacity, e.count⟩ : Full.RecordEntry)) := by
  unfold Full.RecordEntries.get Full.Epoch1.RecordEntries.get entries
  induction rs with
  | nil => rfl
  | cons e rs ih =>
    rcases e with ⟨ty, cap, count⟩
    rw [List.filterMap_cons, List.find?_cons]
    cases ty with
    | m k =>
      by_cases same : k = j
      · subst k
        simp [project]
      · have miss : (Full.Epoch1.RecordType.m k == .m j) = false :=
          beq_eq_false_iff_ne.mpr (by simp [same])
        simp [project, same, miss, ih]
    | _ => exact ih

theorem keyed (j : Fin 13) :
    (entries rs).capacityOf (.m j) = rs.capacityOf (.m j) ∧
    (entries rs).liveCount (.m j) = rs.liveCount (.m j) := by
  unfold Full.RecordEntries.capacityOf Full.RecordEntries.liveCount
    Full.Epoch1.RecordEntries.capacityOf Full.Epoch1.RecordEntries.liveCount
  rw [lookup]
  cases Full.Epoch1.RecordEntries.get rs (.m j) <;> exact ⟨rfl, rfl⟩

theorem m_charge (h : rs.valid = true) :
    Full.mCapacity (entries rs) = Full.Epoch1.familyCapacity rs .integerM := by
  have classes : Full.Epoch1.familyTypes .integerM =
      (List.finRange 13).map Full.Epoch1.RecordType.m :=
    Full.Epoch1.familyTypes_eq .integerM
  rw [Full.Epoch1.familyCapacity_eq_sum h, classes, List.map_map, Full.mCapacity]
  congr 1
  exact List.map_congr_left fun j _ => (keyed rs j).1

private def domain (d : Full.RecordDomain) : Spec.RecordDomain :=
  ⟨Full.maskContains d.presentLogRows, d.keyLogRowsMax, d.maxRealRecords, d.allowAbsent⟩

/-- The decoder uses the selected descriptor's M domains. Crossing entries
are absent here because their class tables are read directly from the frame.
No second placement search or descriptor digest is involved. -/
def registration (r : Full.Epoch1.Registration) : Spec.Registration where
  configuration := r.configuration
  programModes mode := match mode with
    | .publicProgram => r.programMode == .publicProgram
    | .committedProgram => r.programMode == .committed
  sizes := ⟨Full.maskContains r.sizes.traceBits, Full.maskContains r.sizes.ramBits,
    Full.maskContains r.sizes.bytecodeBits, Full.maskContains r.sizes.imageBits,
    Full.maskContains r.sizes.staticRowBits, Full.maskContains r.sizes.committedRowBits⟩
  integerDomain j := domain (r.domain (.m j))
  straddleDomain _ := Spec.catalogueDomain 28
  nativePolicy := ⟨r.nativePolicy.digitWidthMax, r.nativePolicy.digitCountMax,
    r.nativePolicy.nativeSheetsMax⟩
  caps := ⟨r.caps.tiles, r.caps.expandedCoefficients, r.caps.pointerReadEntries⟩
  statementCaps := ⟨r.statementCaps.publicIoWordsMax, r.statementCaps.adviceBytesMax⟩
  continuationScope := match r.continuationScope with
    | .singleOnly => .singleOnly
    | .advised => .advised
    | .singleAdvised => .singleAdvised

private theorem missing (ty : Full.RecordType) (other : ∀ j, ty ≠ .m j) :
    Full.RecordEntries.get (entries rs) ty = none := by
  cases found : Full.RecordEntries.get (entries rs) ty with
  | none => rfl
  | some e =>
    have hit : e.type = ty := eq_of_beq
      (List.find?_some (p := fun a : Full.RecordEntry => a.type == ty) found)
    obtain ⟨j, eq⟩ := only_m rs (List.mem_of_find?_eq_some found)
    exact (other j (hit.symm.trans eq)).elim

variable (r : Full.Epoch1.Registration)

private theorem domains {t : ℕ} (onM : r.configuration.m = true)
    (admitted : r.capacitiesAdmitted t rs = true) :
    (registration r).recordTypes.all (fun ty =>
      ((registration r).domainOf ty).admitsType (entries rs) ty) = true := by
  have load := missing rs .straddleLoad (by intro j h; cases h)
  have store := missing rs .straddleStore (by intro j h; cases h)
  rw [Spec.Registration.recordTypes, List.all_append, Bool.and_eq_true]
  constructor
  · split
    · simp [Spec.Registration.domainOf, Spec.RecordDomain.admitsType, load, store,
        registration, Spec.catalogueDomain]
    · rfl
  · split
    · apply List.all_eq_true.mpr
      intro ty hty
      obtain ⟨j, _, rfl⟩ := List.mem_map.mp hty
      have key : Full.Epoch1.DomainKey.m j ∈ Full.Epoch1.domainKeys r.configuration :=
        (Full.Epoch1.RecordType.mem_domainKeys r.configuration (.m j)).mpr onM
      simp only [Full.Epoch1.Registration.capacitiesAdmitted, Bool.and_eq_true,
        List.all_eq_true] at admitted
      have check := admitted.1.1.2 _ key (.m j) List.mem_cons_self
      change (domain (r.domain (.m j))).admitsType (entries rs) (.m j) = true
      rw [Spec.RecordDomain.admitsType, lookup]
      unfold Full.Epoch1.admitsType at check
      cases h : Full.Epoch1.RecordEntries.get rs (.m j) <;> rw [h] at check <;> exact check
    · rfl

private theorem present (onM : r.configuration.m = true) (valid : rs.valid = true) :
    ((registration r).recordTypes.filter fun ty =>
      (Full.RecordEntries.get (entries rs) ty).isSome).length = (entries rs).length := by
  let keys := (registration r).recordTypes
  let found := keys.filter fun ty => (Full.RecordEntries.get (entries rs) ty).isSome
  have unique : keys.Nodup := by
    unfold keys Spec.Registration.recordTypes
    have on : (registration r).configuration.m = true := onM
    rw [on]
    cases (registration r).configuration.zicclsm <;> decide
  have subset : found ⊆ (entries rs).map Full.RecordEntry.type := by
    intro ty h
    have hit := (List.mem_filter.mp h).2
    simpa [Full.RecordEntries.get, List.isSome_find?, List.mem_map] using hit
  have all := entries_valid rs valid
  have back : (entries rs).map Full.RecordEntry.type ⊆ found := by
    intro ty h
    obtain ⟨e, he, rfl⟩ := List.mem_map.mp h
    obtain ⟨j, hj⟩ := only_m rs he
    apply List.mem_filter.mpr
    refine ⟨?_, ?_⟩
    · change e.type ∈ (registration r).recordTypes
      rw [Spec.Registration.recordTypes]
      refine List.mem_append.mpr (.inr ?_)
      rw [hj, show (registration r).configuration.m = true from onM, ite_eq_left rfl]
      exact List.mem_map.mpr ⟨j, List.mem_finRange j, rfl⟩
    · exact congrArg Option.isSome (Spec.lookupEntry (Spec.uniqueTypes all) he)
  have same := Nat.le_antisymm ((unique.filter _).length_le_of_subset subset)
    ((Spec.uniqueTypes all).length_le_of_subset back)
  simpa only [List.length_map] using same

end Decoder

variable {s : Shape} (i : Instance s)

include i in
/-- The projected entries pass the arithmetic reader's entire record check. -/
theorem decoder_admitted (onM : s.configuration.m = true) :
    Spec.recordsAdmitted (registration s.registration) s.logT (entries s.records) = true := by
  have cap := i.domain.capacities
  have total := (Full.Epoch1.familyCapacity_le_of_admitted i.records cap .integerM).2
  have top := Full.Epoch1.mCapacity_le_of_admitted cap
  simp only [Spec.recordsAdmitted, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]
  exact ⟨⟨⟨entries_valid s.records i.records, domains s.records s.registration onM cap⟩,
    present s.records s.registration onM i.records⟩,
    (order_charge s.records).2.trans_le total, (m_charge s.records i.records).trans_le top⟩

private def header : Spec.Header s.configuration s.logT :=
  ⟨s.logKRam, i.finalPc, entries s.records⟩

private def counts (onM : s.configuration.m = true) : Verifier.ClassCounts s.configuration s.logT :=
  ⟨(header i).integerWords, (header i).bigintWords,
    Spec.Header.classWords_withinTrace (registration := registration s.registration)
      (header i) (decoder_admitted i onM)⟩

private theorem count_eq (onM : s.configuration.m = true) (j : Fin Verifier.mClassCount) :
    ((counts i onM).integer.toOption.map fun v => (v.get j).toNat).getD 0 =
      i.header.integerCount j := by
  have read {b : Bool} (h : b = true) {α : Type} (x : α) :
      (Verifier.When.some h x).toOption = some x := by subst b; rfl
  obtain ⟨le, lt⟩ := Spec.entryBounds (entries_valid s.records i.records) (.m j)
  have same : (entries s.records).liveCount (.m j) = i.header.integerCount j :=
    (keyed s.records j).2
  rw [← same]
  simp [counts, Spec.Header.integerWords, header, onM, read,
    Vector.get_eq_getElem, UInt32.toNat_ofNat']
  exact le.trans_lt lt

/-- Recover the sparse schedule from the selected reservation before binding
the live counts. The same argument covers zero live records. -/
theorem sparse_admitted {b : Spec.BitzPlan} (hb : s.bitzPlan = some b) :
    ∃ sp : SparsePlan, arithmeticPlan s.integerCapacity i.header.integerCount b = some sp ∧
      sp.layout = b.boundLayout s.integerCapacity i.header.integerCount ∧
      sp.layout.counts = (fun op => i.header.integerCount op.index) ∧
      sp.Admitted ∧ sp.UsesPlan b s.integerCapacity i.header.integerCount := by
  have valid := i.placed.plan_admitted
  rw [hb] at valid
  have covered : ∀ j, i.header.integerCount j ≤ s.integerCapacity j :=
    fun j => Full.Epoch1.RecordEntries.liveCount_le_capacityOf i.records (.m j)
  have bounded (j : Fin Verifier.mClassCount) : s.integerCapacity j < 2 ^ 32 :=
    lt_of_eq_of_lt (keyed s.records j).1.symm
      (Spec.entryBounds (entries_valid s.records i.records) (.m j)).2
  obtain ⟨sp, recov, layout, census, capacity, uses⟩ :=
    selected_sparse valid i.header.integerCount covered
  have fits := Integer.Records.Admission.selected_layout (counts := s.integerCapacity) (plan := b)
    hb bounded covered
  rw [← layout] at fits
  refine ⟨sp, recov, layout, census, ?_, uses⟩
  refine sparse_geometry sp fits.1 fits.2.2 fits.2.1 ?_ capacity
  rw [Integer.Records.Admission.selected_rank valid recov]
  exact b.rank.isLt

/-- Retain the epoch-1 writer and M decoder on all sheets. For crossing
records the reader reconstructs from the two live tables and sheet zero. -/
def geometry : Constraints.Run.WitnessGeometry (2 ^ s.logT) where
  logSheets := s.placement.logSheets
  nativeColumns := i.frame.nativeColumns
  integerLive := i.frame.witnessGeometry.integerLive
  integerCapacity := i.frame.witnessGeometry.integerCapacity
  straddleCapacity family := match family with
    | .load => i.frame.ranks .load
    | .store => i.frame.ranks .store
  place := i.frame.placeRecords
  decodeStraddle w := Constraints.Run.Epoch1.records (w ⟨0, Nat.two_pow_pos _⟩)
    i.frame.widths (rows i) ((i.frame.decodeTable w .load).live ++
      (i.frame.decodeTable w .store).live)
  decodeInteger := i.frame.witnessGeometry.decodeInteger

private def configured (onM : s.configuration.m = true) (sp : SparsePlan)
    (caps : sp.layout.capacities = fun op => s.integerCapacity op.index)
    (census : sp.layout.counts = fun op => i.header.integerCount op.index)
    (valid : sp.Admitted) : ConfiguredLayout where
  logT := s.logT
  configuration := s.configuration
  supported := by
    have scope := i.scope
    simp only [Bytecode.Configuration.InScope, Bool.and_eq_true, Bool.not_eq_true'] at scope
    exact ⟨onM, scope.1.1.1, scope.1.1.2, scope.1.2, scope.2⟩
  header := counts i onM
  geometry := geometry i
  widths := i.frame.widths
  pub := rows i
  layout := sp.layout
  census op := (congrFun census op).trans (count_eq i onM op.index).symm
  population := census.symm
  reservation := by
    rw [caps]
    exact funext fun op => congrFun i.placed.capacities (MOpcode.index op)
  capacities := by
    intro op
    change i.header.integerCount (MOpcode.index op) ≤ s.placement.integerCapacity (MOpcode.index op)
    rw [i.placed.capacities]
    exact Full.Epoch1.RecordEntries.liveCount_le_capacityOf i.records (.m (MOpcode.index op))
  admitted := valid.1
  canonical := Integer.canonical _ valid.1
  bounded := mLayout_residualBounded _ valid.1

private theorem words (onM : s.configuration.m = true) :
    (counts i onM).integer = Spec.Epoch1.integerWords s.configuration s.records := by
  have live (j : Fin Verifier.mClassCount) :
      (entries s.records).liveCount (.m j) = s.records.liveCount (.m j) :=
    (keyed s.records j).2
  simp only [counts, header, Spec.Header.integerWords, Spec.Epoch1.integerWords, live]

/-- Identify the dependent schedule only after eliminating the layout equality.
The auxiliary capacity is uniquely determined by that schedule. -/
private theorem arithmetic (u : FrontPacking) (b : Spec.BitzPlan)
    (chosen : Spec.selectedPlan u.frame.header.integerCapacity = some b)
    (sp : SparsePlan) (recov : arithmeticPlan u.frame.header.integerCapacity
      u.frame.header.integerCount b = some sp)
    (same : u.layout.layout = sp.layout) (valid : sp.Admitted) :
    ∃ a : u.Arithmetic, a.plan = b ∧ u.sparse a.levels = sp := by
  rcases sp with ⟨layout, schedule, cap⟩
  change u.layout.layout = layout at same
  subst layout
  let sp : SparsePlan := ⟨u.layout.layout, schedule, cap⟩
  have checked : cap = sp.capacity := valid.2.2.2.2.1
  have eq : u.sparse schedule = sp :=
    congrArg (fun root => (⟨u.layout.layout, schedule, root⟩ : SparsePlan)) checked.symm
  have count : sp.leafSources.pieceCount = u.layout.layout.originalClasses.length :=
    LeafProof.piece_count valid
  have kinds (index : Fin sp.leafSources.pieceCount) :
      sp.leafSources.kind index =
        (u.layout.layout.originalClasses.get (Fin.cast count index)).2.kind := by
    have bound : index.val < u.layout.layout.originalClasses.length := by
      rw [← count]
      exact index.isLt
    change ((u.layout.layout.originalClasses[index.val]?).map fun entry => entry.2.kind).getD
      .native = _
    rw [List.getElem?_eq_getElem bound]
    rfl
  have recovered := recov.trans (congrArg some eq.symm)
  let catalogue := admittedCatalogue u.layout sp.leafSources count kinds
  exact ⟨⟨b, chosen, schedule, recovered, catalogue⟩, rfl, eq⟩

/-- Positive M capacity selects the configured reader and the ordered sparse
catalogue on the original commitment. The arithmetic decoder drops precisely
the crossing prefix. Its input still includes every sheet of the frame.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::m_rects`,
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PinnedArithmetic::from_layout` -/
theorem selectedPacking (pos : 0 < Full.Epoch1.familyCapacity s.records .integerM) :
    ∃ (u : FrontPacking) (v : u.ReaderValid) (a : u.Arithmetic),
      u.frame = i.frame ∧ HEq u.layout.pub (reader i).program.pub ∧
      s.bitzPlan = some a.plan ∧
      u.layout.layout = a.plan.boundLayout s.integerCapacity i.header.integerCount ∧
      u.registration = registration s.registration ∧ u.records = entries s.records ∧
      HEq u.layout.header.integer (Spec.Epoch1.integerWords s.configuration s.records) ∧
      HEq u.layout.geometry (geometry i) ∧
      u.layout.layout.capacities = (fun op => s.integerCapacity op.index) ∧
      u.layout.layout.counts = (fun op => i.header.integerCount op.index) ∧
      s.placement.integer = some u.integer ∧
      u.physical = physicalAt i.frame u.integer (packedPlan u.packing) ∧
      u.packing.placement.rectangles = s.placement.rects.drop i.header.prefix.segments.length ∧
      u.packing.placement.Admitted ∧ (u.sparse a.levels).Admitted ∧
      (u.sparse a.levels).UsesPlan a.plan s.integerCapacity i.header.integerCount ∧
      (u.front v a).Pinned (u.sparse a.levels) ∧
      ∃ read : s.Sheets ≃ u.packing.placement.Witness, ∀ w,
        HEq (read w) w ∧
        (u.front v a).projection.f (read w) = (packedPlan u.packing).witnessBits (read w) := by
  obtain ⟨onM, p, b, hp, hb⟩ := CrossingRegistration.AdmittedShape.choices i pos
  obtain ⟨sp, recov, layout, census, valid, uses⟩ := sparse_admitted i hb
  have caps : sp.layout.capacities = fun op => s.integerCapacity op.index := by
    rw [layout, Spec.BitzPlan.bound_capacities]
  let u : FrontPacking :=
    { frame := i.frame
      integer := p
      selected := hp
      layout := configured i onM sp caps census valid
      configuration := rfl
      time := rfl
      sheets := rfl
      widths := rfl
      capacities := caps
      census := fun op => congrFun census op
      registration := registration s.registration
      records := entries s.records
      live := fun op => (keyed s.records op.index).2.trans (congrFun census op).symm
      reserved := fun op => (keyed s.records op.index).1 }
  have v : u.ReaderValid :=
    ⟨i.scope, decoder_admitted i onM, i.dimensions.hTrace, i.selectedLayout.2.1⟩
  obtain ⟨a, plan, sparse⟩ := arithmetic u b hb sp recov rfl valid
  have pub : HEq (rows i) i.base.pub :=
    (Constraints.Run.Epoch1.selectedRowsOfFrame i.frame i.base i.source i.sourceProgram rfl
      i.baseChecks.2.2.1 i.selectedLayout i.baseChecks.2.1).1
  refine ⟨u, v, a, rfl, pub.trans (reader i).pub.symm, hb.trans (congrArg some plan.symm),
    ?_, rfl, rfl, heq_of_eq (words i onM), HEq.rfl, caps, census, hp, u.physical_eq,
    rfl, u.admitted v, ?_, ?_, u.pinned v a, Equiv.refl s.Sheets,
    fun w => ⟨HEq.rfl, (u.front v a).projection_eq w⟩⟩
  · rw [plan]
    exact layout
  · rw [sparse]
    exact valid
  · rw [sparse, plan]
    exact uses

end BinaryJoltQed.Piop.Composition.Epoch1.PackingAdapter
