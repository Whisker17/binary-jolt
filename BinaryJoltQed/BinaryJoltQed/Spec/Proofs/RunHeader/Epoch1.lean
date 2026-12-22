import BinaryJoltQed.Spec.Proofs.RunHeader
import BinaryJoltQed.Spec.Proofs.Counts.Epoch1

/-!
# Exact class counts of the honest epoch-1 header and the bounds of an extracted run

The honest epoch-1 header reads back the exact census of every class and the exact crossing
count of each family. An extracted run that fits a valid header has at most the live count of
each class, so each family fits its live population and its reservation. The last bound is the
epoch-5 family bound, now derived from the class bounds.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

namespace BinaryJoltQed.Spec.Epoch1

open Rv64i Run Verifier

variable {shape : Shape} {inst : Instance shape} {n : ℕ} {states : Fin (n + 1) → SailState}

/-! ### The honest header -/

/-- The honest header carries valid record entries under every policy. -/
theorem honestHeader_valid {policy : CapacityPolicy}
    {header : Header shape.configuration shape.logT}
    (honest : honestHeader inst n policy = some header) : header.records.valid = true := by
  obtain ⟨records, built, rfl⟩ := Option.map_eq_some_iff.mp honest
  exact honestRecords_valid built

/-- The honest header reads back the exact census of every class, under every policy. -/
theorem exactClass (run : AdmissibleRun inst n states) {policy : CapacityPolicy}
    {header : Header shape.configuration shape.logT}
    (honest : honestHeader inst n policy = some header) (type : Full.Epoch1.RecordType) :
    header.records.liveCount type = classCount inst.source states type := by
  obtain ⟨records, built, rfl⟩ := Option.map_eq_some_iff.mp honest
  exact (honestRecords_liveCount built type).trans (runClassCount_eq run type)

/-- The honest live population of a crossing family is the exact crossing count of the run. -/
theorem exactFamily (run : AdmissibleRun inst n states) {policy : CapacityPolicy}
    {header : Header shape.configuration shape.logT}
    (honest : honestHeader inst n policy = some header) (family : StraddleFamily) :
    straddleCount inst.source states family = header.familyLive family.kind := by
  obtain ⟨records, built, rfl⟩ := Option.map_eq_some_iff.mp honest
  show _ = Full.Epoch1.familyLive records family.kind
  rw [honestRecords_familyLive built, straddleCount_eq_sum]
  exact congrArg List.sum (List.map_congr_left fun type _ => (runClassCount_eq run type).symm)

/-- The honest reservation of a crossing family covers the crossings of the run. -/
theorem exactFamily_le_reserved (run : AdmissibleRun inst n states) {policy : CapacityPolicy}
    {header : Header shape.configuration shape.logT}
    (honest : honestHeader inst n policy = some header) (family : StraddleFamily) :
    straddleCount inst.source states family ≤ header.familyReserved family.kind :=
  (exactFamily run honest family).trans_le
    (Full.Epoch1.familyLive_le_familyCapacity (honestHeader_valid honest) family.kind)

/-! ### An extracted run -/

section Fits

variable {configuration : Bytecode.Configuration} {logT : ℕ} {header : Header configuration logT}
  {bitzPlan : Option BitzPlan} {source : Program}

/-- Each M class of a fitting run has at most the live count of its header entry. -/
theorem FitsCapacity.integer (fits : FitsCapacity header bitzPlan source states)
    (mClass : Fin mClassCount) : integerCount source states mClass ≤ header.integerCount mClass :=
  fits.census (.m mClass)

/-- Each class of a fitting run has at most the capacity of its header entry. -/
theorem FitsCapacity.class_le_capacity (fits : FitsCapacity header bitzPlan source states)
    (valid : header.records.valid = true) (type : Full.Epoch1.RecordType) :
    classCount source states type ≤ header.records.capacityOf type :=
  (fits.census type).trans (Full.Epoch1.RecordEntries.liveCount_le_capacityOf valid type)

/-- The crossings of each family of a fitting run number at most the family's live population. -/
theorem FitsCapacity.straddle_le_live (fits : FitsCapacity header bitzPlan source states)
    (valid : header.records.valid = true) (family : StraddleFamily) :
    straddleCount source states family ≤ header.familyLive family.kind := by
  rw [straddleCount_eq_sum]
  show _ ≤ Full.Epoch1.familyLive header.records family.kind
  rw [Full.Epoch1.familyLive_eq_sum valid]
  exact List.sum_le_sum fun type _ => fits.census type

/-- The crossings of each family of a fitting run fit the family's reservation: the epoch-5
family bound. -/
theorem FitsCapacity.straddle_le_reserved (fits : FitsCapacity header bitzPlan source states)
    (valid : header.records.valid = true) (family : StraddleFamily) :
    straddleCount source states family ≤ header.familyReserved family.kind :=
  (fits.straddle_le_live valid family).trans
    (Full.Epoch1.familyLive_le_familyCapacity valid family.kind)

end Fits

end BinaryJoltQed.Spec.Epoch1
