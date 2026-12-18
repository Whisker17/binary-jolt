import BinaryJoltQed.Piop.Memory.Read.Statements
import BinaryJoltQed.Spec.Proofs.PublicRows

/-!
# The interface records of the memory read batch

## Main statements

* `readDimensions_of_admission`: proof of `ReadDimensionsOfAdmission`.
* `update_keeps_upstream`: proof of `UpdateKeepsUpstream`.
* `configured_update_keeps_upstream`: proof of `ConfiguredUpdateKeepsUpstream`.
* `configured_maps_native`: proof of `ConfiguredMapsNative`.
* `configured_languages_native`: proof of `ConfiguredLanguagesNative`.
-/

namespace BinaryJoltQed.Piop.Memory.Read

open Interactive
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-- The first `bits % count` chunks each contribute one extra bit. -/
private lemma balancedWidths_sum (bits count : ℕ) (hCount : 0 < count) :
    (Layout.balancedWidths bits count).sum = bits := by
  have hExtra : (Finset.range count).filter (· < bits % count) = Finset.range (bits % count) := by
    ext i
    rw [Finset.mem_filter, Finset.mem_range, Finset.mem_range]
    exact and_iff_right_of_imp fun hi => hi.trans (Nat.mod_lt bits hCount)
  rw [Layout.balancedWidths, ← List.sum_toFinset _ List.nodup_range, List.toFinset_range,
    Finset.sum_add_distrib, Finset.sum_boole, hExtra]
  simp [Nat.div_add_mod]

/-- The admitted placement preserves the domains of the public rows. -/
theorem readDimensions_of_admission : ReadDimensionsOfAdmission := by
  intro registration logT statement header placement bitzPlan admitted hAdmission
  obtain ⟨_, checked, _, _, _, hHeader⟩ := Spec.admitHeader_checks hAdmission
  have hRam : admitted.base.logKRam = admitted.header.logKRam.toNat := by
    rw [hHeader]
    exact (Spec.admitBase_checks checked).1.2.2.1
  have hDimensions := admitted.placementValid.2.1.2.2
  exact ⟨hDimensions.1.trans hRam.symm, hDimensions.2⟩

/-- The record update keeps every upstream claim. -/
theorem update_keeps_upstream : UpdateKeepsUpstream :=
  fun _ _ _ _ _ => ⟨rfl, rfl⟩

/-- The record update for a port plan keeps every upstream claim. -/
theorem configured_update_keeps_upstream : ConfiguredUpdateKeepsUpstream := by
  intro _ _ plan _ memory record _
  cases plan with
  | nil => exact ⟨rfl, rfl, funext fun read => read.elim0⟩
  | cons => exact ⟨rfl, rfl, rfl⟩

/-- At the empty plan the record maps are the native ones. -/
theorem configured_maps_native : ConfiguredMapsNative :=
  fun _ _ _ _ => ⟨rfl, rfl⟩

section EmptyPlan

variable (config : ReadConfig) {oracle : OracleBundle} (hooks : PortHooks config oracle [])
  (bits : ReadBits config) (data : oracle.Data)

/-- With no writers the write sum vanishes at every cell and cycle. -/
private lemma portWrites_empty (k bit cycle) : portWrites config hooks data k bit cycle = 0 :=
  Fin.sum_univ_zero _

/-- The strict prefix of port writes contributes nothing to RAM. -/
private lemma portRamVal_empty :
    portRamVal config hooks bits data =
      Tables.ramVal config.widths (readFieldTable bits) config.pub := by
  funext k bit cycle
  simp only [portRamVal, portWrites_empty, mul_zero, Finset.sum_const_zero, add_zero]

/-- The empty plan leaves the final RAM table unchanged. -/
private lemma portRamFinal_empty :
    portRamFinal config hooks bits data =
      Tables.ramFinal config.widths (readFieldTable bits) config.pub := by
  funext k bit
  simp only [portRamFinal, portWrites_empty, Finset.sum_const_zero, add_zero]

/-- The remaining protection term is independent of the chosen RAM word. -/
private lemma combinedProtectionResidual_empty (p r₃ k) :
    combinedProtectionResidual config hooks bits data p r₃ k =
      twoPartValue p r₃ (protectedResidual config bits) := by
  unfold combinedProtectionResidual portWriteResidual
  simp only [twoPartValue, portWrites_empty, mul_zero, Finset.sum_const_zero, add_zero]

/-- Without accessors or folds, both sides of the folded read identity are zero. -/
private lemma foldedReadsHold_empty (p memory) :
    FoldedReadsHold config hooks bits data p memory := by
  intro draws _
  have hReads (k cycle) : (∑ accessor, hooks.readTable draws accessor data k cycle) = 0 :=
    Fin.sum_univ_zero _
  have hTarget : portTarget [] draws memory = 0 := Fin.sum_univ_zero _
  simp only [hReads, zero_mul, Finset.sum_const_zero, hTarget]

end EmptyPlan

/-- At the empty plan the configured languages are the native ones. -/
theorem configured_languages_native : ConfiguredLanguagesNative := by
  intro admitted
  let config := ReadConfig.native admitted
  let hooks := emptyHooks config (bitsOracle admitted)
  constructor
  · apply Set.ext
    rintro ⟨claims, bits⟩
    change ConfiguredInputHolds config id hooks claims _ bits ↔ InputHolds admitted claims bits
    have hRead : portRamRead config hooks bits bits =
        Tables.ramRead admitted.widths (fieldTable bits) admitted.pub := by
      funext bit cycle
      rw [portRamRead, portRamVal_empty]
      rfl
    have hOutput : portOutputResidual config hooks bits bits = outputResidual config bits := by
      funext p k
      rw [portOutputResidual, portRamFinal_empty]
      rfl
    constructor
    · intro h
      refine ⟨h.rs1, h.rs2, h.rdPre, ?_, ?_, ?_⟩
      · rw [← hRead]
        exact h.ramRead
      · simpa only [combinedProtectionResidual_empty, id_eq] using h.protectedWrites 0
      · rw [← hOutput]
        exact h.outputs
    · intro h
      refine ⟨⟨h.rs1, h.rs2, h.rdPre, ?_, ?_,
        foldedReadsHold_empty config hooks bits bits claims.p _⟩, ?_, ?_⟩
      · rw [id_eq, hRead]
        exact h.ramRead
      · intro draws accessor
        exact accessor.elim0
      · intro k
        rw [combinedProtectionResidual_empty]
        exact h.protectedWrites
      · rw [id_eq, hOutput]
        exact h.outputs
  · apply Set.ext
    rintro ⟨statement, bits⟩
    change statement.values = portTrueValues config hooks bits bits statement.p statement.γp
      statement.aRam statement.r₄ ↔ statement.values =
        trueValues config bits statement.p statement.γp statement.aRam statement.r₄
    have hProtected : portProtectedRamVal config hooks bits bits statement.γp =
        Tables.protectedRamVal config.widths (readFieldTable bits) config.pub config.protectedWords
          statement.γp := by
      funext k bit cycle
      rw [portProtectedRamVal, portRamVal_empty]
      rfl
    rw [portTrueValues, hProtected, portRamFinal_empty]
    rfl

end BinaryJoltQed.Piop.Memory.Read
