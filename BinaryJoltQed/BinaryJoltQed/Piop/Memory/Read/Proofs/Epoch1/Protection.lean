import BinaryJoltQed.Piop.Memory.Read.Proofs.Epoch1.Records

/-!
# The epoch-1 protected-write reduction

The read batch checks the port writes against the protected words separately from the virtual
read. The protection term is $\gamma_p \sum_k \mathrm{eq}(q, k) C(k) \sum_j \mathrm{eq}(r_3, j)
\sum_P \widetilde{\mathrm{WA}}_P(k, p, j)$ with the writer address $q$ drawn after $p$ and $r_3$
(`portWriteResidual`). Its residual vanishes at every Boolean point exactly when no committed
port write touches a protected word, which is `PortsKeepProtected` of the writers' records.
`protection_bound` bounds the probability that a nonzero residual escapes the draw of
$(q, \gamma_p, f)$, so this reduction shares the protection draw with the virtual read but has
its own claim.

## Main results

* `portWriteResidual_recordHooks_eq_zero`: protected records give a zero residual.
* `portsKeepProtected_of_portWritesVanishAfter`: a residual that vanishes on Boolean points
  gives protected records.
-/

namespace BinaryJoltQed.Piop.Memory.Read.Epoch1

open Interactive
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open Ports.Epoch1 (CommittedRecord PortsKeepProtected)

variable {config : ReadConfig} {oracle : OracleBundle}

/-- **Protected records give a zero protection residual**: when the summed port write of the
writers' records is zero at every protected word, the port-write residual vanishes at every
word and every point $(p, r_3)$.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::port_output` -/
theorem portWriteResidual_recordHooks_eq_zero (two : ∀ x : F128, x + x = 0) (plan : ReadPlan)
    (reads : Fin (accessorCount plan.toPortPlan) → oracle.Data → FamilyReads)
    (writes : Fin (writerCount plan.toPortPlan) → oracle.Data → List CommittedRecord)
    (data : oracle.Data) (keep : PortsKeepProtected (IsProtected config) (allWrites writes data))
    (p : Fin 6 → F128) (r₃ : Fin config.logT → F128) (k : Fin (2 ^ config.logKRam)) :
    portWriteResidual config (recordHooks plan reads writes) data p r₃ k = 0 := by
  unfold portWriteResidual
  by_cases mask : (Tables.protectedMask config.protectedWords k : F128) = 0
  · exact mul_eq_zero_of_left mask _
  have zero (j : ℕ) := keep j k.val ⟨k.isLt, mask⟩
  simp [twoPartValue, portWrites_recordHooks two, zero, Straddle.wordBits, Straddle.boolF]

/-- **A vanishing protection residual gives protected records**: when the port-write residual
vanishes at every word and every Boolean point $(p, r_3)$, and every writer record names a cycle
of the trace, the summed port write of the writers' records is zero at every protected word.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::protect` -/
theorem portsKeepProtected_of_portWritesVanishAfter (two : ∀ x : F128, x + x = 0)
    (plan : ReadPlan)
    (reads : Fin (accessorCount plan.toPortPlan) → oracle.Data → FamilyReads)
    (writes : Fin (writerCount plan.toPortPlan) → oracle.Data → List CommittedRecord)
    (data : oracle.Data)
    (vanish : PortWritesVanishAfter config (recordHooks plan reads writes) data
      (Fin.elim0 : Fin 0 → F128) (Fin.elim0 : Fin 0 → F128))
    (cycles : ∀ record ∈ allWrites writes data, record.cycle < 2 ^ config.logT) :
    PortsKeepProtected (IsProtected config) (allWrites writes data) := by
  intro j k protectedWord
  obtain ⟨hk, mask⟩ := protectedWord
  by_cases hj : j < 2 ^ config.logT
  · have vertex {n : ℕ} (i : Fin (2 ^ n)) :
        ∃ b, prefixPoint (Fin.elim0 : Fin 0 → F128) b = (Protocol.bits i : Fin n → F128) := by
      refine ⟨fun z => if i.val.testBit z.val then 1 else 0, ?_⟩
      funext z
      cases h : i.val.testBit z.val <;> simp [prefixPoint, Protocol.bits, h]
    apply BitVec.eq_of_getLsbD_eq
    intro z hz
    obtain ⟨b, hb⟩ := vertex (n := 6) ⟨z, hz⟩
    obtain ⟨c, hc⟩ := vertex (n := config.logT) ⟨j, hj⟩
    have h := vanish ⟨k, hk⟩ b c
    rw [hb, hc, portWriteResidual] at h
    have bit := (mul_eq_zero.mp h).resolve_left mask
    simp only [twoPartValue, Protocol.eq_bits, ite_mul, mul_ite, zero_mul, mul_zero,
      one_mul, mul_one, Finset.sum_ite_eq, Finset.mem_univ, ite_true] at bit
    rw [portWrites_recordHooks two] at bit
    simpa [Straddle.wordBits, Straddle.boolF] using bit
  · have empty : ((allWrites writes data).filter fun record => record.cycle = j) = [] := by
      apply List.filter_eq_nil_iff.mpr
      intro record hmem
      simp [(lt_of_lt_of_le (cycles record hmem) (Nat.le_of_not_lt hj)).ne]
    rw [Ports.Epoch1.portWrite, empty]
    rfl

end BinaryJoltQed.Piop.Memory.Read.Epoch1
