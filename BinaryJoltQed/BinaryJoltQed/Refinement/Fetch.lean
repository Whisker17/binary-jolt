import BinaryJoltQed.Hart.Run
import BinaryJoltQed.Refinement.Relation

/-!
# Fetching a word in Sail

The state part of `Rv64i.Represents` names no instruction. `StateAgrees` is that part, and
`FetchesWord` says which word Sail fetches. The laws of an instruction set are stated over these two,
so they do not depend on `Rv64i.Instr`. `StateAgrees.fetchesWord` gives the fetched word from its four bytes in memory.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions
open BinaryJoltQed.Rv64i

noncomputable section

namespace BinaryJoltQed.Full

variable {K : ℕ}

/-- Sail's `fetch` at the PC `pc` returns the 32-bit word `bits` and changes no state. -/
def FetchesWord (s : SailState) (pc : Word) (bits : BitVec 32) : Prop :=
  s.regs.get? Register.PC = some pc ∧ fetch () s = .ok (.F_Base bits) s

/-- Sail fetches at most one word. -/
theorem FetchesWord.unique {s : SailState} {pc pc' : Word} {bits bits' : BitVec 32}
    (first : FetchesWord s pc bits) (second : FetchesWord s pc' bits') : bits = bits' := by
  have same := first.2.symm.trans second.2
  injection same with same
  injection same

/-- The state part of `Rv64i.Represents`, without its two code fields. -/
structure StateAgrees (w : Window K) (σ : State K) (s : SailState) : Prop where
  pc : s.regs.get? Register.PC = some σ.pc
  regs : ∀ r : Reg, r ≠ 0 → rX_bits (.Regidx r) s = .ok (σ.read r) s
  ram : ∀ k : Fin K, ∀ b < 8, s.mem.get? (w.lowestAddress.toNat + 8 * k.val + b) =
    some (((σ.ram k) >>> (8 * b)).setWidth 8)
  inv : Step.StepInvariant s
  misa : s.regs.get? Register.misa = some Decode.resetMisa
  htif : s.regs.get? Register.htif_tohost_base = some none
  pma : s.regs.get? Register.pma_regions = some WholeRun.platformPma
  window : WholeRun.ioRegion.base.toNat ≤ w.lowestAddress.toNat
  mprv : Assumptions.MstatusMprvZero s

/-- `Rv64i.Represents` is `StateAgrees` with the two conditions on the code. -/
theorem represents_iff_stateAgrees {prog : Rv64i.Program} {image : ℕ → Option (BitVec 8)}
    {w : Window K} {σ : State K} {s : SailState} :
    Rv64i.Represents prog image w σ s ↔
      StateAgrees w σ s ∧ (∀ pc i, prog pc = some i → CodeAt image pc i) ∧
        CodeIntact prog image s :=
  ⟨fun h => ⟨⟨h.pc, h.regs, h.ram, h.inv, h.misa, h.htif, h.pma, h.window, h.mprv⟩, h.code,
      h.intact⟩,
    fun ⟨h, code, intact⟩ => { h with code, intact }⟩

/-- Sail fetches the word whose four bytes lie at an aligned PC, if it is not a compressed
instruction. -/
theorem StateAgrees.fetchesWord {w : Window K} {σ : State K} {s : SailState}
    (agrees : StateAgrees w σ s) (aligned : σ.pc.toNat % 4 = 0) {b0 b1 b2 b3 : BitVec 8}
    (m0 : s.mem.get? σ.pc.toNat = some b0) (m1 : s.mem.get? (σ.pc.toNat + 1) = some b1)
    (m2 : s.mem.get? (σ.pc.toNat + 2) = some b2) (m3 : s.mem.get? (σ.pc.toNat + 3) = some b3)
    (base : (b1 ++ b0 : BitVec 16).extractLsb 1 0 = 0b11#2)
    (low : JoltISA.RAM_START_ADDRESS ≤ σ.pc.toNat) (high : σ.pc.toNat + 4 ≤ 2 ^ 64) :
    FetchesWord s σ.pc (b3 ++ b2 ++ (b1 ++ b0)) := by
  refine ⟨agrees.pc, ?_⟩
  have even : σ.pc.getLsbD 0 = false := by
    have : σ.pc.toNat % 2 = 0 := by omega
    simp [BitVec.getLsbD, Nat.testBit_zero, this]
  have lower := WholeRun.memParcel_eq_of_bytes s σ.pc.toNat b0 b1 m0 m1
  have upper := WholeRun.memParcel_eq_of_bytes s (σ.pc.toNat + 2) b2 b3 m2 m3
  have next : (σ.pc + 2#64).toNat = σ.pc.toNat + 2 := by
    apply BitVec.toNat_add_of_lt
    change σ.pc.toNat + 2 < 2 ^ 64
    omega
  have inRam (pc : Word) (above : JoltISA.RAM_START_ADDRESS ≤ pc.toNat)
      (below : pc.toNat + 2 ≤ 2 ^ 64) :=
    WholeRun.matching_platform_ram pc 2 above (by decide) (by decide) below
  have fetched := WholeRun.fetch_regions s agrees.inv σ.pc agrees.pc even WholeRun.platformPma
    WholeRun.ramRegion agrees.pma rfl rfl low (by omega) (inRam _ low (by omega)) agrees.htif
    (by
      intro b inside
      interval_cases b
      · exact ⟨b0, m0⟩
      · exact ⟨b1, m1⟩)
    (by
      intro _
      refine ⟨inRam _ (by rw [next]; omega) (by rw [next]; omega), high, ?_⟩
      intro b inside
      interval_cases b
      · exact ⟨b2, m2⟩
      · exact ⟨b3, m3⟩)
  simpa only [WholeRun.fetchedAt, lower, upper, base, ↓reduceIte] using fetched

end BinaryJoltQed.Full
