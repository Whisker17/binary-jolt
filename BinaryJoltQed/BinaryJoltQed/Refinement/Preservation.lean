import BinaryJoltQed.Refinement.Relation

/-!
Preservation of the state relation by architectural writes, PC updates, and the
bookkeeping registers written by the Sail step prelude and postlude.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Rv64i

variable {K : Nat} {prog : Program} {w : Window K} {σ : State K} {s : SailState}

/-- The nonzero architectural integer registers. -/
def Gpr (r : Register) : Prop := Step.JoltWritable r ∧ r ≠ Register.nextPC

/-- Replace the state of a read-only result while retaining its value or error. -/
private def rebase {α : Type} (res : EStateM.Result (Error exception) SailState α)
    (t : SailState) : EStateM.Result (Error exception) SailState α :=
  match res with
  | .ok v _ => .ok v t
  | .error e _ => .error e t

/-- A computation reads only GPR entries and never changes the state. -/
private def GprRead {α : Type} (m : SailM α) : Prop :=
  ∀ s t, (∀ R, Gpr R → t.regs.get? R = s.regs.get? R) → m t = rebase (m s) t

private theorem GprRead.pure {α : Type} (a : α) : GprRead (pure a : SailM α) := by
  intro s t _
  rfl

/-- GPR reads compose without changing the intermediate state. -/
private theorem GprRead.bind {α β : Type} {m : SailM α} {f : α → SailM β}
    (hm : GprRead m) (hf : ∀ a, GprRead (f a)) : GprRead (m >>= f) := by
  intro s t hget
  change EStateM.bind m f t = rebase (EStateM.bind m f s) t
  have hs := hm s s (fun _ _ => rfl)
  have ht := hm s t hget
  cases he : m s with
  | ok a u =>
    simp only [he, rebase, EStateM.Result.ok.injEq, true_and] at hs
    subst u
    simp only [he, rebase] at ht
    simp only [EStateM.bind, ht, he]
    exact hf a s t hget
  | error e u =>
    simp only [he, rebase] at ht
    simp only [EStateM.bind, ht, he, rebase]

/-- A primitive GPR read depends only on that register's entry. -/
private theorem GprRead.readReg (R : Register) (hR : Gpr R) :
    GprRead (LeanRV64D.readReg R : SailM (RegisterType R)) := by
  intro s t hget
  cases hg : s.regs.get? R with
  | some v =>
    rw [readReg_eq_of_get? R s v hg,
      readReg_eq_of_get? R t v ((hget R hR).trans hg)]
    rfl
  | none =>
    rw [Step.readReg_eq_of_get?_none R s hg,
      Step.readReg_eq_of_get?_none R t ((hget R hR).trans hg)]
    rfl

/-- Sail integer-register reads depend only on GPR entries. -/
private theorem gprRead_rX (r : regidx) : GprRead (rX_bits r) := by
  cases r with
  | Regidx r =>
    unfold rX_bits rX
    refine GprRead.bind ?_ (fun v => GprRead.pure (regval_from_reg v))
    split
    · exact GprRead.pure _
    · exact GprRead.readReg Register.x1 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x2 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x3 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x4 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x5 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x6 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x7 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x8 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x9 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x10 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x11 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x12 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x13 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x14 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x15 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x16 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x17 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x18 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x19 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x20 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x21 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x22 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x23 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x24 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x25 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x26 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x27 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x28 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x29 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x30 ⟨True.intro, by decide⟩
    · exact GprRead.readReg Register.x31 ⟨True.intro, by decide⟩

private theorem read_transfer (r : regidx) (v : Word) (s t : SailState)
    (hget : ∀ R, Gpr R → t.regs.get? R = s.regs.get? R)
    (hread : rX_bits r s = .ok v s) : rX_bits r t = .ok v t := by
  have h := gprRead_rX r s t hget
  simpa only [hread, rebase] using h

/-- A write preserves register presence and every entry outside the integer-register file. -/
private theorem write_frame (rd : regidx) (v : Word) : Step.SailFrame Gpr (wX_bits rd v) := by
  cases rd with
  | Regidx rd =>
    simp only [wX_bits, wX, Decode.register_callback_pure, ite_self]
    split
    · exact Step.SailFrame.pure _
    · exact Step.SailFrame.writeReg (r := Register.x1) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x2) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x3) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x4) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x5) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x6) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x7) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x8) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x9) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x10) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x11) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x12) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x13) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x14) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x15) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x16) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x17) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x18) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x19) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x20) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x21) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x22) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x23) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x24) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x25) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x26) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x27) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x28) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x29) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x30) _ ⟨True.intro, by decide⟩
    · exact Step.SailFrame.writeReg (r := Register.x31) _ ⟨True.intro, by decide⟩

theorem write_get (s : SailState) (rd : Reg) (v : Word) (R : Register) (hR : ¬ Gpr R) :
    (stateAfterWrite s (.Regidx rd) v).regs.get? R = s.regs.get? R :=
  ((write_frame (.Regidx rd) v).run s () _ (wX_bits_stateAfterWrite _ _ _)).1 R hR

/-- Register writes leave the code bytes intact when they preserve the memory map. -/
private theorem CodeIntact.of_mem {image : Nat → Option (BitVec 8)} {t : SailState}
    (h : CodeIntact prog image s) (hm : t.mem = s.mem) : CodeIntact prog image t :=
  fun pc i hi b hb v hv => hm.symm ▸ h pc i hi b hb v hv

/-- MPRV = 0 depends only on Sail's `mstatus` entry: a state with the same `mstatus` entry
also has MPRV = 0. Every state change in the one-step refinement (the integer-register write
`Represents.write`, the PC write `Represents.setPC` and the bookkeeping writes
`Represents.setAux`) leaves `mstatus` untouched, and each of them carries `Represents.mprv`
over through this lemma. -/
theorem mstatusMprvZero_of_get? {t : SailState} (h : Assumptions.MstatusMprvZero s)
    (he : t.regs.get? Register.mstatus = s.regs.get? Register.mstatus) :
    Assumptions.MstatusMprvZero t := by
  obtain ⟨m, hm, hz⟩ := h.value
  exact ⟨m, he.trans hm, hz⟩

/-- The step's nextPC and counter writes are outside the integer-register file. -/
def Auxiliary (r : Register) : Prop :=
  r = Register.nextPC ∨ r = Register.minstret_increment ∨ r = Register.minstret

variable {image : Nat → Option (BitVec 8)}

/-- A bookkeeping write preserves the full machine-to-Sail relation. -/
theorem Represents.setAux (h : Represents prog image w σ s)
    (r : Register) (v : RegisterType r) (hr : Auxiliary r) :
    Represents prog image w σ (Step.setReg s r v) := by
  have hnot : ∀ R, Gpr R → r ≠ R := by
    intro R hR heq
    subst R
    rcases hr with rfl | rfl | rfl <;> simp [Gpr, Step.JoltWritable] at hR
  have hread := fun R hR => Step.setReg_get?_ne s v (hnot R hR)
  have hp : r ≠ Register.PC := by rcases hr with rfl | rfl | rfl <;> decide
  have hm : r ≠ Register.misa := by rcases hr with rfl | rfl | rfl <;> decide
  have hh : r ≠ Register.htif_tohost_base := by rcases hr with rfl | rfl | rfl <;> decide
  have ha : r ≠ Register.pma_regions := by rcases hr with rfl | rfl | rfl <;> decide
  have hs : r ≠ Register.mstatus := by rcases hr with rfl | rfl | rfl <;> decide
  exact
    { pc := by rw [Step.setReg_get?_ne s v hp]; exact h.pc
      regs := fun q hq => read_transfer _ _ s _ hread (h.regs q hq)
      ram := h.ram
      code := h.code
      intact := h.intact.of_mem rfl
      inv := h.inv.setReg r v (by rcases hr with rfl | rfl | rfl <;> simp [Step.invariantReg])
      misa := by rw [Step.setReg_get?_ne s v hm]; exact h.misa
      htif := by rw [Step.setReg_get?_ne s v hh]; exact h.htif
      pma := by rw [Step.setReg_get?_ne s v ha]; exact h.pma
      window := h.window
      mprv := mstatusMprvZero_of_get? h.mprv (Step.setReg_get?_ne s v hs) }

/-- Advancing the architectural PC advances the represented machine PC. -/
theorem Represents.setPC (h : Represents prog image w σ s) (pc : Word) :
    Represents prog image w { σ with pc := pc } (Step.setReg s Register.PC pc) := by
  have hread : ∀ R, Gpr R → (Step.setReg s Register.PC pc).regs.get? R = s.regs.get? R := by
    intro R hR
    apply Step.setReg_get?_ne
    intro heq
    subst R
    simp [Gpr, Step.JoltWritable] at hR
  exact
    { pc := Std.ExtDHashMap.get?_insert_self
      regs := fun q hq => read_transfer _ _ s _ hread (h.regs q hq)
      ram := h.ram
      code := h.code
      intact := h.intact.of_mem rfl
      inv := h.inv.setReg Register.PC pc (by simp [Step.invariantReg])
      misa := by rw [Step.setReg_get?_ne s (r := Register.PC) (r' := Register.misa) pc (by decide)]; exact h.misa
      htif := by rw [Step.setReg_get?_ne s (r := Register.PC) (r' := Register.htif_tohost_base) pc (by decide)]; exact h.htif
      pma := by rw [Step.setReg_get?_ne s (r := Register.PC) (r' := Register.pma_regions) pc (by decide)]; exact h.pma
      window := h.window
      mprv := mstatusMprvZero_of_get? h.mprv
        (Step.setReg_get?_ne s (r := Register.PC) (r' := Register.mstatus) pc (by decide)) }

/-- A Sail architectural write represents the machine's corresponding write, including x0. -/
theorem Represents.write (h : Represents prog image w σ s) (rd : Reg) (v : Word) :
    Represents prog image w (σ.write rd v) (stateAfterWrite s (.Regidx rd) v) := by
  obtain ⟨hk, hp⟩ := (write_frame (.Regidx rd) v).run s () _ (wX_bits_stateAfterWrite _ _ _)
  have hkeep : ∀ R, ¬ Gpr R →
      (stateAfterWrite s (.Regidx rd) v).regs.get? R = s.regs.get? R := hk
  exact
    { pc := by rw [hkeep Register.PC (by simp [Gpr, Step.JoltWritable])]; simpa using h.pc
      regs := by
        intro r hr
        have hr' : r ≠ 0#5 := by simpa using hr
        by_cases he : r = rd
        · subst r
          have hrd : regidx.Regidx rd ≠ regidx.Regidx 0 := by
            intro heq
            exact hr (regidx.Regidx.inj heq)
          simpa [read_write, hr, hr'] using rX_after_stateAfterWrite _ v s hrd
        · have hne : regidx.Regidx rd ≠ regidx.Regidx r := by
            intro heq
            exact he (regidx.Regidx.inj heq).symm
          simpa [read_write, hr, hr', he] using
            rX_bits_stateAfterWrite_of_ne (.Regidx rd) (.Regidx r) v (σ.read r) s hne (h.regs r hr)
      ram := by simpa only [write_ram, stateAfterWrite] using h.ram
      code := h.code
      intact := h.intact.of_mem rfl
      inv := h.inv.of_agree (fun R hR => hkeep R (by
        rcases hR with rfl | rfl | rfl | rfl | rfl | rfl <;> simp [Gpr, Step.JoltWritable]))
        (fun R => hp R (h.inv.present R))
      misa := by rw [hkeep Register.misa (by simp [Gpr, Step.JoltWritable])]; exact h.misa
      htif := by rw [hkeep Register.htif_tohost_base (by simp [Gpr, Step.JoltWritable])]; exact h.htif
      pma := by rw [hkeep Register.pma_regions (by simp [Gpr, Step.JoltWritable])]; exact h.pma
      window := h.window
      mprv := mstatusMprvZero_of_get? h.mprv
        (hkeep Register.mstatus (by simp [Gpr, Step.JoltWritable])) }

@[simp] theorem write_restore_pc (σ : State K) (rd : Reg) (v : Word) :
    { σ.write rd v with pc := σ.pc } = σ.write rd v := by
  rw [← write_pc σ rd v]

/-- The step prelude preserves the represented machine state. -/
theorem Represents.prelude (h : Represents prog image w σ s) (inc : Bool) :
    Represents prog image w σ (Step.preludeState s inc σ.pc 4) :=
  (h.setAux Register.minstret_increment inc (Or.inr (Or.inl rfl))).setAux
    Register.nextPC (BitVec.addInt σ.pc 4) (Or.inl rfl)


end BinaryJoltQed.Rv64i
