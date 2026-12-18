import BinaryJoltQed.Run.Complete.Cycle

/-!
# Completeness: register and RAM history on the honest table

The register and RAM states of the tables (`Tables.regVal`, `Tables.ramVal`, `Tables.ramFinal`)
are XOR sums of earlier increments, the registers from zero and the RAM from the public initial
memory `PublicRows.initialRam`, which is the RAM of `initialState`. They are the histories
`Sound.regAt` and `Sound.ramAt` at the cycle's index. On the honest table they are the registers
and RAM of the run (`regAt_honest`, `ramAt_honest`, and on the tables `regVal_honest`,
`ramVal_honest` and `ramFinal_honest`), over every commutative ring of characteristic two. The
step of the induction is `read_post` and `ram_post`, the effect of the authenticated update
`post` on one register and one RAM word, from `Sound.post_read` and `Sound.post_ram`.

`laneBase_honest`: the base words that `Protocol.laneBase` reads from the honest table are the
honest base words of the step.
-/

namespace BinaryJoltQed.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode (BytecodeRow BaseWords SourceParts stores)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

/-! ## The update on one register and one RAM word -/

section Update

variable {K : ℕ}

/-- **One register after the update.** Register `r` after `post` is its value before, XOR the
increment when `r` is the destination of a non-store row. Destination `x0` needs the increment
to be zero there. -/
theorem read_post {prog : Program} {w : Window K} {σ : State K} {row : BytecodeRow}
    {base : BaseWords} {parts : SourceParts} (hob : Obligations prog w σ row base parts)
    (hx0 : stores row = false → row.rd.setWidth 5 = 0 → parts.inc = 0) (r : Reg) :
    (post σ row base parts hob.ramIndex).read r =
      σ.read r ^^^ (if r = row.rd.setWidth 5 ∧ stores row = false then parts.inc else 0) := by
  rw [Sound.post_read, hob.rdWrite, hob.rdPre]
  by_cases h0 : r = 0
  · subst h0
    simp only [↓reduceIte, read_zero]
    split_ifs with hc
    · rw [hx0 hc.2 hc.1.symm]; rfl
    · rfl
  · simp only [h0, ↓reduceIte]
    by_cases hr : r = row.rd.setWidth 5
    · subst hr
      cases stores row <;> simp
    · simp [hr]

/-- **One RAM word after the update.** RAM word `k` after `post` is its value before, XOR the
increment when `k` is the RAM index of a store row. -/
theorem ram_post {prog : Program} {w : Window K} {σ : State K} {row : BytecodeRow}
    {base : BaseWords} {parts : SourceParts} (hob : Obligations prog w σ row base parts)
    (k : Fin K) :
    (post σ row base parts hob.ramIndex).ram k =
      σ.ram k ^^^ (if k.val = parts.ramIndex.toNat ∧ stores row = true then parts.inc else 0) := by
  rw [Sound.post_ram]
  by_cases hk : k = ⟨parts.ramIndex.toNat, hob.ramIndex⟩
  · subst hk
    cases hs : stores row <;> simp [hob.ramRead]
  · have hk' : ¬ k.val = parts.ramIndex.toNat := fun e => hk (Fin.ext e)
    simp [hk, hk']

end Update

/-! ## Characteristic-two arithmetic -/

section CharTwo

variable {R : Type*} [CommRing R] [CharP R 2]

/-- In characteristic two, $1+[x]$ is $[\lnot x]$. -/
theorem one_add_ofBool (x : Bool) :
    (1 + Protocol.Tables.ofBool x : R) = Protocol.Tables.ofBool (!x) := by
  cases x <;> simp [Protocol.Tables.ofBool, CharTwo.add_self_eq_zero]

omit [CharP R 2] in
/-- Bit `b` of a selected word, as a ring element. -/
theorem ofBool_getLsbD_ite (p : Prop) [Decidable p] (x : Word) (b : Fin 64) :
    (Protocol.Tables.ofBool ((if p then x else 0).getLsbD b) : R) =
      (if p then 1 else 0) * Protocol.Tables.ofBool (x.getLsbD b) := by
  split <;> simp [Protocol.Tables.ofBool]

omit [CharP R 2] in
/-- An indicator-weighted sum picks out one term. -/
theorem sum_indicator {m : ℕ} (g : Fin m → R) (x : ℕ) (hx : x < m) :
    ∑ u : Fin m, (if u.val = x then (1 : R) else 0) * g u = g ⟨x, hx⟩ := by
  rw [Finset.sum_eq_single ⟨x, hx⟩]
  · simp
  · intro u _ hu
    have : u.val ≠ x := fun h => hu (Fin.ext h)
    simp [this]
  · simp

end CharTwo

/-! ## The histories of the honest run -/

section History

variable {logT : ℕ} {widths : ChunkWidths}
  {pub : PublicRows (logKRam widths) (logKBytecode widths)} {prog : Program}
  {w : Window (2 ^ logKRam widths)} {panic : Bool} {σf : State (2 ^ logKRam widths)}
  (R : Type*) [CommRing R] [CharP R 2]

/-- The register `r` of the tables, as a machine register. -/
abbrev regOf (r : Fin 32) : Reg := BitVec.ofNat 5 r.val

/-- The register name of a row field below 32, as a machine register. -/
theorem regOf_eq {x : BitVec 8} (hx : x.toNat < 32) (r : Fin 32) :
    (r.val = x.toNat) ↔ regOf r = x.setWidth 5 := by
  constructor
  · intro h
    apply BitVec.eq_of_toNat_eq
    simp [h]
    omega
  · intro h
    have := congrArg BitVec.toNat h
    simp at this
    omega

/-- The register increment of cycle `n` as the tables write it:
$\mathrm{RdWa}[r,n](1+\mathrm{Store}[n])\mathrm{Inc}[b,n]$ is bit `b` of the increment when
`r` is the destination of a non-store row. -/
theorem regStep_honest (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    {n : ℕ} {hn : n < 2 ^ logT} {σ σ' : State (2 ^ logKRam widths)} {i : Instr}
    {k : Fin (2 ^ logKBytecode widths)} {base : BaseWords} {parts : SourceParts}
    (h : CycleFacts widths pub prog w logT n hn σ σ' i k base parts) (r : Fin 32) (b : Fin 64) :
    Protocol.Tables.rdWa widths
      (honestBits R (logT := logT) widths pub.pcBase prog w (initialState pub)) pub r ⟨n, hn⟩ *
        (1 + Protocol.Tables.store widths
          (honestBits R (logT := logT) widths pub.pcBase prog w (initialState pub)) pub
          ⟨n, hn⟩) *
        Protocol.Tables.incTable
          (honestBits R (logT := logT) widths pub.pcBase prog w (initialState pub)) b ⟨n, hn⟩ =
      Protocol.Tables.ofBool ((if regOf r = (rowOf w.lowestAddress σ.pc i).rd.setWidth 5 ∧
        stores (rowOf w.lowestAddress σ.pc i) = false then parts.inc else 0).getLsbD b) := by
  rw [h.rdWa_eq R hP, h.store_eq R hP, h.inc_eq R, one_add_ofBool, ofBool_getLsbD_ite]
  have hrd := h.storesRow.rd_lt
  by_cases hr : r.val = (rowOf w.lowestAddress σ.pc i).rd.toNat
  · have hr' := (regOf_eq hrd r).mp hr
    cases hs : stores (rowOf w.lowestAddress σ.pc i) <;> simp [hr, hr', Protocol.Tables.ofBool]
  · have hr' : ¬ regOf r = (rowOf w.lowestAddress σ.pc i).rd.setWidth 5 := fun e =>
      hr ((regOf_eq hrd r).mpr e)
    simp only [show ¬ (regOf r = (rowOf w.lowestAddress σ.pc i).rd.setWidth 5 ∧
      stores (rowOf w.lowestAddress σ.pc i) = false) from fun hc => hr' hc.1, ↓reduceIte]
    simp [hr]

/-- **Register history.** The register history `Sound.regAt` of the honest table after `n`
cycles is register `r` of the run after `n` cycles. -/
theorem regAt_honest (hP : HonestPremises (logT := logT) widths pub prog w panic σf) (r : Fin 32)
    (b : Fin 64) :
    ∀ n ≤ 2 ^ logT, ∀ σ, run prog w n (initialState pub) = some σ →
      Sound.regAt widths
        (honestBits R (logT := logT) widths pub.pcBase prog w (initialState pub)) pub r b n =
        Protocol.Tables.ofBool ((σ.read (regOf r)).getLsbD b) := by
  intro n
  induction n with
  | zero =>
    intro _ σ hσ
    simp only [run, Option.some.injEq] at hσ
    subst hσ
    rw [Sound.regAt_zero]
    simp [State.read, initialState, Protocol.Tables.ofBool]
  | succ n ih =>
    intro hn σ'' hσ''
    have hlt : n < 2 ^ logT := by omega
    obtain ⟨σ, σ', i, k, base, parts, h⟩ := cycleFacts hP hlt
    rw [h.after, Option.some.injEq] at hσ''
    subst hσ''
    rw [Sound.regAt_succ _ _ _ _ _ _ hlt, ih (by omega) σ h.before, regStep_honest R hP h,
      ← h.step.post_eq, read_post h.step.ob h.step.inc_x0, BitVec.getLsbD_xor,
      Protocol.Tables.ofBool_xor]

/-- **Register history on the tables.** `Tables.regVal` on the honest table is the run's
register at that cycle. -/
theorem regVal_honest (hP : HonestPremises (logT := logT) widths pub prog w panic σf) (r : Fin 32)
    (b : Fin 64) (j : Fin (2 ^ logT)) {σ : State (2 ^ logKRam widths)}
    (hσ : run prog w j.val (initialState pub) = some σ) :
    Protocol.Tables.regVal widths
      (honestBits R (logT := logT) widths pub.pcBase prog w (initialState pub)) pub r b j =
      Protocol.Tables.ofBool ((σ.read (regOf r)).getLsbD b) := by
  rw [Sound.regVal_eq_regAt, regAt_honest R hP r b j.val (by omega) σ hσ]

/-- **RAM history.** The RAM history `Sound.ramAt` of the honest table after `n` cycles is RAM
word `k` of the run after `n` cycles. -/
theorem ramAt_honest (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    (k : Fin (2 ^ logKRam widths)) (b : Fin 64) :
    ∀ n ≤ 2 ^ logT, ∀ σ, run prog w n (initialState pub) = some σ →
      Sound.ramAt widths
        (honestBits R (logT := logT) widths pub.pcBase prog w (initialState pub)) pub k b n =
          Protocol.Tables.ofBool ((σ.ram k).getLsbD b) := by
  intro n
  induction n with
  | zero =>
    intro _ σ hσ
    simp only [run, Option.some.injEq] at hσ
    subst hσ
    rw [Sound.ramAt_zero]
    simp [initialState, Protocol.Tables.initialRam, Protocol.Tables.wordBit]
  | succ n ih =>
    intro hn σ'' hσ''
    have hlt : n < 2 ^ logT := by omega
    obtain ⟨σ, σ', i, k', base, parts, h⟩ := cycleFacts hP hlt
    rw [h.after, Option.some.injEq] at hσ''
    subst hσ''
    rw [Sound.ramAt_succ _ _ _ _ _ _ hlt, ih (by omega) σ h.before, h.ramRa_eq R hP,
      h.store_eq R hP, h.inc_eq R, ← h.step.post_eq, ram_post h.step.ob, BitVec.getLsbD_xor,
      Protocol.Tables.ofBool_xor, ofBool_getLsbD_ite]
    congr 1
    by_cases hk : k.val = parts.ramIndex.toNat <;>
      cases hs : stores (rowOf w.lowestAddress σ.pc i) <;> simp [hk, Protocol.Tables.ofBool]

/-- **RAM history on the tables.** `Tables.ramVal` on the honest table is the run's RAM at that
cycle. -/
theorem ramVal_honest (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    (k : Fin (2 ^ logKRam widths)) (b : Fin 64) (j : Fin (2 ^ logT))
    {σ : State (2 ^ logKRam widths)} (hσ : run prog w j.val (initialState pub) = some σ) :
    Protocol.Tables.ramVal widths
      (honestBits R (logT := logT) widths pub.pcBase prog w (initialState pub)) pub k b j =
      Protocol.Tables.ofBool ((σ.ram k).getLsbD b) := by
  rw [Sound.ramVal_eq_ramAt, ramAt_honest R hP k b j.val (by omega) σ hσ]

/-- **Final RAM.** `Tables.ramFinal` on the honest table is the RAM of the final state. -/
theorem ramFinal_honest (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    (k : Fin (2 ^ logKRam widths)) (b : Fin 64) :
    Protocol.Tables.ramFinal widths
      (honestBits R (logT := logT) widths pub.pcBase prog w (initialState pub)) pub k b =
      Protocol.Tables.ofBool ((σf.ram k).getLsbD b) := by
  rw [Sound.ramFinal_eq_ramAt, ramAt_honest R hP k b (2 ^ logT) le_rfl σf hP.runs]

/-! ## The base words of the honest table -/

/-- A register read through a fetched one-hot indicator on the honest table: the run's value of
the named register. -/
theorem regRead_honest (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    {n : ℕ} {hn : n < 2 ^ logT} {σ σ' : State (2 ^ logKRam widths)} {i : Instr}
    {k : Fin (2 ^ logKBytecode widths)} {base : BaseWords} {parts : SourceParts}
    (h : CycleFacts widths pub prog w logT n hn σ σ' i k base parts) (x : BitVec 8)
    (hx : x.toNat < 32) (b : Fin 64) :
    ∑ u : Fin 32, (if u.val = x.toNat then (1 : R) else 0) *
        Protocol.Tables.regVal widths
          (honestBits R (logT := logT) widths pub.pcBase prog w (initialState pub)) pub u b
          ⟨n, hn⟩ =
      Protocol.Tables.ofBool ((σ.read (x.setWidth 5)).getLsbD b) := by
  rw [sum_indicator _ _ hx, regVal_honest R hP _ b _ h.before, (regOf_eq hx _).mp rfl]

/-- **The honest base words.** At every cycle of the honest run, the base words that
`Protocol.laneBase` reads from the honest table are the honest base words of the step. -/
theorem laneBase_honest (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    {n : ℕ} {hn : n < 2 ^ logT} {σ σ' : State (2 ^ logKRam widths)} {i : Instr}
    {k : Fin (2 ^ logKBytecode widths)} {base : BaseWords} {parts : SourceParts}
    (h : CycleFacts widths pub prog w logT n hn σ σ' i k base parts) :
    Protocol.laneBase (honestTableOf widths pub prog w logT) widths pub ⟨n, hn⟩ = base := by
  have hob := h.step.ob
  have hs := h.storesRow
  have hrs1 : Protocol.wordOf (fun b => Protocol.Tables.rs1 widths
      (Protocol.boolTable (honestTableOf widths pub prog w logT)) pub b ⟨n, hn⟩) =
      base.rs1Value := by
    rw [hob.rs1]
    refine Sound.wordOf_eq_of_bits fun b => ?_
    unfold Protocol.Tables.wordBit
    rw [boolTable_honest]
    unfold Protocol.Tables.rs1
    simp only [h.rs1Ra_eq (ZMod 2) hP]
    exact regRead_honest (ZMod 2) hP h _ hs.rs1_lt b
  have hrs2 : Protocol.wordOf (fun b => Protocol.Tables.rs2 widths
      (Protocol.boolTable (honestTableOf widths pub prog w logT)) pub b ⟨n, hn⟩) =
      base.rs2Value := by
    rw [hob.rs2]
    refine Sound.wordOf_eq_of_bits fun b => ?_
    unfold Protocol.Tables.wordBit
    rw [boolTable_honest]
    unfold Protocol.Tables.rs2
    simp only [h.rs2Ra_eq (ZMod 2) hP]
    exact regRead_honest (ZMod 2) hP h _ hs.rs2_lt b
  have hpre : ∀ b, Protocol.Tables.rdPre widths
      (Protocol.boolTable (honestTableOf widths pub prog w logT)) pub b ⟨n, hn⟩ =
      Protocol.Tables.ofBool ((base.rdPreValue).getLsbD b) := by
    intro b
    rw [hob.rdPre]
    rw [boolTable_honest]
    unfold Protocol.Tables.rdPre
    simp only [h.rdWa_eq (ZMod 2) hP]
    exact regRead_honest (ZMod 2) hP h _ hs.rd_lt b
  have hwrite : Protocol.wordOf (fun b => Protocol.Tables.rdPre widths
      (Protocol.boolTable (honestTableOf widths pub prog w logT)) pub b ⟨n, hn⟩ +
      (1 + Protocol.Tables.store widths
        (Protocol.boolTable (honestTableOf widths pub prog w logT)) pub ⟨n, hn⟩) *
      Protocol.Tables.incTable (Protocol.boolTable (honestTableOf widths pub prog w logT)) b
        ⟨n, hn⟩) = base.rdWriteValue := by
    rw [hob.rdWrite]
    refine Sound.wordOf_eq_of_bits fun b => ?_
    unfold Protocol.Tables.wordBit
    rw [hpre b, boolTable_honest]
    rw [h.store_eq (ZMod 2) hP, h.inc_eq (ZMod 2), one_add_ofBool, BitVec.getLsbD_xor,
      Protocol.Tables.ofBool_xor]
    cases stores (rowOf w.lowestAddress σ.pc i) <;> simp [Protocol.Tables.ofBool]
  have hram : Protocol.wordOf (fun b => Protocol.Tables.ramRead widths
      (Protocol.boolTable (honestTableOf widths pub prog w logT)) pub b ⟨n, hn⟩) =
      base.ramReadValue := by
    rw [hob.ramRead]
    refine Sound.wordOf_eq_of_bits fun b => ?_
    unfold Protocol.Tables.wordBit
    rw [boolTable_honest]
    unfold Protocol.Tables.ramRead
    simp only [h.ramRa_eq (ZMod 2) hP]
    rw [sum_indicator _ _ hob.ramIndex, ramVal_honest (ZMod 2) hP _ b _ h.before]
  have hnext : base.nextPc = σ'.pc := by
    rw [← h.step.post_eq, post_pc]
  have hpre' : Protocol.wordOf (fun b => Protocol.Tables.rdPre widths
      (Protocol.boolTable (honestTableOf widths pub prog w logT)) pub b ⟨n, hn⟩) =
      base.rdPreValue := Sound.wordOf_eq_of_bits hpre
  unfold Protocol.laneBase
  dsimp only
  rw [hrs1, hrs2, hwrite, hpre', hram, nextPc_honest hP hn h.after, ← hnext]
  have ha := h.step.prevAddress
  have hf := h.step.prevFT2
  cases base
  simp only at ha hf
  subst ha hf
  rfl

end History

end BinaryJoltQed.Run
