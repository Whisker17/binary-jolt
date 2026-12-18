import BinaryJoltQed.Run.Complete.Decode
import BinaryJoltQed.Run.Complete.Step
import BinaryJoltQed.Run.Sound.Cycle

/-!
# Completeness: the honest table cycle by cycle, and `ExtractHonest`

Under `HonestPremises`, every step `n` of the run has an honest witness (`HonestStep`) whose
committed row is the honest table `honestTable` at cycle `n` (`honestCycle_row`). There
`laneRow` reads the row of the fetched instruction (`laneRow_of_row`) and `laneParts` the
witness's source parts (`honestTable_cycle`), and `NextPC` is the PC after the step
(`nextPc_honest`). The extractor's update with its base words `stateBase` is the honest update
wherever the obligations hold (`Sound.postTotal_eq`), so each extracted cycle is the step of
the run (`cycleState_honest`), and `extractHonest` proves `ExtractHonest`.
-/

namespace BinaryJoltQed.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode (BytecodeRow BaseWords SourceParts stores)
open BinaryJoltQed.Protocol (laneRow laneParts StoresRow)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

variable {K : ℕ}

/-! ## Reading the honest table -/

/-- The Boolean reading of the honest field table is the honest Boolean table. -/
theorem boolOf_honestBits (F : Type*) [Field F] [DecidableEq F] {logT : ℕ} (widths : ChunkWidths)
    (pcBase : Word) (prog : Program) (w : Window (2 ^ logKRam widths))
    (σ₀ : State (2 ^ logKRam widths)) :
    boolOf (honestBits F (logT := logT) widths pcBase prog w σ₀) =
      honestTable widths pcBase prog w σ₀ (2 ^ logT) := by
  funext j c
  unfold boolOf honestBits Protocol.Tables.ofBool
  cases honestTable widths pcBase prog w σ₀ (2 ^ logT) j c <;> simp

/-- Entry `(j, c)` of the honest table is column `c` of `honestRow` at cycle `j`. -/
theorem honestTable_apply (widths : ChunkWidths) (pcBase : Word) (prog : Program)
    (w : Window (2 ^ logKRam widths)) (σ₀ : State (2 ^ logKRam widths)) (T : ℕ) (j : Fin T)
    (c : Fin 256) :
    honestTable widths pcBase prog w σ₀ T j c = honestRow widths pcBase prog w σ₀ j.val c := by
  have read {n : ℕ} {α : Type} (f : Fin n → α) (i : Fin n) (fallback : α) :
      (Array.ofFn f).getD i.val fallback = f i := by
    simp [Array.getD, i.isLt]
  simp only [honestTable, honestRows, readRows, read]

/-! ## Rows and PCs -/

/-- When the PC range fits, row `k` is $(\mathrm{pc}_k-\mathrm{pc}_{\rm base})/4$. -/
theorem pc_row {a b : ℕ} {pub : PublicRows a b} (hpc : pub.PcRangeFits) (k : Fin (2 ^ b)) :
    (pub.pc k - pub.pcBase).toNat / 4 = k.val := by
  have h₂ := hpc.fits
  have hk := k.isLt
  have h₃ : 4 * k.val < 2 ^ 64 := by omega
  simp only [PublicRows.pc, add_sub_cancel_left, BitVec.toNat_ofNat, Nat.mod_eq_of_lt h₃]
  omega

/-- The PC field of the row of an instruction is its PC. -/
theorem rowOf_pc (lowestAddress pc : Word) (i : Instr) : (rowOf lowestAddress pc i).pc = pc := by
  obtain ⟨imm, v, rs1, rs2, rd, e⟩ := Protocol.rowOf_eq_sourceRow lowestAddress pc i
  rw [e]
  unfold sourceRow
  split <;> rfl

/-! ## One honest cycle -/

section Cycle

variable {logT : ℕ} {widths : ChunkWidths}
  {pub : PublicRows (logKRam widths) (logKBytecode widths)} {prog : Program}
  {w : Window (2 ^ logKRam widths)} {panic : Bool} {σf : State (2 ^ logKRam widths)}

/-- The honest Boolean table of the run in `HonestPremises`. -/
abbrev honestTableOf (widths : ChunkWidths) (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (prog : Program) (w : Window (2 ^ logKRam widths)) (logT : ℕ) :
    Fin (2 ^ logT) → Fin 256 → Bool :=
  honestTable widths pub.pcBase prog w (initialState pub) (2 ^ logT)

/-- **The committed row of one honest cycle.** At a cycle `n` below $2^{\mathit{logT}}$ whose state
`σ` steps to `σ'` fetching `i`, there is an honest witness of the step (`HonestStep`), and the
honest table at `n` is its committed row at the bytecode row `k` that stores the row of `i`. -/
theorem honestCycle_row (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    {n : ℕ} (hn : n < 2 ^ logT) {σ σ' : State (2 ^ logKRam widths)} {i : Instr}
    (hrun : run prog w n (initialState pub) = some σ) (hs : step prog w σ = some σ')
    (hf : prog σ.pc = some i) :
    ∃ (k : Fin (2 ^ logKBytecode widths)) (base : BaseWords) (parts : SourceParts),
      HonestStep prog w σ σ' (rowOf w.lowestAddress σ.pc i) base parts ∧ pub.pc k = σ.pc ∧
        StoresRow pub k (rowOf w.lowestAddress σ.pc i) ∧
        honestTableOf widths pub prog w logT ⟨n, hn⟩ = committedRow widths k.val parts := by
  obtain ⟨base, parts, hc, hstep⟩ :=
    honestCycle_spec prog w hP.requiresAlignment (Nat.two_pow_pos _) σ σ' i hf (hP.admits.inM_eq_false hf) hs
  obtain ⟨k, hpk, hst⟩ := hP.rows σ.pc i hf
  refine ⟨k, base, parts, hstep, hpk, hst, ?_⟩
  funext c
  rw [honestTableOf, honestTable_apply]
  simp only [honestRow, hrun, hc, ← hpk, pc_row hP.pcRange]

/-- `laneRow` decodes a committed row at bytecode row `k` to the row that `k` stores. -/
theorem laneRow_of_row (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    {n : ℕ} (hn : n < 2 ^ logT) {k : Fin (2 ^ logKBytecode widths)} {parts : SourceParts}
    {pc : Word} {i : Instr}
    (hrow : honestTableOf widths pub prog w logT ⟨n, hn⟩ = committedRow widths k.val parts)
    (hpk : pub.pc k = pc) (hst : StoresRow pub k (rowOf w.lowestAddress pc i)) :
    laneRow (honestTableOf widths pub prog w logT) widths pub ⟨n, hn⟩ =
      rowOf w.lowestAddress pc i := by
  have hidx : Protocol.Layout.bytecodeIndex widths (honestTableOf widths pub prog w logT ⟨n, hn⟩) =
      k.val := by
    rw [hrow]
    exact bytecodeIndex_committedRow widths hP.admissible k.val parts k.isLt
  have h : Protocol.Layout.bytecodeIndex widths (honestTableOf widths pub prog w logT ⟨n, hn⟩) <
      2 ^ logKBytecode widths := hidx ▸ k.isLt
  have hk : (⟨_, h⟩ : Fin (2 ^ logKBytecode widths)) = k := Fin.ext hidx
  have hot : ∀ c ∈ Protocol.Layout.bytecodeChunks widths,
      Protocol.Tables.OneHot (honestTableOf widths pub prog w logT ⟨n, hn⟩) c.1 c.2 := by
    intro c hc
    rw [hrow]
    exact committedRow_oneHot widths hP.admissible k.val parts c
      (by simp [Protocol.Layout.constraintChunks, hc])
  have hl := Protocol.laneRow_rowOf _ widths pub w.lowestAddress ⟨n, hn⟩ hot h i
    (by rw [hk, hpk]; exact hst)
  rw [hl, hk, hpk]

/-- **One honest cycle.** At a cycle `n` below $2^{\mathit{logT}}$ whose state `σ` steps to `σ'`
fetching `i`, there is an honest witness of the step (`HonestStep`) whose source parts `laneParts`
reads from the honest table at `n`, and `laneRow` reads the row of `i` there. -/
theorem honestTable_cycle (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    {n : ℕ} (hn : n < 2 ^ logT) {σ σ' : State (2 ^ logKRam widths)} {i : Instr}
    (hrun : run prog w n (initialState pub) = some σ) (hs : step prog w σ = some σ')
    (hf : prog σ.pc = some i) :
    ∃ base parts, HonestStep prog w σ σ' (rowOf w.lowestAddress σ.pc i) base parts ∧
      laneRow (honestTableOf widths pub prog w logT) widths pub ⟨n, hn⟩ =
        rowOf w.lowestAddress σ.pc i ∧
      laneParts (honestTableOf widths pub prog w logT) widths ⟨n, hn⟩ = parts := by
  obtain ⟨k, base, parts, hstep, hpk, hst, hrow⟩ := honestCycle_row hP hn hrun hs hf
  exact ⟨base, parts, hstep, laneRow_of_row hP hn hrow hpk hst,
    laneParts_committedRow widths hP.admissible _ _ _ _ hrow hstep.ob.ramIndex hstep.ob.pos⟩

/-- The PC that `laneRow` reads at a cycle `n` whose state `σ` steps: `σ`'s PC. -/
theorem laneRow_pc (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    {n : ℕ} (hn : n < 2 ^ logT) {σ σ' : State (2 ^ logKRam widths)}
    (hrun : run prog w n (initialState pub) = some σ) (hs : step prog w σ = some σ') :
    (laneRow (honestTableOf widths pub prog w logT) widths pub ⟨n, hn⟩).pc = σ.pc := by
  obtain ⟨-, i, hf, -⟩ := (step_eq_some_iff prog w σ σ').mp hs
  obtain ⟨-, -, -, hl, -⟩ := honestTable_cycle hP hn hrun hs hf
  rw [hl, rowOf_pc]

/-- **The honest `NextPC`.** At a cycle `n` below $2^{\mathit{logT}}$ whose state steps to `σ'`, the
table's `NextPC` is `σ'`'s PC: the PC read at cycle $n+1$, or the declared final PC at the last
cycle. -/
theorem nextPc_honest (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    {n : ℕ} (hn : n < 2 ^ logT) {σ' : State (2 ^ logKRam widths)}
    (hrun' : run prog w (n + 1) (initialState pub) = some σ') :
    Protocol.wordOf (fun i => Protocol.Tables.nextPC widths
      (Protocol.boolTable (honestTableOf widths pub prog w logT)) pub i ⟨n, hn⟩) = σ'.pc := by
  unfold Protocol.Tables.nextPC
  by_cases hn' : n + 1 < 2 ^ logT
  · simp only [hn', ↓reduceDIte]
    obtain ⟨σ'', hrun''⟩ := run_prefix prog w _ _ hP.runs (m := n + 1 + 1) (by omega)
    exact laneRow_pc hP hn' hrun' (run_step prog w _ _ _ hrun' hrun'')
  · simp only [hn', ↓reduceDIte]
    have he : n + 1 = 2 ^ logT := by omega
    rw [he, hP.runs, Option.some.injEq] at hrun'
    rw [Protocol.wordOf_wordBit, hP.final, hrun']

/-- **One extracted cycle.** At a cycle `n` below $2^{\mathit{logT}}$ whose state `σ` steps to `σ'`,
the extractor's `cycleState` on the honest table returns `σ'`. -/
theorem cycleState_honest (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    {n : ℕ} (hn : n < 2 ^ logT) {σ σ' : State (2 ^ logKRam widths)}
    (hrun : run prog w n (initialState pub) = some σ)
    (hrun' : run prog w (n + 1) (initialState pub) = some σ') :
    cycleState widths (honestTableOf widths pub prog w logT) pub ⟨n, hn⟩ σ = σ' := by
  have hs := run_step prog w _ _ _ hrun hrun'
  obtain ⟨-, i, hf, -⟩ := (step_eq_some_iff prog w σ σ').mp hs
  obtain ⟨base, parts, hstep, hl, hp⟩ := honestTable_cycle hP hn hrun hs hf
  have hnext : base.nextPc = σ'.pc := by
    rw [← hstep.post_eq, post_pc]
  unfold cycleState
  simp only
  rw [hl, hp, nextPc_honest hP hn hrun', ← hnext,
    Sound.postTotal_eq hstep.ob hstep.prevAddress hstep.prevFT2, hstep.post_eq]

/-- The extracted states of the honest table are the states of the run, at every cycle up to
$2^{\mathit{logT}}$. -/
theorem stateAt_honest (hP : HonestPremises (logT := logT) widths pub prog w panic σf) :
    ∀ n ≤ 2 ^ logT, run prog w n (initialState pub) =
      some (stateAt widths (honestTableOf widths pub prog w logT) pub n) := by
  intro n
  induction n with
  | zero => intro _; rfl
  | succ n ih =>
    intro hn
    have hlt : n < 2 ^ logT := by omega
    obtain ⟨σ', hrun'⟩ := run_prefix prog w _ _ hP.runs hn
    rw [hrun', stateAt]
    simp only [hlt, ↓reduceDIte]
    rw [cycleState_honest hP hlt (ih (by omega)) hrun']

end Cycle

/-- **`ExtractHonest`.** Under `HonestPremises`, the extractor applied to the honest table
returns the run's state at every cycle. -/
theorem extractHonest : ExtractHonest := by
  intro F _ _ _ logT widths pub prog w panic σ hP j
  unfold extract
  rw [boolOf_honestBits]
  exact stateAt_honest hP j.val (Nat.lt_succ_iff.mp j.isLt)

end BinaryJoltQed.Run
