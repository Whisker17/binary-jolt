import BinaryJoltQed.Run.Sound.Step

/-!
# Soundness of the extractor

The proofs of `ExtractSound` (`extract_sound`) and `RunOfTraceRuns` (`runOfTraceRuns`) from
`Run/Statements.lean`. Under `SoundPremises` (admitted exponents, the packed-row identities
`RowsEncoded`, an aligned program that holds every valid public row's instruction (`ListsProgram`),
and the constraint entries `ConstraintEquations` at some terminal point), and for a RAM window that
is aligned to 8 bytes and does not wrap, the extracted trace is a run of the program in the window
`windowOf` that ends at the selected halt with the public outputs (`TraceRuns`).
`extract_sound_final_pc` also gives equality to the declared final PC. Every trace that
satisfies `TraceRuns` composes into a `run`.

`stateAt` starts at `initialState pub`, which satisfies the invariant `Inv` at cycle zero
(`inv_zero`), and `cycle_step` carries the invariant across each cycle (`inv_stateAt`). The
invariant after the last cycle gives the halt, from the final row of `FinalRowHalts`
(`halts_stateAt`), and the outputs, from the final RAM (`outputs_stateAt`). `traceRuns_stateAt`
assembles `TraceRuns` over $\mathbb{F}_2$, and `extract_sound` transfers the premises from the
field with `boolPremises_of_sound`. `runOfTraceRuns` composes the steps of a trace into a `run`.
-/

open scoped BigOperators

namespace BinaryJoltQed.Run.Sound

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode (Variant)
open BinaryJoltQed.Protocol (boolTable wordOf haltVariant)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode wordBit)

/-! ## The halt row -/

/-- `withRdX0` produces `EBREAK` or `SUCCESS` only from itself. -/
theorem withRdX0_halt (v : Variant) :
    (withRdX0 v = .EBREAK → v = .EBREAK) ∧ (withRdX0 v = .SUCCESS → v = .SUCCESS) := by
  cases v <;> decide

/-- A source row of variant `EBREAK` or `SUCCESS` comes from that variant. -/
theorem variant_sourceRow {pc imm : Word} {v u : Variant} {rs1 rs2 rd : Reg}
    (hu : u = .EBREAK ∨ u = .SUCCESS) (h : (sourceRow pc imm v rs1 rs2 rd).variant = some u) :
    v = u := by
  have e : (sourceRow pc imm v rs1 rs2 rd).variant =
      some (if rd = 0 then withRdX0 v else v) := rfl
  rw [e, Option.some.injEq] at h
  split_ifs at h
  · rcases hu with rfl | rfl
    · exact (withRdX0_halt v).1 h
    · exact (withRdX0_halt v).2 h
  · exact h

/-- Only `EBREAK` and `jolt.success` lower to rows of variants `EBREAK` and `SUCCESS`. -/
theorem rowOf_halt {lowestAddress pc : Word} {i : Instr} {u : Variant}
    (hu : u = .EBREAK ∨ u = .SUCCESS) (h : (rowOf lowestAddress pc i).variant = some u) :
    (i = .ebreak ∧ u = .EBREAK) ∨ (i = .success ∧ u = .SUCCESS) := by
  cases i <;> (try cases ‹BranchOp›) <;> (try cases ‹LoadOp›) <;> (try cases ‹StoreOp›) <;>
    (try cases ‹ImmOp›) <;> (try cases ‹ShiftImmOp›) <;> (try cases ‹ShiftImmWOp›) <;>
    (try cases ‹RegOp›) <;> (try cases ‹RegWOp›)
  all_goals
    simp only [rowOf] at h
    have e := variant_sourceRow hu h
    rcases hu with rfl | rfl <;> first | (cases e; done) | simp

/-- Only `haltInstr panic` lowers to a row of variant `haltVariant panic`. -/
theorem eq_haltInstr_of_variant {lowestAddress pc : Word} {i : Instr} {panic : Bool}
    (h : (rowOf lowestAddress pc i).variant = some (haltVariant panic)) : i = haltInstr panic := by
  cases panic
  · rcases rowOf_halt (Or.inr rfl) h with ⟨-, e⟩ | ⟨hi, -⟩
    · cases e
    · exact hi
  · rcases rowOf_halt (Or.inl rfl) h with ⟨hi, -⟩ | ⟨-, e⟩
    · exact hi
    · cases e

/-! ## The extracted trace -/

section Trace

variable {T : ℕ} {widths : ChunkWidths} {B : Fin T → Fin 256 → Bool}
  {pub : PublicRows (logKRam widths) (logKBytecode widths)} {w : Window (2 ^ logKRam widths)}
  {panic : Bool} {prog : Program}

/-- The invariant holds at cycle zero on `initialState pub`. -/
theorem inv_zero (hp : BoolPremises widths B pub w.lowestAddress panic prog) :
    Inv widths B pub 0 (initialState pub) where
  pc := by
    unfold pcAt
    simp only [hp.pos, ↓reduceDIte]
    exact (wordOf_eq_of_bits hp.entry).symm
  regs r _ := by
    simp only [regAt_zero, wordOf_zero]
    unfold State.read
    split <;> rfl
  ram k := by
    simp only [ramAt_zero]
    exact (wordOf_eq_of_bits fun _ => rfl).symm

/-- One cycle of `stateAt`. -/
theorem stateAt_succ (j : Fin T) :
    stateAt widths B pub (j.val + 1) = cycleState widths B pub j (stateAt widths B pub j.val) := by
  simp only [stateAt, j.isLt, ↓reduceDIte]

/-- The invariant holds on `stateAt n` for every `n ≤ T`. -/
theorem inv_stateAt (hp : BoolPremises widths B pub w.lowestAddress panic prog) :
    ∀ n, n ≤ T → Inv widths B pub n (stateAt widths B pub n)
  | 0, _ => inv_zero hp
  | n + 1, hn => by
    have h : n < T := hn
    rw [show n = (⟨n, h⟩ : Fin T).val from rfl, stateAt_succ]
    exact (cycle_step hp ⟨n, h⟩ _ (inv_stateAt hp n h.le)).2

private theorem finalPc_stateAt (hp : BoolPremises widths B pub w.lowestAddress panic prog) :
    (stateAt widths B pub T).pc = pub.final := by
  rw [(inv_stateAt hp T le_rfl).pc]
  unfold pcAt
  simp only [lt_irrefl, ↓reduceDIte]

/-- After the last cycle the PC fetches the selected halt. -/
theorem halts_stateAt (hp : BoolPremises widths B pub w.lowestAddress panic prog) :
    prog (stateAt widths B pub T).pc = some (haltInstr panic) := by
  obtain ⟨hfits, f, hf, hvalid, ⟨q₀, hq₀, hv₀⟩, -⟩ := hp.final
  obtain ⟨i, hi, hs⟩ := hp.lists f hvalid
  obtain ⟨q, v, hqv, hrv, hsel⟩ := hs.variant
  have hq : q₀ = q := by simpa using (hsel q₀).symm.trans hq₀
  subst hq
  have hv : v = haltVariant panic := by
    have := hqv.symm.trans hv₀
    exact Option.some.inj this
  subst hv
  rw [PublicRows.pc_finalRow hfits hf] at hi hrv
  rw [finalPc_stateAt hp, hi, eq_haltInstr_of_variant hrv]

/-- After the last cycle the RAM agrees with the public outputs. -/
theorem outputs_stateAt (hp : BoolPremises widths B pub w.lowestAddress panic prog) :
    OutputsMatch pub (stateAt widths B pub T) := by
  intro k hk
  rw [(inv_stateAt hp T le_rfl).ram k]
  apply wordOf_eq_of_bits
  intro i
  rw [← ramFinal_eq_ramAt]
  exact hp.outputs k hk i

/-- **Soundness over $\mathbb{F}_2$.** Under `BoolPremises`, the states `stateAt` before each
cycle form a run-accepting trace. -/
theorem traceRuns_stateAt (hp : BoolPremises widths B pub w.lowestAddress panic prog) :
    TraceRuns prog w pub panic (fun j : Fin (T + 1) => stateAt widths B pub j.val) where
  initial := rfl
  steps j := by
    change step prog w (stateAt widths B pub j.val) = some (stateAt widths B pub (j.val + 1))
    rw [stateAt_succ]
    exact (cycle_step hp j _ (inv_stateAt hp j.val j.isLt.le)).1
  halts := halts_stateAt hp
  outputs := outputs_stateAt hp

end Trace

/-! ## The statements -/

/-- **Soundness of the extractor.** -/
theorem extract_sound : ExtractSound := by
  intro F _ _ _ logT widths bits pub lowestAddress panic prog haligned hfits hsound
  exact traceRuns_stateAt (w := windowOf _ lowestAddress haligned hfits)
    (boolPremises_of_sound hsound)

/-- The extracted trace is a run whose final PC equals the declared public final PC. -/
theorem extract_sound_final_pc {F : Type} [Field F] [CharP F 2] [DecidableEq F]
    {logT : ℕ} {widths : ChunkWidths} {bits : Fin (2 ^ logT) → Fin 256 → F}
    {pub : PublicRows (logKRam widths) (logKBytecode widths)} {lowestAddress : Word}
    {panic : Bool} {prog : Program} (haligned : lowestAddress.toNat % 8 = 0)
    (hfits : lowestAddress.toNat + 8 * 2 ^ logKRam widths ≤ 2 ^ 64)
    (hsound : SoundPremises widths bits pub lowestAddress panic prog) :
    TraceRuns prog (windowOf _ lowestAddress haligned hfits) pub panic (extract widths bits pub) ∧
      (extract widths bits pub (Fin.last (2 ^ logT))).pc = pub.final := by
  refine ⟨extract_sound F logT widths bits pub lowestAddress panic prog haligned hfits hsound, ?_⟩
  exact finalPc_stateAt (w := windowOf _ lowestAddress haligned hfits)
    (boolPremises_of_sound hsound)

/-- The steps of a trace from position `T - m` compose into a `run` of `m` steps to the end. -/
theorem run_suffix {a b T : ℕ} {prog : Program} {w : Window (2 ^ a)} {pub : PublicRows a b}
    {panic : Bool} {σ : Fin (T + 1) → State (2 ^ a)} (h : TraceRuns prog w pub panic σ) :
    ∀ m (hm : m ≤ T), run prog w m (σ ⟨T - m, by omega⟩) = some (σ (Fin.last T))
  | 0, _ => by simp [run, Fin.last]
  | m + 1, hm => by
    have hstep := h.steps ⟨T - (m + 1), by omega⟩
    have e₁ : (⟨T - (m + 1), by omega⟩ : Fin T).castSucc = ⟨T - (m + 1), by omega⟩ := rfl
    have e₂ : (⟨T - (m + 1), by omega⟩ : Fin T).succ = ⟨T - m, by omega⟩ :=
      Fin.ext (by simp; omega)
    rw [e₁, e₂] at hstep
    rw [run, hstep, Option.bind_eq_bind, Option.bind_some]
    exact run_suffix h m (by omega)

/-- **A run-accepting trace is a run.** -/
theorem runOfTraceRuns : RunOfTraceRuns := by
  intro a b T prog w pub panic σ h
  have := run_suffix h T le_rfl
  simpa using this

end BinaryJoltQed.Run.Sound
