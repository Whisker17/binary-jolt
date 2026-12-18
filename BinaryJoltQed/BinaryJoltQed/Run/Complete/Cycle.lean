import BinaryJoltQed.Run.Complete.Trace

/-!
# Completeness: the fetched and committed values of one honest cycle

`cycleFacts`: every cycle `n` below $2^{\mathit{logT}}$ of the run in `HonestPremises` has states
`σ` before and `σ'` after it, a fetched instruction `i`, a bytecode row `k` that stores the row of
`i`, and an honest witness (`CycleFacts`), and the honest table at `n` is the committed row of that
witness. Over every commutative ring of characteristic two, the 0/1 embedding of the honest
table then fetches row `k` (`CycleFacts.fetch_eq`), its register indicators are those of the
row's registers, `Store` is `Bytecode.stores` of the row, `Inc` is the witness's increment, and
`RamRa` selects the witness's RAM index.
-/

namespace BinaryJoltQed.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode (BytecodeRow BaseWords SourceParts stores)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

/-! ## The store predicate -/

/-- The public `Store` bit of a row that stores `row` is `Bytecode.stores row`. -/
theorem storesRow_store {a b : ℕ} {pub : PublicRows a b} {k : Fin (2 ^ b)} {row : BytecodeRow}
    (hs : Protocol.StoresRow pub k row) : pub.store k = stores row := by
  obtain ⟨q, v, hq, hv, -⟩ := hs.variant
  rw [hs.store, hv, Option.any_some, Protocol.stores_eq_isStore row v hv (List.mem_of_getElem? hq)]

/-! ## The facts of one honest cycle -/

variable {logT : ℕ} {widths : ChunkWidths}
  {pub : PublicRows (logKRam widths) (logKBytecode widths)} {prog : Program}
  {w : Window (2 ^ logKRam widths)} {panic : Bool} {σf : State (2 ^ logKRam widths)}

/-- The facts of cycle `n` of the honest run: the states `σ` and `σ'` before and after it, the
fetched instruction `i`, the bytecode row `k` that stores the row of `i`, and the honest witness
(`base`, `parts`) of the step, whose committed row is the honest table at `n`. -/
structure CycleFacts (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (prog : Program)
    (w : Window (2 ^ logKRam widths)) (logT n : ℕ) (hn : n < 2 ^ logT)
    (σ σ' : State (2 ^ logKRam widths)) (i : Instr) (k : Fin (2 ^ logKBytecode widths))
    (base : BaseWords) (parts : SourceParts) : Prop where
  /-- The state before cycle `n`. -/
  before : run prog w n (initialState pub) = some σ
  /-- The state after cycle `n`. -/
  after : run prog w (n + 1) (initialState pub) = some σ'
  /-- The fetched instruction. -/
  fetch : prog σ.pc = some i
  /-- The honest witness of the step. -/
  step : HonestStep prog w σ σ' (rowOf w.lowestAddress σ.pc i) base parts
  /-- Row `k` has the fetched PC. -/
  pc : pub.pc k = σ.pc
  /-- Row `k` stores the row of `i`. -/
  storesRow : Protocol.StoresRow pub k (rowOf w.lowestAddress σ.pc i)
  /-- The honest table at `n` is the committed row of the witness. -/
  row : honestTableOf widths pub prog w logT ⟨n, hn⟩ = committedRow widths k.val parts

/-- Every cycle below $2^{\mathit{logT}}$ of the run in `HonestPremises` has its `CycleFacts`. -/
theorem cycleFacts (hP : HonestPremises (logT := logT) widths pub prog w panic σf) {n : ℕ}
    (hn : n < 2 ^ logT) :
    ∃ σ σ' i k base parts, CycleFacts widths pub prog w logT n hn σ σ' i k base parts := by
  obtain ⟨σ', hrun'⟩ := run_prefix prog w _ _ hP.runs (m := n + 1) (by omega)
  obtain ⟨σ, hrun⟩ := run_prefix prog w _ _ hP.runs (m := n) (by omega)
  have hs := run_step prog w _ _ _ hrun hrun'
  obtain ⟨-, i, hf, -⟩ := (step_eq_some_iff prog w σ σ').mp hs
  obtain ⟨k, base, parts, hstep, hpk, hst, hrow⟩ := honestCycle_row hP hn hrun hs hf
  exact ⟨σ, σ', i, k, base, parts, hrun, hrun', hf, hstep, hpk, hst, hrow⟩

namespace CycleFacts

variable {n : ℕ} {hn : n < 2 ^ logT} {σ σ' : State (2 ^ logKRam widths)} {i : Instr}
  {k : Fin (2 ^ logKBytecode widths)} {base : BaseWords} {parts : SourceParts}

/-- Every chunk of the honest table at `n` is one-hot, in constraint order. -/
theorem oneHot (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    (h : CycleFacts widths pub prog w logT n hn σ σ' i k base parts) :
    ∀ c ∈ Protocol.Layout.constraintChunks widths,
      Protocol.Tables.OneHot (honestTableOf widths pub prog w logT ⟨n, hn⟩) c.1 c.2 := by
  rw [h.row]
  exact committedRow_oneHot widths hP.admissible k.val parts

/-- The bytecode chunks of the honest table at `n` are one-hot. -/
theorem oneHot_bytecode (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    (h : CycleFacts widths pub prog w logT n hn σ σ' i k base parts) :
    ∀ c ∈ Protocol.Layout.bytecodeChunks widths,
      Protocol.Tables.OneHot (honestTableOf widths pub prog w logT ⟨n, hn⟩) c.1 c.2 :=
  fun c hc => h.oneHot hP c (by simp [Protocol.Layout.constraintChunks, hc])

/-- The RAM chunks of the honest table at `n` are one-hot. -/
theorem oneHot_ram (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    (h : CycleFacts widths pub prog w logT n hn σ σ' i k base parts) :
    ∀ c ∈ Protocol.Layout.ramChunks widths,
      Protocol.Tables.OneHot (honestTableOf widths pub prog w logT ⟨n, hn⟩) c.1 c.2 :=
  fun c hc => h.oneHot hP c (by simp [Protocol.Layout.constraintChunks, hc])

/-- The bytecode index of the honest table at `n` is `k`. -/
theorem bytecodeIndex_eq (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    (h : CycleFacts widths pub prog w logT n hn σ σ' i k base parts) :
    Protocol.Layout.bytecodeIndex widths (honestTableOf widths pub prog w logT ⟨n, hn⟩) =
      k.val := by
  rw [h.row]
  exact bytecodeIndex_committedRow widths hP.admissible k.val parts k.isLt

/-- The RAM index of the honest table at `n` is the witness's RAM index. -/
theorem ramIndex_eq (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    (h : CycleFacts widths pub prog w logT n hn σ σ' i k base parts) :
    Protocol.Layout.ramIndex widths (honestTableOf widths pub prog w logT ⟨n, hn⟩) =
      parts.ramIndex.toNat := by
  rw [h.row]
  exact (encodes_committedRow_ram widths hP.admissible k.val parts).indexOf_eq
    (by rw [ramChunks_widths]; exact h.step.ob.ramIndex)

variable (R : Type*) [CommRing R] [CharP R 2]

omit [CharP R 2] in
/-- The honest table over `R` is the 0/1 embedding of `honestTableOf`. -/
theorem _root_.BinaryJoltQed.Run.honestBits_eq :
    honestBits R (logT := logT) widths pub.pcBase prog w (initialState pub) =
      fun j y => (Protocol.Tables.ofBool (honestTableOf widths pub prog w logT j y) : R) := rfl

/-- The honest table over `ZMod 2` as `boolTable` of `honestTableOf`. -/
theorem _root_.BinaryJoltQed.Run.boolTable_honest :
    Protocol.boolTable (honestTableOf widths pub prog w logT) =
      honestBits (ZMod 2) (logT := logT) widths pub.pcBase prog w (initialState pub) := rfl

/-- The honest table at `n` fetches row `k`. -/
theorem fetch_eq (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    (h : CycleFacts widths pub prog w logT n hn σ σ' i k base parts)
    (f : Fin (2 ^ logKBytecode widths) → R) :
    Protocol.Tables.fetch widths
      (honestBits R (logT := logT) widths pub.pcBase prog w (initialState pub)) f ⟨n, hn⟩ =
          f k := by
  rw [honestBits_eq]
  obtain ⟨hlt, hf⟩ := Protocol.bytecodeRowSelected_bytecodeIndex (R := R) widths
    (honestTableOf widths pub prog w logT) ⟨n, hn⟩ (h.oneHot_bytecode hP)
  rw [hf]
  congr 1
  exact Fin.ext (h.bytecodeIndex_eq hP)

/-- `Rs1Ra` at `n` is the indicator of the row's `rs1`. -/
theorem rs1Ra_eq (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    (h : CycleFacts widths pub prog w logT n hn σ σ' i k base parts) (u : Fin 32) :
    Protocol.Tables.rs1Ra widths
      (honestBits R (logT := logT) widths pub.pcBase prog w (initialState pub)) pub u ⟨n, hn⟩ =
      if u.val = (rowOf w.lowestAddress σ.pc i).rs1.toNat then 1 else 0 := by
  unfold Protocol.Tables.rs1Ra
  rw [h.fetch_eq R hP, h.storesRow.rs1 u]
  simp [Protocol.Tables.ofBool]

/-- `Rs2Ra` at `n` is the indicator of the row's `rs2`. -/
theorem rs2Ra_eq (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    (h : CycleFacts widths pub prog w logT n hn σ σ' i k base parts) (u : Fin 32) :
    Protocol.Tables.rs2Ra widths
      (honestBits R (logT := logT) widths pub.pcBase prog w (initialState pub)) pub u ⟨n, hn⟩ =
      if u.val = (rowOf w.lowestAddress σ.pc i).rs2.toNat then 1 else 0 := by
  unfold Protocol.Tables.rs2Ra
  rw [h.fetch_eq R hP, h.storesRow.rs2 u]
  simp [Protocol.Tables.ofBool]

/-- `RdWa` at `n` is the indicator of the row's `rd`. -/
theorem rdWa_eq (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    (h : CycleFacts widths pub prog w logT n hn σ σ' i k base parts) (u : Fin 32) :
    Protocol.Tables.rdWa widths
      (honestBits R (logT := logT) widths pub.pcBase prog w (initialState pub)) pub u ⟨n, hn⟩ =
      if u.val = (rowOf w.lowestAddress σ.pc i).rd.toNat then 1 else 0 := by
  unfold Protocol.Tables.rdWa
  rw [h.fetch_eq R hP, h.storesRow.rd u]
  simp [Protocol.Tables.ofBool]

/-- `Store` at `n` is `Bytecode.stores` of the row. -/
theorem store_eq (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    (h : CycleFacts widths pub prog w logT n hn σ σ' i k base parts) :
    Protocol.Tables.store widths
      (honestBits R (logT := logT) widths pub.pcBase prog w (initialState pub)) pub ⟨n, hn⟩ =
      Protocol.Tables.ofBool (stores (rowOf w.lowestAddress σ.pc i)) := by
  unfold Protocol.Tables.store
  rw [h.fetch_eq R hP, storesRow_store h.storesRow]

omit [CharP R 2] in
/-- `Inc` at `n` is the witness's increment. -/
theorem inc_eq (h : CycleFacts widths pub prog w logT n hn σ σ' i k base parts) (b : Fin 64) :
    Protocol.Tables.incTable
      (honestBits R (logT := logT) widths pub.pcBase prog w (initialState pub)) b ⟨n, hn⟩ =
      Protocol.Tables.ofBool (parts.inc.getLsbD b) := by
  rw [honestBits_eq]
  unfold Protocol.Tables.incTable
  rw [Protocol.Tables.column_ofBool, h.row, readColumn_committedRow_inc]

/-- `RamRa` at `n` selects the witness's RAM index. -/
theorem ramRa_eq (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    (h : CycleFacts widths pub prog w logT n hn σ σ' i k base parts)
    (k' : Fin (2 ^ logKRam widths)) :
    Protocol.Tables.ramRa widths
      (honestBits R (logT := logT) widths pub.pcBase prog w (initialState pub)) k' ⟨n, hn⟩ =
      if k'.val = parts.ramIndex.toNat then 1 else 0 := by
  rw [honestBits_eq, Protocol.Tables.ramRa_oneHot widths _ _ (h.oneHot_ram hP) k',
    h.ramIndex_eq hP]

end CycleFacts

end BinaryJoltQed.Run
