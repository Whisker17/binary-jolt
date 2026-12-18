import BinaryJoltQed.Run.Bridge.Program
import BinaryJoltQed.Run.Sail.Offset
import BinaryJoltQed.Run.Sail.Lift

/-!
# Sail execution of the source program

Lower the source instruction at each PC with `rowOf`. The result must be the valid
public row at that PC, or absent when there is no valid row. At every PC the source lists,
`CodeAt` requires four image bytes in executable RAM with the uncompressed tag and the source instruction's
decode. These two checks retain instruction identity even when different instructions
lower to the same row, as FENCE and LUI x0,0 do in
`crates/binary-jolt-arith/src/bytecode/row.rs::from_source`.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

namespace BinaryJoltQed.Run.Sail

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Protocol (ConstraintEquations ExponentRange RowsEncoded StoresRow)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

/-- The packed-row identities recover the selectors that `storedRow` reads at a valid row. -/
private theorem stores_storedRow {a b : ℕ} {pub : PublicRows a b} {lowestAddress : Word}
    (encoded : RowsEncoded lowestAddress pub) (k : Fin (2 ^ b)) (hk : pub.valid k = true) :
    StoresRow pub k (storedRow pub k) := by
  obtain ⟨q, v, hq, hsel, hshift, haccess, hkey, hbranch, hstore, -⟩ := encoded.kinds k hk
  obtain ⟨r₁, r₂, rd, h₁, h₂, hd⟩ := encoded.registers k hk
  have hv : (storedRow pub k).variant = some v := by
    unfold storedRow
    rw [find?_eq_some_of_eq (List.mem_finRange q) (fun u => by simp [hsel]), Option.bind_some, hq]
  have reg {f : Fin (2 ^ 5) → Bool} {r : Fin (2 ^ 5)} (h : ∀ u, f u = decide (u = r)) :
      (indicatorName f).toNat = r.val := by
    unfold indicatorName
    rw [find?_eq_some_of_eq (p := f) (List.mem_finRange r) (fun u => by simp [h])]
    simp [Nat.mod_eq_of_lt (show r.val < 256 by omega)]
  have e₁ := reg h₁
  have e₂ := reg h₂
  have ed := reg hd
  refine ⟨hk, ⟨q, v, hq, hv, hsel⟩, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, rfl, rfl⟩
  · simpa only [hv, Option.bind_some] using hshift
  · simpa only [hv, Option.bind_some] using haccess
  · simpa only [hv, Option.bind_some] using hkey
  · simpa only [hv, Option.any_some] using hbranch
  · simpa only [hv, Option.any_some] using hstore
  · change (indicatorName _).toNat < 32
    rw [e₁]
    exact r₁.isLt
  · change (indicatorName _).toNat < 32
    rw [e₂]
    exact r₂.isLt
  · change (indicatorName _).toNat < 32
    rw [ed]
    exact rd.isLt
  · simpa [storedRow, e₁, Fin.ext_iff] using h₁
  · simpa [storedRow, e₂, Fin.ext_iff] using h₂
  · simpa [storedRow, ed, Fin.ext_iff] using hd

/-- For a source program without M instructions (`Program.Admits` at `false`, as Rust's lowering
requires under RV64I) with matching rows and code bytes, every prefix through the first halt runs
in Sail. The remaining assumptions concern the dimensions, packed rows,
constraint equations, RAM window, initial Sail state and stores.
`CodeIntact` checks Sail memory against the image, while `CodeAt` checks the image itself. -/
theorem sailExtractSound_of_source
    {F : Type} [Field F] [CharP F 2] [DecidableEq F] {logT : ℕ} {widths : ChunkWidths}
    {bits : Fin (2 ^ logT) → Fin 256 → F}
    {pub : PublicRows (logKRam widths) (logKBytecode widths)} {lowestAddress : Word}
    {panic : Bool} (src : Program) (image : ℕ → Option (BitVec 8)) (s₀ : SailState)
    (lower : ∀ pc, (src pc).map (rowOf lowestAddress pc) =
      ((rowIndex pub pc).filter pub.valid).map (storedRow pub))
    (code : ∀ pc i, src pc = some i → CodeAt image pc i) (admits : src.Admits false)
    (dims : ExponentRange logT widths) (encoded : RowsEncoded lowestAddress pub)
    (constraints : ∃ r₆ claimedRow,
      ConstraintEquations widths bits pub lowestAddress panic r₆ claimedRow)
    (haligned : lowestAddress.toNat % 8 = 0)
    (hfits : lowestAddress.toNat + 8 * 2 ^ logKRam widths ≤ 2 ^ 64)
    (pc₀ : s₀.regs.get? Register.PC = some pub.entry)
    (regs : ∀ r : Reg, r ≠ 0 → rX_bits (.Regidx r) s₀ = .ok 0 s₀)
    (ram : ∀ k : Fin (2 ^ logKRam widths), ∀ b < 8,
      s₀.mem.get? (lowestAddress.toNat + 8 * k.val + b) =
        some (((pub.initialRam k) >>> (8 * b)).setWidth 8))
    (intact : CodeIntact src image s₀) (inv : Step.StepInvariant s₀)
    (misa : s₀.regs.get? Register.misa = some Decode.resetMisa)
    (htif : s₀.regs.get? Register.htif_tohost_base = some none)
    (pma : s₀.regs.get? Register.pma_regions = some WholeRun.platformPma)
    (window : WholeRun.ioRegion.base.toNat ≤ lowestAddress.toNat)
    (mprv : Assumptions.MstatusMprvZero s₀)
    (stores : StoresRefine src image (windowOf _ lowestAddress haligned hfits) (initialState pub)) :
    let σ := extract widths bits pub
    let w := windowOf _ lowestAddress haligned hfits
    ∃ n : Fin (2 ^ logT + 1), (∀ m < n, ¬ Halted src (σ m)) ∧
      src (σ n).pc = some (haltInstr panic) ∧ OutputsMatch pub (σ n) ∧
      ∀ m ≤ n, ∃ s, WholeRun.sailRun m.val s₀ = .ok () s ∧ Represents src image w (σ m) s := by
  obtain ⟨r₆, claimedRow, eqs⟩ := constraints
  have lists : ListsProgram src lowestAddress pub := by
    intro k hk
    have h := lower (pub.pc k)
    rw [rowIndex_pc eqs.memoryBytecode.finalRow.1 k] at h
    rw [Option.filter_some_pos hk, Option.map_some] at h
    obtain ⟨i, hi, he⟩ := Option.map_eq_some_iff.mp h
    exact ⟨i, hi, by rw [he]; exact stores_storedRow encoded k hk⟩
  have aligned : src.Aligned := by
    intro pc i hi
    obtain ⟨_, _, _, _, _, _, _, _, _, dec, _⟩ := code pc i hi
    have he := evenOffset_of_sourceDecodes dec
    have h := (lower pc).symm
    rw [hi, Option.map_some] at h
    obtain ⟨k, hk, _⟩ := Option.map_eq_some_iff.mp h
    refine ⟨rowIndex_aligned (Option.eq_some_of_filter_eq_some hk), ?_⟩
    cases i <;> first | trivial | exact (Bool.not_eq_true' _).mp he
  refine sailExtractSound F logT widths bits pub lowestAddress panic src haligned hfits image s₀
    ⟨dims, encoded, aligned, admits, lists, ⟨r₆, claimedRow, eqs⟩⟩ ?_ stores
  exact ⟨pc₀, fun r hr => by simpa [extract, stateAt, initialState, State.read, hr] using regs r hr,
    ram, code, intact, inv, misa, htif, pma, window, mprv⟩

end BinaryJoltQed.Run.Sail
