import BinaryJoltQed.Piop.Router.Slots.Proofs.Route.Core

/-!
# Reuse of the Shift, Compare and Branch routers

An RV64I row with the same selectors gives the same Shift, Compare and Branch contributions as
the configured row.
-/

namespace BinaryJoltQed.Piop.Router.Slots.Routing

open BinaryJoltQed.Bytecode BinaryJoltQed.Protocol BinaryJoltQed.Protocol.Routes
open BinaryJoltQed.Rv64i (StraddleRecord)
open Layout (ChunkWidths)
open Tables (LaneRouter PublicRows logKRam logKBytecode ofBool)

noncomputable section

/-- ADVICE has the same inactive shift, compare and branch selectors as NOOP. -/
private def representative (v : Variant) : Variant := if v = .ADVICE then .NOOP else v

/-- The representative is an RV64I variant with the three unchanged selectors. -/
private theorem representative_spec {cfg : Configuration} {v : Variant} (hv : v ∈ cfg.variants) :
    representative v ∈ Configuration.rv64i.variants ∧
    ((representative v).lineFor .rv64i).shift = (v.lineFor .rv64i).shift ∧
    ((representative v).lineFor .rv64i).rails = (v.lineFor .rv64i).rails ∧
    isBranch (representative v) = isBranch v := by
  obtain ⟨ha, hr, _⟩ := (cfg.mem_variants_iff v).mp hv
  by_cases h : v = .ADVICE
  · subst v
    exact ⟨by decide, rfl, rfl, rfl⟩
  · simp [representative, h, Configuration.mem_variants_iff, ha, hr]

/-- Only the two selectors that these three routers never read are replaced. -/
private def sharedRows {a b : ℕ} (pub : PublicRows a b) (v : Variant) : PublicRows a b :=
  { pub with
    variant := fun _ q => decide (q.val = Configuration.rv64i.variants.idxOf v)
    accessKind := fun _ k => decide (accessDigit v = some k.val) }

/-- The auxiliary RV64I row gives the same shift, compare, branch and store indicators. -/
private theorem shared_row {a b : ℕ} {pub : PublicRows a b} {k : Fin (2 ^ b)}
    {cfg : Configuration} (hap : cfg.ap = false) {row : BytecodeRow}
    (hs : Constraints.Run.StoresRow cfg pub k row) {v : Variant} (hv : row.variant = some v)
    (mem : v ∈ cfg.variants) :
    StoresRow (sharedRows pub (representative v)) k {row with variant := some (representative v)} := by
  obtain ⟨hm, shift, rails, branch⟩ := representative_spec mem
  obtain ⟨hr, hsh, hb, hst⟩ := common_line cfg hap v
  refine ⟨hs.valid, ?_, ?_, fun _ => rfl, ?_, ?_, ?_, hs.rs1_lt, hs.rs2_lt, hs.rd_lt,
    hs.rs1, hs.rs2, hs.rd, hs.imm, hs.pcImm⟩
  · have lt := List.idxOf_lt_length_of_mem hm
    refine ⟨⟨_, lt.trans_le (by decide : Configuration.rv64i.variants.length ≤ 2 ^ 6)⟩,
      representative v, ?_, rfl, fun q => ?_⟩
    · rw [variantAt_eq, List.getElem?_eq_getElem lt, List.getElem_idxOf]
    · simp [sharedRows, Fin.ext_iff]
  · intro s
    simp only [sharedRows, hs.shiftKind, hv, Option.bind_some, shiftDigit,
      Protocol.Configured.shiftDigit, shift, hsh]
  · intro s
    simp only [sharedRows, hs.keyKind, hv, Option.bind_some, keyDigit,
      Protocol.Configured.keyDigit, rails, hr]
  · simp only [sharedRows, hs.branch, hv, Option.any_some, branch]
    simp only [isBranch, Protocol.Configured.isBranch, hb]
  · simp only [sharedRows, hs.store, hv, Option.any_some, hst]
    by_cases h : v = .ADVICE
    · subst v; rfl
    · simp [representative, h, isStore_eq_protocolIsStore]

variable {T : ℕ} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T)
  (records : List StraddleRecord) (cfg : Configuration) (occupied : Bool)

/-- The three unchanged routers select the same forms as the RV64I builder. -/
theorem shared_columns (hap : cfg.ap = false) (low : BitVec 64) (c : Fin 448)
    {k : Fin (2 ^ logKBytecode widths)}
    (hf : ∀ f : Fin (2 ^ logKBytecode widths) → ZMod 2,
      Tables.fetch widths (boolTable B) f j = f k)
    {row : BytecodeRow} (hs : Constraints.Run.StoresRow cfg pub k row)
    (hot₀ : Tables.OneHot (B j) (Layout.posChunkStart 0) 3)
    (hot₁ : Tables.OneHot (B j) (Layout.posChunkStart 1) 3)
    {v : Variant} (hv : row.variant = some v) (mem : v ∈ cfg.variants) :
    contribution B widths pub j records cfg occupied low c .shift =
        bitAt 256 (shiftOutput .rv64i v (laneSources B widths pub j low)) c.val ∧
    contribution B widths pub j records cfg occupied low c .compare =
      (match (v.lineFor cfg).rails with
      | .compare kk _ => srcSum widths (boolTable B) pub .compare j
          (compareBlock ⟨widths, low.toNat⟩ kk (laneParts B widths j).pos.toNat) c.val
      | _ => 0) ∧
    contribution B widths pub j records cfg occupied low c .branch =
        bitAt 384 (branchOutput .rv64i v (laneSources B widths pub j low)) c.val := by
  have stored := shared_row hap hs hv mem
  obtain ⟨_, sh, rails, br⟩ := representative_spec mem
  let ctx : Context := ⟨widths, low.toNat⟩
  have base := unchanged B widths pub j records cfg occupied low c
  rw [base .shift (by decide) (by decide), base .compare (by decide) (by decide),
    base .branch (by decide) (by decide), (common_line cfg hap v).1]
  refine ⟨?_, ?_, ?_⟩
  · have he := toggleSum_shift B widths _ j hf stored hot₀ hot₁ ctx c.val (v := representative v) rfl
    rw [sh] at he
    exact Eq.trans he (shift_columns B widths pub j low v c.val)
  · have he := toggleSum_compare B widths _ j hf stored hot₀ hot₁ ctx c.val (v := representative v) rfl
    rw [rails] at he
    exact he
  · have he := toggleSum_branch B widths _ j hf stored ctx c.val (v := representative v) rfl
    rw [br] at he
    exact Eq.trans he (branch_columns B widths pub j low v c.val)

end

end BinaryJoltQed.Piop.Router.Slots.Routing
