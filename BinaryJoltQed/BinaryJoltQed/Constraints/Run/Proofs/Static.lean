import BinaryJoltQed.Constraints.Run.Proofs.Router

/-!
# Shift, comparison and branch outputs

When the auxiliary port is disabled, the three static routers compute the output bits of
the selected instruction.
-/

namespace BinaryJoltQed.Constraints.Run.Routing

open BinaryJoltQed.Bytecode
open BinaryJoltQed.Rv64i (Word StraddleRecord)
open Protocol (boolTable laneParts posDigit posDigit_lt)
open Protocol.Layout (ChunkWidths)
open Protocol.Tables (PublicRows logKRam logKBytecode LaneRouter ofBool)
open Protocol.Routes hiding laneRoute

/-- Advice has the same shift, comparison and branch behavior as a no-op. -/
def representative (v : Variant) : Variant := if v = .ADVICE then .NOOP else v

/-- The three static selectors and the store flag are independent of the access catalogue. -/
theorem static_fields {cfg : Configuration} (ha : cfg.ap = false) (v : Variant) :
    (v.lineFor cfg).shift = ((representative v).lineFor .rv64i).shift ∧
    (v.lineFor cfg).rails = ((representative v).lineFor .rv64i).rails ∧
    (v.lineFor cfg).branch = ((representative v).lineFor .rv64i).branch ∧
    Protocol.Configured.isStore cfg v = Protocol.isStore (representative v) := by
  unfold Protocol.Configured.isStore
  rw [Variant.lineFor_eq_withFlags cfg, ha]
  cases cfg.zicclsm <;> cases v <;> exact ⟨rfl,rfl,rfl,rfl⟩

/-- Relabel just the two selectors ignored by the static routers. -/
def retag {a b : ℕ} (pub : PublicRows a b) (q : Fin (2 ^ 6)) (v : Variant) : PublicRows a b :=
  { pub with
    variant := fun _ i => decide (i = q)
    accessKind := fun _ s => decide (Protocol.accessDigit v = some s.val) }

/-- The unchanged selectors and source words extend to a stored RV64I row. -/
theorem static_row {cfg : Configuration} (ha : cfg.ap = false) {a b : ℕ} {pub : PublicRows a b}
    {k : Fin (2 ^ b)} {row : BytecodeRow} (hs : StoresRow cfg pub k row)
    {v : Variant} (hv : row.variant = some v) (mem : v ∈ cfg.variants) :
    ∃ q, Protocol.StoresRow (retag pub q (representative v)) k
      {row with variant := some (representative v)} := by
  have rv : representative v ∈ Configuration.rv64i.variants := by
    obtain ⟨h₁,h₂,-⟩ := (cfg.mem_variants_iff v).mp mem
    rw [Configuration.mem_variants_iff]
    unfold representative
    split
    · decide
    · rename_i neq; simp [h₁,h₂,neq]
  obtain ⟨idx,hi⟩ := List.mem_iff_getElem?.mp rv
  have bound := List.getElem?_eq_some_iff.mp hi
  have lt : idx < 2^6 := by
    obtain ⟨h,_⟩ := bound
    have := Configuration.rv64i.variants_length_le
    omega
  obtain ⟨shift,keys,branch,store⟩ := static_fields ha v
  refine ⟨⟨idx,lt⟩,hs.valid,⟨⟨idx,lt⟩, representative v,hi,rfl,fun _ => rfl⟩,?_,
    fun _ => rfl,?_,?_,?_,hs.rs1_lt,hs.rs2_lt,hs.rd_lt,hs.rs1,hs.rs2,hs.rd,hs.imm,hs.pcImm⟩
  · intro s
    simp only [retag, hs.shiftKind, hv, Option.bind_some, Protocol.shiftDigit,
      Protocol.Configured.shiftDigit, shift]
    rfl
  · intro s
    simp only [retag, hs.keyKind, hv, Option.bind_some, Protocol.keyDigit,
      Protocol.Configured.keyDigit, keys]
    rfl
  · simp only [retag, hs.branch, hv, Option.any_some, Protocol.isBranch,
      Protocol.Configured.isBranch, branch]
  · simp only [retag, hs.store, hv, Option.any_some, store]

variable {T : ℕ} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (records : List StraddleRecord) (pub : PublicRows (logKRam widths) (logKBytecode widths))
  (j : Fin T) (low : Word) (cfg : Configuration) (occupied : Bool)

/-- Static routers are insensitive to the two relabelled selector arrays. -/
theorem retag_sum (q : Fin (2^6)) (v : Variant) (c : ℕ) (l : List Entry) {r : LaneRouter}
    (hv : r ≠ .variant) (hm : r ≠ .memory) :
    toggleSum widths (boolTable B) (retag pub q v) r j l c =
      toggleSum widths (boolTable B) pub r j l c ∧
    srcSum widths (boolTable B) (retag pub q v) r j l c =
      srcSum widths (boolTable B) pub r j l c := by
  cases r with
  | variant => exact absurd rfl hv
  | memory => exact absurd rfl hm
  | shift | compare | branch =>
    simp only [toggleSum, srcSum, srcAt, selAt, Protocol.Tables.source, Protocol.Tables.select]
    exact ⟨rfl,rfl⟩

/-- The adjusted history changes only the memory-read word. -/
theorem word_eq {s : Source} (hs : s ≠ .RamReadValue) :
    words B widths records pub j low cfg s = laneSources B widths pub j low s := by
  cases s <;> simp only [words, laneSources, Sources.fromParts, laneRow, Protocol.laneRow,
    laneBase]
  contradiction

/-- A form with non-memory sources evaluates on either history. -/
theorem eval_eq {f : Form} (hr : FormRoutable .variant f = true) :
    f.eval (words B widths records pub j low cfg) = f.eval (laneSources B widths pub j low) := by
  refine Protocol.form_eval_congr _ _ _ fun t ht => word_eq B widths records pub j low cfg ?_
  simpa only [Routable, bne_iff_ne] using List.all_eq_true.mp hr t ht

/-- Every position of every shift uses only ordinary variant sources. -/
theorem shift_form_ok (kind : ShiftKind) (p : ℕ) :
    FormRoutable .variant ((shiftFormTable kind).getD p []) = true := by
  rw [List.getD_eq_getElem?_getD]
  cases h : (shiftFormTable kind)[p]? with
  | none => rfl
  | some f =>
    have hr := List.all_eq_true.mp (shiftFormTable_routable kind) f (List.mem_of_getElem? h)
    refine List.all_eq_true.mpr fun t ht => ?_
    have rt := List.all_eq_true.mp hr t ht
    cases he : t.source <;> first | rfl | rw [he] at rt; contradiction

/-- Shift forms do not read the RAM history. -/
theorem shift_eq (ha : cfg.ap = false) (v : Variant) :
    shiftOutput cfg v (words B widths records pub j low cfg) =
      shiftOutput .rv64i (representative v) (laneSources B widths pub j low) := by
  simp only [shiftOutput, (static_fields ha v).1,
    word_eq B widths records pub j low cfg (by decide : Source.Pos ≠ .RamReadValue),
    eval_eq B widths records pub j low cfg (shift_form_ok _ _)]

/-- Branch forms and the taken-branch bit do not read the RAM history. -/
theorem branch_eq (ha : cfg.ap = false) (v : Variant) :
    branchOutput cfg v (words B widths records pub j low cfg) =
      branchOutput .rv64i (representative v) (laneSources B widths pub j low) := by
  unfold branchOutput
  rw [(static_fields ha v).2.2.1,
    word_eq B widths records pub j low cfg (by decide : Source.ShouldBranch ≠ .RamReadValue),
    eval_eq B widths records pub j low cfg (f := branchForm) (by decide)]

variable {k : Fin (2 ^ logKBytecode widths)} {row : BytecodeRow}
  (hf : ∀ f : Fin (2 ^ logKBytecode widths) → ZMod 2,
    Protocol.Tables.fetch widths (boolTable B) f j = f k)
  (hs : StoresRow cfg pub k row)
  (hot : Protocol.Tables.OneHot (B j) (Protocol.Layout.posChunkStart 0) 3)

variable (high : Protocol.Tables.OneHot (B j) (Protocol.Layout.posChunkStart 1) 3)

/-- Only a comparison line selects a comparison block. -/
noncomputable def compareValue (c : ℕ) : Rails → ZMod 2
  | .compare kk _ => srcSum widths (boolTable B) pub .compare j
      (compareBlock ⟨widths,low.toNat⟩ kk (laneParts B widths j).pos.toNat) c
  | _ => 0

include hf hs hot high in
/-- The three unchanged routers compute the shift, comparison and branch terms. -/
theorem static_terms (ha : cfg.ap = false) {v : Variant} (hv : row.variant = some v)
    (mem : v ∈ cfg.variants) (c : Fin 448) :
    term B widths records pub j low cfg occupied c .shift =
        bitAt 256 (shiftOutput cfg v (words B widths records pub j low cfg)) c.val ∧
    term B widths records pub j low cfg occupied c .compare =
        compareValue B widths pub j low c.val (v.lineFor cfg).rails ∧
    term B widths records pub j low cfg occupied c .branch =
        bitAt 384 (branchOutput cfg v (words B widths records pub j low cfg)) c.val := by
  obtain ⟨q,stored⟩ := static_row ha hs hv mem
  let ctx : Context := ⟨widths,low.toNat⟩
  have htag : ({row with variant := some (representative v)} : BytecodeRow).variant =
      some (representative v) := rfl
  have same := fun (r : LaneRouter) (h₁ : r ≠ .variant) (h₂ : r ≠ .memory) (l : List Entry) =>
    retag_sum B widths pub j q (representative v) c.val l h₁ h₂
  constructor
  · have sh := toggleSum_shift B widths _ j hf stored hot high ctx c.val htag
    rw [static_term B widths records pub j low cfg occupied c (by decide : LaneRouter.shift ≠ .variant)
      (by decide), shift_eq B widths records pub j low cfg ha, ← shift_columns]
    simp only [(same .shift (by decide) (by decide) _).1,
      (same .shift (by decide) (by decide) _).2] at sh
    exact sh
  constructor
  · have cmp := toggleSum_compare B widths _ j hf stored hot high ctx c.val htag
    rw [static_term B widths records pub j low cfg occupied c (by decide : LaneRouter.compare ≠ .variant)
      (by decide), (static_fields ha v).2.1]
    simp only [(same .compare (by decide) (by decide) _).1,
      (same .compare (by decide) (by decide) _).2] at cmp
    rw [cmp]
    cases ((representative v).lineFor .rv64i).rails <;> rfl
  · have br := toggleSum_branch B widths _ j hf stored ctx c.val htag
    rw [static_term B widths records pub j low cfg occupied c (by decide : LaneRouter.branch ≠ .variant)
      (by decide), branch_eq B widths records pub j low cfg ha, ← branch_columns]
    simp only [(same .branch (by decide) (by decide) _).1,
      (same .branch (by decide) (by decide) _).2] at br
    exact br

end BinaryJoltQed.Constraints.Run.Routing
