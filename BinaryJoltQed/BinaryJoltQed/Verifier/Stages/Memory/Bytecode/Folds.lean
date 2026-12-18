import BinaryJoltQed.Exec.DerivedFolds
import BinaryJoltQed.Exec.FetchedOpenings
import BinaryJoltQed.Exec.PcGeometry
import BinaryJoltQed.Protocol.SheetReading

/-!
# The folds and columns of the `memory/bytecode` stage against the spec

The stage opens the 256 static columns with `Exec.openStaticAll` and derives the five bytecode
folds from those columns with `foldsFromColumns`. `foldsFromColumns_spec` uses the linearity of
`Protocol.SheetReading` and the carry recurrence of `Exec.pcLift`. `foldsFromColumns_eq` equates
this result with the executable row-based definition `Exec.bytecodeFolds`.

`RowsAgree inp ctx` records the widths, lowest address, public rows, points $x$,
$a_{\mathrm{ram}}$, $a_{\mathrm{bc}}$ and draws `γBc` shared by the executable inputs and the
specification. The column proof also uses the bytecode size bound that admission supplies.

The stage's rows carry no RAM data, so they equal the spec's rows only after the RAM fields are
replaced. `withRam ctx r` is `ctx` with the RAM fields of `r` in its public rows. Neither the folds
nor the static columns read those fields, so both are unchanged (`bytecodeFolds_withRam`,
`table_withRam`).
-/

namespace BinaryJoltQed.Verifier.Stages.Memory.Bytecode

open BinaryJoltQed.Protocol BinaryJoltQed.Exec
open Tables (PublicRows logKRam logKBytecode)

variable {F : Type} [Field F] [CharP F 2] [Inhabited F]

/-! ## Replacing the RAM rows -/

/-- `ctx` with the RAM fields of `r` (the initial RAM, the I/O mask and the I/O values) in its
public rows. The packed-row identities and the PC range read only the bytecode fields, so they
carry over. Only the proofs use it; building it is a constant number of operations, a record
update. -/
def withRam (ctx : EvalContext F)
    (r : PublicRows (logKRam ctx.widths) (logKBytecode ctx.widths)) : EvalContext F :=
  { ctx with
    pub := { ctx.pub with initialRam := r.initialRam, ioMask := r.ioMask, valIo := r.valIo }
    encoded := ⟨ctx.encoded.invalid, ctx.encoded.kinds, ctx.encoded.registers,
      ctx.encoded.target, ctx.encoded.window⟩
    pcRange := ⟨ctx.pcRange.aligned, ctx.pcRange.fits⟩ }

omit [Inhabited F] in
/-- The folds read no RAM row. -/
theorem bytecodeFolds_withRam (ctx : EvalContext F)
    (r : PublicRows (logKRam ctx.widths) (logKBytecode ctx.widths)) :
    (withRam ctx r).bytecodeFolds = ctx.bytecodeFolds := rfl

omit [Inhabited F] in
/-- The static columns read no RAM row. -/
theorem table_withRam (ctx : EvalContext F)
    (r : PublicRows (logKRam ctx.widths) (logKBytecode ctx.widths)) (s : StaticPolynomial) :
    StaticPolynomial.table (withRam ctx r) s = StaticPolynomial.table ctx s := rfl

/-! ## The agreement the folds and columns need -/

/-- The fields of `Exec.Inputs.Represents` that the proofs of the folds and the static columns
read. -/
structure RowsAgree (inp : Inputs F) (ctx : EvalContext F) : Prop where
  /-- The chunk widths. -/
  widths : inp.widths.toChunkWidths = ctx.widths
  /-- The lowest RAM byte address. -/
  lowestAddress : inp.lowestAddress.toBitVec = ctx.lowestAddress
  /-- The public rows. -/
  pub : inp.pub.toRows (logKRam ctx.widths) (logKBytecode ctx.widths) = ctx.pub
  /-- The slot point $x$. -/
  x : inp.points.x = Array.ofFn ctx.x
  /-- The RAM address point. -/
  aRam : inp.points.aRam = Array.ofFn ctx.aRam
  /-- The bytecode address point. -/
  aBc : inp.points.aBc = Array.ofFn ctx.aBc
  /-- The modelled coefficients of the batch. -/
  γBc : ∀ c, ChallengeId.modelled (.bytecodeReadAddress c) → inp.points.γBc c = ctx.γBc c

variable {inp : Inputs F} {ctx : EvalContext F}

omit [Inhabited F] in
theorem RowsAgree.logKBytecode (h : RowsAgree inp ctx) :
    inp.widths.logKBytecode = Tables.logKBytecode ctx.widths := by
  rw [← h.widths]
  rfl

omit [Inhabited F] in
theorem RowsAgree.logKRam (h : RowsAgree inp ctx) :
    inp.widths.logKRam = Tables.logKRam ctx.widths := by
  rw [← h.widths]
  rfl

/-- `Exec.Inputs.Represents.liftFast` under `RowsAgree`. -/
theorem RowsAgree.liftFast (h : RowsAgree inp ctx) (U : UInt64) :
    Exec.liftFast (liftTables (slicePt inp.points.x 0 6)) U = lift U.toBitVec ctx.p := by
  rw [h.x, slicePt_ofFn]
  exact liftFast_eq _ U

/-- `Exec.Inputs.Represents.mle_bytecode` under `RowsAgree`. -/
theorem RowsAgree.mle_bytecode (h : RowsAgree inp ctx)
    (f : Fin (2 ^ inp.widths.logKBytecode) → F) (g : Fin (2 ^ Tables.logKBytecode ctx.widths) → F)
    (hg : ∀ k, f (Fin.cast (by rw [h.logKBytecode]) k) = g k) :
    mle inp.points.aBc (Array.ofFn f) = EvalContext.mleAt ctx.aBc g := by
  rw [h.aBc]
  exact mle_cast h.logKBytecode (two_pow_le_usize (by have := ctx.dims.bytecode.2; omega)) _ f g hg

/-- `Exec.bytecodeFolds_eq` under `RowsAgree`: the runtime folds are the five
`EvalContext.bytecodeFolds` values in Rust's `CycleWeight` order
(`crates/binary-jolt-verifier/src/ids/relations.rs::CycleWeight`). -/
theorem bytecodeFolds_eq (h : RowsAgree inp ctx) :
    bytecodeFolds inp = #[ctx.bytecodeFolds .router, ctx.bytecodeFolds .read,
      ctx.bytecodeFolds .value, ctx.bytecodeFolds .entry, ctx.bytecodeFolds .next] := by
  have hp := h.liftFast
  have hS : ∀ (l w : ℕ), slicePt inp.points.x l w = Array.ofFn (EvalContext.slice ctx.x l w) :=
    fun l w => by rw [h.x, slicePt_ofFn]
  have hR : slicePt inp.points.aRam (inp.widths.logKRam - 5) 5 = Array.ofFn ctx.aReg := by
    rw [h.aRam, h.logKRam, slicePt_ofFn]
    rfl
  obtain ⟨hV, hSh, hA, hK⟩ := ctx.factorPoint_eq_slice
  have hpub := h.pub
  have hγ : ∀ c, ChallengeId.modelled (.bytecodeReadAddress c) = true →
      inp.points.γBc c = ctx.γBc c := h.γBc
  unfold bytecodeFolds
  simp only [hp]
  simp only [hS, hR]
  simp only [EvalContext.bytecodeFolds, hV, hSh, hA, hK]
  congr 1
  simp only [List.cons.injEq, and_true]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> refine h.mle_bytecode _ _ fun k => ?_ <;>
    simp only [Fin.val_cast] <;> rw [← hpub] <;>
    (try simp only [ofBool_flagOf, PublicData.branch_toRows, PublicData.store_toRows]) <;>
    simp only [hγ .imm rfl, hγ .fallThroughPC rfl, hγ .pcPlusImm rfl, hγ .pc rfl,
      hγ .variant rfl, hγ .shiftKind rfl, hγ .accessKind rfl, hγ .keyKind rfl, hγ .branch rfl,
      hγ .rs1Ra rfl, hγ .rs2Ra rfl, hγ .rdWaRead rfl, hγ .rdWaWrite rfl, hγ .store rfl,
      hγ .entry rfl, hγ .next rfl]
  · rw [rowPc_add_four inp.pub (a := logKRam ctx.widths) k,
      rowPc_toBitVec inp.pub (a := logKRam ctx.widths) k,
      sel_eq (by decide) _ _ _ (PublicData.variant_toRows inp.pub k),
      sel_eq (by decide) _ _ _ (PublicData.shiftKind_toRows inp.pub k),
      sel_eq (by decide) _ _ _ (PublicData.accessKind_toRows inp.pub k),
      sel_eq (by decide) _ _ _ (PublicData.keyKind_toRows inp.pub k)]
    rfl
  · rw [sel_eq (by decide) _ _ _ (PublicData.rs1Ra_toRows inp.pub k),
      sel_eq (by decide) _ _ _ (PublicData.rs2Ra_toRows inp.pub k),
      sel_eq (by decide) _ _ _ (PublicData.rdWa_toRows inp.pub k)]
  · rw [sel_eq (by decide) _ _ _ (PublicData.rdWa_toRows inp.pub k)]
  · rw [rowPc_toBitVec inp.pub (a := logKRam ctx.widths) k]
  · rw [rowPc_toBitVec inp.pub (a := logKRam ctx.widths) k]

omit [Inhabited F] in
/-- `Exec.packedBit_eq` under `RowsAgree`. -/
theorem packedBit_eq (h : RowsAgree inp ctx) (k : Fin (2 ^ logKBytecode ctx.widths))
    (y : Fin 256) :
    packedBit inp.lowestAddress inp.pub k.val y.val =
      packedSheet ctx.lowestAddress ctx.pub k y := by
  rw [← h.pub, ← h.lowestAddress]
  exact packedBit_toRows _ _ k y

/-- `Exec.openStatic_eq` under `RowsAgree`: the static openings are the spec's. -/
theorem openStatic_eq (h : RowsAgree inp ctx) (hb : BytecodeFits ctx.widths)
    (s : StaticPolynomial) (u : Array F) :
    openStatic inp s u = specOpening (StaticPolynomial.table ctx s) u := by
  have hlog : inp.widths.logKBytecode = logKBytecode ctx.widths := by rw [← h.widths]; rfl
  cases s with
  | imageColumn i => rfl
  | bytecodeColumn i =>
    simp only [openStatic, StaticPolynomial.table, hlog]
    by_cases hi : i < 256
    · rw [dite_eq_left hi]
      by_cases hu : u.size = logKBytecode ctx.widths
      · rw [ite_eq_left ⟨hi, hu⟩, specOpening,
          dite_eq_left (show u.size = (BooleanTable.ofOne (logKBytecode ctx.widths) _).arity
            from hu)]
        congr 1
        have hm := mleBool_ofFn hb
          (fun j : Fin (logKBytecode ctx.widths) => u[j.val]'(by rw [hu]; exact j.isLt))
          fun k => packedBit inp.lowestAddress inp.pub k i
        rw [← eq_ofFn_of_size u hu] at hm
        rw [hm]
        refine Eq.trans ?_ (BooleanTable.extension_ofOne _ _
          fun j : Fin (logKBytecode ctx.widths) => u[j.val]'(by rw [hu]; exact j.isLt)).symm
        congr 1
        funext k
        rw [packedBit_eq h k ⟨i, hi⟩]
      · rw [ite_eq_right (fun h' => hu h'.2), specOpening_of_size_ne _ _ hu]
    · rw [ite_eq_right (fun h' => hi h'.1), dite_eq_right hi, specOpening_none]

/-- `Exec.openStaticAll_spec` under `RowsAgree`: entry `i` of `openStaticAll` is the spec's
opening of static column `i`. -/
theorem openStaticAll_spec (h : RowsAgree inp ctx) (hb : BytecodeFits ctx.widths) (u : Array F)
    (i : Fin 256) :
    (openStaticAll inp u).map (·[i.val]!) =
      specOpening (StaticPolynomial.table ctx (.bytecodeColumn i.val)) u := by
  have hlog : inp.widths.logKBytecode = logKBytecode ctx.widths := by rw [← h.widths]; rfl
  rw [openStaticAll_eq inp (by rw [hlog]; exact hb) u i.isLt, openStatic_eq h hb]

/-! ## Folds from the opened columns -/

section Columns

variable {F : Type} [Field F] [CharP F 2] [Inhabited F]

/-- The weighted sum of `n` decoded cells uses `n` field products and `n` additions, plus
one call each to `weights` and `cells` per index. -/
private def weightedCells {n : Nat} (weights cells : Fin n → F) : F :=
  ∑ j, weights j * cells j

/-- Derive the five folds from the public bytecode columns and the geometric PC and FT lifts,
following `crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeWeights::from_columns` for
RV64I. The six equality tables have at most 64 entries each. The sheet readings use only the
fixed 256 lanes and the geometry takes two 64-bit carry passes. Computing `logKRam` walks the
$m_{\rm ram}$ RAM chunk widths. The total cost is $O(1+m_{\rm ram})$ time and $O(1)$ auxiliary
space beyond the fixed number of calls to `cols` and `γBc`. -/
def foldsFromColumns (inp : Inputs F) (cols : Fin 256 → F) : Vector F 5 :=
  let pts := inp.points
  let γ := pts.γBc
  let base := inp.pub.pcBase.toBitVec
  let lowest := inp.lowestAddress.toBitVec
  let eP := eqTable (slicePt pts.x 0 6)
  let eV := eqTable (slicePt pts.x 10 6)
  let eS := eqTable (slicePt pts.x 12 3)
  let eA := eqTable (slicePt pts.x 11 4)
  let eK := eqTable (slicePt pts.x 14 3)
  let eR := eqTable (slicePt pts.aRam (inp.widths.logKRam - 5) 5)
  let weight (e : Array F) {n : Nat} (j : Fin n) := e[j.val]!
  let pc := pcLift (weight eP) pts.aBc base
  let ft := pcLift (weight eP) pts.aBc (base + 4#64)
  let imm := weightedCells (weight eP) (SheetReading.imm lowest cols)
  let pcImm := weightedCells (weight eP) (SheetReading.pcImm base cols)
  let variant := weightedCells (weight eV) (SheetReading.variant cols)
  let shift := weightedCells (n := 2 ^ 3) (weight eS) (fun j => SheetReading.kind shiftDigit cols j.val)
  let access := weightedCells (n := 2 ^ 4) (weight eA) (fun j => SheetReading.kind accessDigit cols j.val)
  let key := weightedCells (n := 2 ^ 3) (weight eK) (fun j => SheetReading.kind keyDigit cols j.val)
  let regs (start : Nat) := weightedCells (weight eR) (SheetReading.register start cols)
  let rs1 := regs 45
  let rs2 := regs 76
  let rd := regs 107
  #v[γ .imm * imm + γ .fallThroughPC * ft + γ .pcPlusImm * pcImm + γ .pc * pc +
      γ .variant * variant + γ .shiftKind * shift + γ .accessKind * access + γ .keyKind * key +
      γ .branch * SheetReading.flag isBranch cols,
    γ .rs1Ra * rs1 + γ .rs2Ra * rs2 + γ .rdWaRead * rd,
    γ .rdWaWrite * rd + γ .store * SheetReading.flag isStore cols,
    γ .entry * pc,
    γ .next * pc]

omit [CharP F 2] [Inhabited F] in
private theorem mle_add {n : Nat} (u : Fin n → F) (f g : Fin (2 ^ n) → F) :
    EvalContext.mleAt u (fun k => f k + g k) =
      EvalContext.mleAt u f + EvalContext.mleAt u g := by
  simp only [EvalContext.mleAt, mul_add, Finset.sum_add_distrib]

omit [CharP F 2] [Inhabited F] in
private theorem mle_scale {n : Nat} (u : Fin n → F) (c : F) (f : Fin (2 ^ n) → F) :
    EvalContext.mleAt u (fun k => c * f k) = c * EvalContext.mleAt u f := by
  simp only [EvalContext.mleAt, Finset.mul_sum, mul_left_comm]

omit [CharP F 2] [Inhabited F] in
private theorem mle_zero {n : Nat} (u : Fin n → F) :
    EvalContext.mleAt u (fun _ => 0) = 0 := by
  simp [EvalContext.mleAt]

omit [CharP F 2] [Inhabited F] in
private theorem mle_ite {n : Nat} (u : Fin n → F) (p : Prop) [Decidable p]
    (f g : Fin (2 ^ n) → F) :
    EvalContext.mleAt u (fun k => if p then f k else g k) =
      if p then EvalContext.mleAt u f else EvalContext.mleAt u g := by
  by_cases h : p
  · simp only [ite_eq_left h]
  · simp only [ite_eq_right h]

omit [CharP F 2] [Inhabited F] in
private theorem mle_sum {n m : Nat} (u : Fin n → F) (f : Fin m → Fin (2 ^ n) → F) :
    EvalContext.mleAt u (fun k => ∑ i, f i k) = ∑ i, EvalContext.mleAt u (f i) := by
  simp only [EvalContext.mleAt, Finset.mul_sum]
  exact Finset.sum_comm

variable {b : Nat} (u : Fin b → F) (row : Fin (2 ^ b) → Fin 256 → F)

omit [CharP F 2] [Inhabited F] in
private theorem mle_weighted {n : Nat} (w : Fin n → F) (f : Fin (2 ^ b) → Fin n → F) :
    EvalContext.mleAt u (fun k => weightedCells w (f k)) =
      weightedCells w (fun j => EvalContext.mleAt u (fun k => f k j)) := by
  simp only [weightedCells, mle_sum, mle_scale]

omit [CharP F 2] [Inhabited F] in
private theorem mle_sheet_lane (j : Nat) :
    EvalContext.mleAt u (fun k => SheetReading.lane (row k) j) =
      SheetReading.lane (fun y => EvalContext.mleAt u (fun k => row k y)) j := by
  by_cases h : j < 256
  · simp only [SheetReading.lane, dite_eq_left h]
  · simp only [SheetReading.lane, dite_eq_right h, mle_zero]

omit [CharP F 2] [Inhabited F] in
/-- A column evaluation commutes with each linear sheet reading. -/
private theorem mle_sheet_imm (lowest : BitVec 64) (j : Fin 64) :
    EvalContext.mleAt u (fun k => SheetReading.imm lowest (row k) j) =
      SheetReading.imm lowest (fun y => EvalContext.mleAt u (fun k => row k y)) j := by
  simp only [SheetReading.imm, SheetReading.Configured.imm, SheetReading.flag, SheetReading.Configured.flag, mle_sheet_lane, mle_add, mle_scale,
    mle_sum, mle_ite, mle_zero]

omit [CharP F 2] [Inhabited F] in
private theorem mle_sheet_pcImm (base : BitVec 64) (j : Fin 64) :
    EvalContext.mleAt u (fun k => SheetReading.pcImm base (row k) j) =
      SheetReading.pcImm base (fun y => EvalContext.mleAt u (fun k => row k y)) j := by
  simp only [SheetReading.pcImm, SheetReading.Configured.pcImm, SheetReading.valid, SheetReading.Configured.valid, mle_sheet_lane, mle_add, mle_scale,
    mle_sum, mle_ite]

omit [CharP F 2] [Inhabited F] in
private theorem mle_sheet_variant (j : Fin (2 ^ 6)) :
    EvalContext.mleAt u (fun k => SheetReading.variant (row k) j) =
      SheetReading.variant (fun y => EvalContext.mleAt u (fun k => row k y)) j := by
  simp only [SheetReading.variant, SheetReading.Configured.variant, mle_sheet_lane, mle_ite, mle_zero]

omit [CharP F 2] [Inhabited F] in
private theorem mle_sheet_kind (digit : Bytecode.Variant → Option Nat) (j : Nat) :
    EvalContext.mleAt u (fun k => SheetReading.kind digit (row k) j) =
      SheetReading.kind digit (fun y => EvalContext.mleAt u (fun k => row k y)) j := by
  simp only [SheetReading.kind, SheetReading.Configured.kind, mle_sheet_lane, mle_sum, mle_ite, mle_zero]

omit [CharP F 2] [Inhabited F] in
private theorem mle_sheet_flag (flag : Bytecode.Variant → Bool) :
    EvalContext.mleAt u (fun k => SheetReading.flag flag (row k)) =
      SheetReading.flag flag (fun y => EvalContext.mleAt u (fun k => row k y)) := by
  simp only [SheetReading.flag, SheetReading.Configured.flag, mle_sheet_lane, mle_sum, mle_ite, mle_zero]

omit [CharP F 2] [Inhabited F] in
private theorem mle_sheet_register (start : Nat) (j : Fin (2 ^ 5)) :
    EvalContext.mleAt u (fun k => SheetReading.register start (row k) j) =
      SheetReading.register start (fun y => EvalContext.mleAt u (fun k => row k y)) j := by
  simp only [SheetReading.register, SheetReading.Configured.register, SheetReading.valid, SheetReading.Configured.valid, mle_sheet_lane, mle_add, mle_sum,
    mle_ite]

omit [CharP F 2] [Inhabited F] in
private theorem cell_mle_eq {b n : Nat} (u : Fin b → F) (w : Fin n → F)
    (c : Fin n → F) (f : Fin (2 ^ b) → Fin n → F)
    (h : ∀ j, c j = EvalContext.mleAt u (fun k => f k j)) :
    weightedCells w c = EvalContext.mleAt u (fun k => weightedCells w (f k)) := by
  rw [mle_weighted]
  exact congrArg (weightedCells w) (funext h)

private theorem eqTable_read {n : Nat} (h : n ≤ 6) (u : Fin n → F) (k : Fin (2 ^ n)) :
    (eqTable (Array.ofFn u))[k.val]! = eq u (bits k) :=
  eqTable_getElem (two_pow_lt_usize (by omega)) u k

/-- The five folds reconstructed from the static columns at `ctx.aBc` equal the row-based
multilinear extensions. The sheet readings commute with extension because they are linear in the
columns. The geometric PC and FT lifts use the carry recurrence. -/
theorem foldsFromColumns_spec {inp : Inputs F} {ctx : EvalContext F} (h : RowsAgree inp ctx)
    (cols : Fin 256 → F)
    (hc : ∀ y, cols y = EvalContext.mleAt ctx.aBc
      (fun k => sheetRow ctx.lowestAddress ctx.pub k y)) :
    foldsFromColumns inp cols = #v[ctx.bytecodeFolds .router, ctx.bytecodeFolds .read,
      ctx.bytecodeFolds .value, ctx.bytecodeFolds .entry, ctx.bytecodeFolds .next] := by
  let u := ctx.aBc
  let row := sheetRow (R := F) ctx.lowestAddress ctx.pub
  have hc' : cols = fun y => EvalContext.mleAt u (fun k => row k y) := funext hc
  let p : Fin 64 → F := fun j => eq ctx.p (bits j)
  let s {n : Nat} (q : Fin n → F) (v : Fin (2 ^ logKBytecode ctx.widths) → Fin (2 ^ n) → Bool) :=
    EvalContext.mleAt u (fun k => EvalContext.mleAt q (fun j => Tables.ofBool (v k j)))
  have hImm : weightedCells p (SheetReading.imm ctx.lowestAddress cols) =
      EvalContext.mleAt u (fun k => lift (ctx.pub.imm k) ctx.p) := by
    refine cell_mle_eq u p _ (fun k j => Tables.ofBool ((ctx.pub.imm k).getLsbD j.val)) ?_
    intro j
    rw [hc', ← mle_sheet_imm u row, funext (fun k => sheetReading_imm ctx.lowestAddress ctx.pub ctx.encoded k j)]
  have hPcImm : weightedCells p (SheetReading.pcImm ctx.pub.pcBase cols) =
      EvalContext.mleAt u (fun k => lift (ctx.pub.pcImm k) ctx.p) := by
    refine cell_mle_eq u p _ (fun k j => Tables.ofBool ((ctx.pub.pcImm k).getLsbD j.val)) ?_
    intro j
    rw [hc', ← mle_sheet_pcImm u row, funext (fun k => sheetReading_pcImm ctx.lowestAddress ctx.pub ctx.encoded k j)]
  have hVariant : weightedCells (fun j => eq (EvalContext.slice ctx.x 10 6) (bits j))
      (SheetReading.variant cols) = s (EvalContext.slice ctx.x 10 6) ctx.pub.variant := by
    refine cell_mle_eq u _ _ (fun k j => Tables.ofBool (ctx.pub.variant k j)) ?_
    intro j
    rw [hc', ← mle_sheet_variant u row, funext (fun k => sheetReading_variant ctx.lowestAddress ctx.pub ctx.encoded k j)]
  have hKind {n : Nat} (point : Fin n → F) (digit : Bytecode.Variant → Option Nat)
      (f : Fin (2 ^ logKBytecode ctx.widths) → Fin (2 ^ n) → Bool)
      (hf : ∀ k j, SheetReading.kind digit (row k) j.val = Tables.ofBool (f k j)) :
      weightedCells (fun j => eq point (bits j)) (fun j => SheetReading.kind digit cols j.val) =
        s point f := by
    refine cell_mle_eq u _ _ (fun k j => Tables.ofBool (f k j)) ?_
    intro j
    rw [hc', ← mle_sheet_kind u row, funext (fun k => hf k j)]
  have hFlag (flag : Bytecode.Variant → Bool) (f : Fin (2 ^ logKBytecode ctx.widths) → Bool)
      (hf : ∀ k, SheetReading.flag flag (row k) = Tables.ofBool (f k)) :
      SheetReading.flag flag cols = EvalContext.mleAt u (fun k => Tables.ofBool (f k)) := by
    rw [hc', ← mle_sheet_flag u row, funext hf]
  have hReg (start : Nat) (f : Fin (2 ^ logKBytecode ctx.widths) → Fin (2 ^ 5) → Bool)
      (hf : ∀ k j, SheetReading.register start (row k) j = Tables.ofBool (f k j)) :
      weightedCells (fun j => eq ctx.aReg (bits j)) (SheetReading.register start cols) =
        s ctx.aReg f := by
    refine cell_mle_eq u _ _ (fun k j => Tables.ofBool (f k j)) ?_
    intro j
    rw [hc', ← mle_sheet_register u row, funext (fun k => hf k j)]
  have hR : slicePt inp.points.aRam (inp.widths.logKRam - 5) 5 = Array.ofFn ctx.aReg := by
    rw [h.aRam, h.logKRam, slicePt_ofFn]
    rfl
  have hBase : inp.pub.pcBase.toBitVec = ctx.pub.pcBase := by
    rw [← h.pub]
    rfl
  obtain ⟨hV, hSh, hA, hK⟩ := ctx.factorPoint_eq_slice
  have hγ : ∀ c, ChallengeId.modelled (.bytecodeReadAddress c) = true →
      inp.points.γBc c = ctx.γBc c := h.γBc
  have hPc : pcLift p (Array.ofFn u) ctx.pub.pcBase =
      EvalContext.mleAt u (fun k => lift (ctx.pub.pc k) ctx.p) := pcLift_eq p u _
  have hFt : pcLift p (Array.ofFn u) (ctx.pub.pcBase + 4#64) =
      EvalContext.mleAt u (fun k => lift (ctx.pub.ft k) ctx.p) := by
    rw [pcLift_eq]
    have hbase (k : Nat) : ctx.pub.pcBase + 4#64 + BitVec.ofNat 64 (4 * k) =
        ctx.pub.pcBase + BitVec.ofNat 64 (4 * k) + 4#64 := by
      rw [BitVec.add_assoc, BitVec.add_assoc, BitVec.add_comm (4#64)]
    simp only [lift, PublicRows.ft, PublicRows.pc, hbase, Tables.ofBool, p]
    rfl
  unfold foldsFromColumns
  simp only [h.x, hR, h.aBc, h.lowestAddress, hBase, slicePt_ofFn,
    eqTable_read (by decide : 6 ≤ 6),
    eqTable_read (by decide : 3 ≤ 6), eqTable_read (by decide : 4 ≤ 6),
    eqTable_read (by decide : 5 ≤ 6)]
  simp only [show EvalContext.slice ctx.x 0 6 = ctx.p from rfl]
  simp only [show (fun j : Fin 64 => eq ctx.p (bits j)) = p from rfl, hPc, hFt, hImm, hPcImm,
    hVariant, hKind (EvalContext.slice ctx.x 12 3) _ _ (sheetReading_shiftKind _ _ ctx.encoded),
    hKind (EvalContext.slice ctx.x 11 4) _ _ (sheetReading_accessKind _ _ ctx.encoded),
    hKind (EvalContext.slice ctx.x 14 3) _ _ (sheetReading_keyKind _ _ ctx.encoded),
    hFlag _ _ (sheetReading_branch _ _ ctx.encoded), hFlag _ _ (sheetReading_store _ _ ctx.encoded),
    hReg _ _ (sheetReading_rs1Ra _ _ ctx.encoded), hReg _ _ (sheetReading_rs2Ra _ _ ctx.encoded),
    hReg _ _ (sheetReading_rdWa _ _ ctx.encoded),
    hγ .imm rfl, hγ .fallThroughPC rfl, hγ .pcPlusImm rfl, hγ .pc rfl,
    hγ .variant rfl, hγ .shiftKind rfl, hγ .accessKind rfl, hγ .keyKind rfl, hγ .branch rfl,
    hγ .rs1Ra rfl, hγ .rs2Ra rfl, hγ .rdWaRead rfl, hγ .rdWaWrite rfl, hγ .store rfl,
    hγ .entry rfl, hγ .next rfl, EvalContext.bytecodeFolds, hV, hSh, hA, hK, mle_add, mle_scale, s, u]
  rfl

omit [Inhabited F] in
/-- Opening a packed sheet column gives the extension of its Boolean bits. -/
theorem bytecodeColumn_specOpening (ctx : EvalContext F) (y : Fin 256) :
    specOpening (StaticPolynomial.table ctx (.bytecodeColumn y.val)) (Array.ofFn ctx.aBc) =
      some (EvalContext.mleAt ctx.aBc (fun k => sheetRow ctx.lowestAddress ctx.pub k y)) := by
  rw [StaticPolynomial.table, dite_eq_left y.isLt]
  exact (specOpening_ofFn _ ctx.aBc).trans (congrArg some (BooleanTable.extension_ofOne _ _ _))

/-- The reconstruction agrees with the executable row-based folds whenever its column inputs
are the multilinear evaluations of the packed sheet. -/
theorem foldsFromColumns_eq {inp : Inputs F} {ctx : EvalContext F} (h : RowsAgree inp ctx)
    (cols : Fin 256 → F)
    (hc : ∀ y, cols y = EvalContext.mleAt ctx.aBc
      (fun k => sheetRow ctx.lowestAddress ctx.pub k y)) :
    (foldsFromColumns inp cols).toArray = bytecodeFolds inp := by
  rw [foldsFromColumns_spec h cols hc, bytecodeFolds_eq h]

end Columns

end BinaryJoltQed.Verifier.Stages.Memory.Bytecode
