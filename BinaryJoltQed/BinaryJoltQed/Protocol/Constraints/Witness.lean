import BinaryJoltQed.Lane.Words
import BinaryJoltQed.Protocol.Tables
import BinaryJoltQed.Protocol.Bytecode
import BinaryJoltQed.Protocol.Tables.OneHotMirror

/-!
# Constraint entries: the lane witness of a Boolean table

`laneWitness`: the lane witness that `Rv64i.laneWords` computes from the tables of
`Protocol/Tables.lean` evaluated over $\mathbb{F}_2$, and the placeholder fields it leaves unread.

The conventions are those of `Protocol/Constraints.lean`.
-/

open scoped BigOperators

namespace BinaryJoltQed.Protocol

open Layout (ChunkWidths)
open Tables (PublicRows logKRam logKBytecode RouteTensor)
open BinaryJoltQed.Bytecode (BytecodeRow BaseWords SourceParts Configuration Variant)

/-! ## The lane witness of a Boolean table

At each cycle `j`, the arguments of `Rv64i.laneWords` (the bytecode row, the base words and the
source parts) are read from the tables of `Protocol/Tables.lean` at `j`, evaluated over
$\mathbb{F}_2$. `laneWitness` assembles the resulting lane witness. -/

section LaneWitness

variable {T : ℕ}

/-- The Boolean table `boolBits` as a table over $\mathbb{F}_2$ (`ZMod 2`), entry 1 for `true`.
The lane witness evaluates the tables of `Protocol/Tables.lean` on it. -/
def boolTable (boolBits : Fin T → Fin 256 → Bool) : Fin T → Fin 256 → ZMod 2 :=
  fun j c => Tables.ofBool (boolBits j c)

/-- The 64-bit word whose bit `i` is `g i`. -/
def boolWord (g : Fin 64 → Bool) : BitVec 64 :=
  (BitVec.ofBoolListLE ((List.finRange 64).map g)).setWidth 64

/-- Bit `i` of `boolWord g` is `g i`. -/
theorem getLsbD_boolWord (g : Fin 64 → Bool) (i : Fin 64) : (boolWord g).getLsbD i = g i := by
  unfold boolWord
  rw [BitVec.getLsbD_setWidth, BitVec.getLsbD_ofBoolListLE]
  simp [i.isLt, List.getD_eq_getElem?_getD]

/-- The 64-bit word whose bit `i` is set exactly when `f i = 1` in $\mathbb{F}_2$. -/
def wordOf (f : Fin 64 → ZMod 2) : BitVec 64 :=
  boolWord fun i => decide (f i = 1)

/-- The first index at which an $\mathbb{F}_2$-valued indicator vector is 1, or `none` if it
is zero everywhere. On an indicator vector of one index it returns that index. -/
def selected {n : ℕ} (f : Fin n → ZMod 2) : Option (Fin n) :=
  (List.finRange n).find? fun q => decide (f q = 1)

/-- The register name selected by a fetched register indicator (`Rs1Ra`, `Rs2Ra` or `RdWa` at
one cycle), zero-extended to eight bits. On the indicator of one register it is that register
(`registerName_indicator`). It is zero when the indicator vanishes, which happens only on an
invalid fetched row. Rust gives an instruction without an `rs1`, `rs2` or `rd` operand register
0 (`crates/binary-jolt-arith/src/bytecode/row.rs::from_source`). The codec writes one lane per
nonzero register name, set at the operand (`crates/binary-jolt-arith/src/codec.rs::encode`), and the
verifier reconstructs the register-0 indicator as `Valid` minus these lanes
(`crates/binary-jolt-verifier/src/public/bytecode.rs::from_columns`). Every valid row
therefore has one-hot register indicators (`RegisterReads`). -/
def registerName (f : Fin 32 → ZMod 2) : BitVec 8 :=
  match selected f with
  | some u => BitVec.ofNat 8 u.val
  | none => 0#8

variable (boolBits : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths))

/-- The `row` argument of `laneWords` at cycle `j`, read from the fetched fields of
`Protocol/Tables.lean` over $\mathbb{F}_2$. The words `pc`, `fallThroughPc`, `imm` and
`pcPlusImm` are the fetched `PC`, `FT`, `Imm` and `PCImm` (`Tables.pc`, `Tables.ft`,
`Tables.imm`, `Tables.pcImm`). The variant is the dense `rv64i` variant whose selector the
fetched `Variant` indicator picks (`Configuration.rv64i.variants`), and the register names are
those the fetched `Rs1Ra`, `Rs2Ra` and `RdWa` pick (`laneRow_registers` under one-hot
indicators, as `RegisterReads` requires). On an invalid row these indicators vanish, giving
`variant = none` and zero register names. `exit`, `mode` and `tag` are `false`, `none` and
`none`; `Rv64i.laneWords` does not read them (`laneWords_metadata`,
`laneWitness_placeholders`). On one-hot bytecode chunks the fetched fields are the public
row functions at the decoded index (`Tables.bcRa_oneHot`); on other tables the first set
selector is used. -/
def laneRow (j : Fin T) : BytecodeRow :=
  let b := boolTable boolBits
  { exit := false, mode := none, tag := none
    variant := (selected fun q => Tables.variant widths b pub q j).bind
      fun q => Configuration.rv64i.variants[q.val]?
    pc := wordOf fun i => Tables.pc widths b pub i j
    imm := wordOf fun i => Tables.imm widths b pub i j
    fallThroughPc := wordOf fun i => Tables.ft widths b pub i j
    pcPlusImm := wordOf fun i => Tables.pcImm widths b pub i j
    rs1 := registerName fun u => Tables.rs1Ra widths b pub u j
    rs2 := registerName fun u => Tables.rs2Ra widths b pub u j
    rd := registerName fun u => Tables.rdWa widths b pub u j }

omit boolBits widths pub in
/-- `registerName` of the indicator of register `r` is `r`. -/
theorem registerName_indicator (r : Fin 32) :
    registerName (fun u => if u = r then 1 else 0) = BitVec.ofNat 8 r.val := by
  revert r
  decide +kernel

/-- The decoded register names of `laneRow`: when the fetched indicators at cycle `j` are the
indicators of registers $r_1$, $r_2$ and $r_d$, as `RegisterReads` requires, the row's
register names are $r_1$, $r_2$ and $r_d$. -/
theorem laneRow_registers (j : Fin T) (r₁ r₂ rd : Fin 32)
    (h₁ : ∀ u, Tables.rs1Ra widths (boolTable boolBits) pub u j = if u = r₁ then 1 else 0)
    (h₂ : ∀ u, Tables.rs2Ra widths (boolTable boolBits) pub u j = if u = r₂ then 1 else 0)
    (h₃ : ∀ u, Tables.rdWa widths (boolTable boolBits) pub u j = if u = rd then 1 else 0) :
    (laneRow boolBits widths pub j).rs1 = BitVec.ofNat 8 r₁.val ∧
      (laneRow boolBits widths pub j).rs2 = BitVec.ofNat 8 r₂.val ∧
      (laneRow boolBits widths pub j).rd = BitVec.ofNat 8 rd.val :=
  ⟨(congrArg registerName (funext h₁)).trans (registerName_indicator r₁),
    (congrArg registerName (funext h₂)).trans (registerName_indicator r₂),
    (congrArg registerName (funext h₃)).trans (registerName_indicator rd)⟩

/-- The `base` argument of `laneWords` at cycle `j`: the read and successor words `Rs1`, `Rs2`,
`RdPre`, `RamRead` and `NextPC` (`Tables.rs1`, `Tables.rs2`, `Tables.rdPre`, `Tables.ramRead`,
`Tables.nextPC`) over $\mathbb{F}_2$, and the write word
$\mathrm{RdPre}[j]\oplus(1+\mathrm{Store}[j])\mathrm{Inc}[j]$ of `RegisterWrite`. `prevAddress`
and `prevFT2` are zero: only the `CAPADDR` and `CAPRET` lines read them, those variants are not
dense `rv64i` variants, and `Rv64i.laneWords` does not depend on them (`laneWords_prev`,
`laneWitness_placeholders`). -/
def laneBase (j : Fin T) : BaseWords :=
  let b := boolTable boolBits
  { rs1Value := wordOf fun i => Tables.rs1 widths b pub i j
    rs2Value := wordOf fun i => Tables.rs2 widths b pub i j
    rdWriteValue := wordOf fun i =>
      Tables.rdPre widths b pub i j + (1 + Tables.store widths b pub j) * Tables.incTable b i j
    rdPreValue := wordOf fun i => Tables.rdPre widths b pub i j
    ramReadValue := wordOf fun i => Tables.ramRead widths b pub i j
    nextPc := wordOf fun i => Tables.nextPC widths b pub i j
    prevAddress := 0#64
    prevFT2 := 0#64 }

/-- The `parts` argument of `laneWords` at cycle `j`, read from the committed row: `inc` is
columns 0–63 low bit first, `shouldBranch`, `jalrLowBit` and `keysDiffer` are columns 64, 65
and 80, `ramIndex` is the RAM word index decoded from the RAM chunks (`Layout.ramIndex`, the
index that `RamWordSelected` selects) and `pos` is $d_0+8d_1$ for the digits $d_0$, $d_1$
decoded from the two position chunks (`PositionSelected`), zero-extended to eight bits. -/
def laneParts (j : Fin T) : SourceParts :=
  { inc := boolWord fun i => Layout.readColumn (boolBits j) (Layout.incColumn i)
    ramIndex := BitVec.ofNat 64 (Layout.ramIndex widths (boolBits j))
    pos := BitVec.ofNat 8
      (Layout.indexOf (boolBits j) [(Layout.posChunkStart 0, 3), (Layout.posChunkStart 1, 3)])
    keysDiffer := Layout.readColumn (boolBits j) Layout.keysDifferColumn
    shouldBranch := Layout.readColumn (boolBits j) Layout.shouldBranchColumn
    jalrLowBit := Layout.readColumn (boolBits j) Layout.jalrLowBitColumn }

/-- The lane witness of cycle `j` of the Boolean table `boolBits`: `Rv64i.laneWords` on the row,
base words and source parts above, with `lowestAddress` the layout's lowest RAM byte address,
assembled by `Lane.LaneWords.witness`. `LaneRowsHold` requires it to satisfy the lane rows. -/
def laneWitness (lowestAddress : BitVec 64) (j : Fin T) : Lane.Witness :=
  (Rv64i.laneWords lowestAddress (laneRow boolBits widths pub j) (laneBase boolBits widths pub j)
    (laneParts boolBits widths j)).witness

end LaneWitness

/-! ## The placeholder fields of the lane witness

`laneRow` sets `exit`, `mode` and `tag` to placeholders, and `laneBase` sets `prevAddress` and
`prevFT2` to zero. The theorems below show that `Rv64i.laneWords` does not read them. Hence
`LaneRowsHold` says the same for any values of these fields. -/

section Placeholders

open BinaryJoltQed.Bytecode

/-- A form does not read the delayed sources `PrevAddress` and `PrevFT2` (Rust
`Source::PrevAddress` and `Source::PrevFT2`), which only the `CAPADDR` and `CAPRET` lines
read. -/
def avoidsPrev (f : Form) : Bool :=
  f.all fun t => t.source != .PrevAddress && t.source != .PrevFT2

/-- A form evaluates the same on two source assignments that agree on every source the form
reads. -/
theorem form_eval_congr (s s' : Sources) (f : Form) (h : ∀ t ∈ f, s t.source = s' t.source) :
    Form.eval s f = Form.eval s' f := by
  unfold Form.eval
  refine List.foldl_ext _ _ _ fun acc t ht => ?_
  simp only [Term.eval, h t ht]

/-- No shift form reads `PrevAddress` or `PrevFT2`. -/
theorem shift_avoid : ∀ k : ShiftKind, ((shiftFormTable k).all avoidsPrev) = true := by
  intro k; cases k <;> decide +kernel

/-- No aligned load form reads `PrevAddress` or `PrevFT2`. -/
theorem load_avoid : ∀ k : AccessKind, ((loadFormTable k).all avoidsPrev) = true := by
  intro k; cases k <;> decide +kernel

/-- No store increment form reads `PrevAddress` or `PrevFT2`. -/
theorem store_avoid : ∀ k : AccessKind, ((storeFormTable k).all avoidsPrev) = true := by
  intro k; cases k <;> decide +kernel

/-- No form of the line of a dense `rv64i` variant reads `PrevAddress` or `PrevFT2`. Only the
`CAPADDR` and `CAPRET` lines read them, and those variants are outside
`Configuration.rv64i.variants`. -/
theorem lines_avoid : (Configuration.rv64i.variants.all fun v =>
    (v.lineFor Configuration.rv64i).forms.all avoidsPrev) = true := by
  decide +kernel

/-- Every entry of a form table that avoids the delayed sources avoids them, and so does the
empty default. -/
theorem getD_avoid {l : List Form} (h : l.all avoidsPrev = true) (n : ℕ) :
    avoidsPrev (l.getD n []) = true := by
  rw [List.getD_eq_getElem?_getD]
  cases hn : l[n]? with
  | none => rfl
  | some f =>
    simp only [Option.getD_some]
    exact List.all_eq_true.mp h f (List.mem_of_getElem? hn)

/-- `Rv64i.laneWords` does not read the row's `exit`, `mode` or `tag`: it reads `exit` only
through `exitOutput`, which `Configuration.rv64i.ap = false` switches off, and it never reads
`mode` or `tag`. Hence the placeholders of `laneRow` do not change the lane words. -/
theorem laneWords_metadata (lowestAddress : BitVec 64) (row : BytecodeRow) (base : BaseWords)
    (parts : SourceParts) (e : Bool) (m : Option Mode) (t : Option LaneTag) :
    Rv64i.laneWords lowestAddress { row with exit := e, mode := m, tag := t } base parts =
      Rv64i.laneWords lowestAddress row base parts := by
  rfl

/-- The `rv64i` shift output agrees on two source assignments that agree on `Pos` and on
every form that avoids the delayed sources. -/
theorem shiftOutput_congr (v : Variant) {s s' : Sources}
    (hF : ∀ f, avoidsPrev f = true → Form.eval s' f = Form.eval s f) (hpos : s' .Pos = s .Pos) :
    shiftOutput Configuration.rv64i v s' = shiftOutput Configuration.rv64i v s := by
  unfold shiftOutput
  rw [hpos]
  cases (v.lineFor Configuration.rv64i).shift with
  | none => rfl
  | some sh => simp only [Option.map_some, Option.getD_some, hF _ (getD_avoid (shift_avoid _) _)]

/-- The `rv64i` load output agrees on two source assignments that agree on `Pos` and on
every form that avoids the delayed sources. -/
theorem loadOutput_congr (v : Variant) {s s' : Sources}
    (hF : ∀ f, avoidsPrev f = true → Form.eval s' f = Form.eval s f) (hpos : s' .Pos = s .Pos) :
    loadOutput Configuration.rv64i v s' = loadOutput Configuration.rv64i v s := by
  unfold loadOutput
  rw [hpos]
  cases ((v.lineFor Configuration.rv64i).access.bind (·.kind)) with
  | none => rfl
  | some k =>
    have hk : loadFormForTable Configuration.rv64i k = loadFormTable k := rfl
    simp only [Option.map_some, Option.getD_some, hk, hF _ (getD_avoid (load_avoid _) _)]

/-- The `rv64i` store increment agrees on two source assignments that agree on `Pos` and on
every form that avoids the delayed sources. -/
theorem storeInc_congr (v : Variant) {s s' : Sources}
    (hF : ∀ f, avoidsPrev f = true → Form.eval s' f = Form.eval s f) (hpos : s' .Pos = s .Pos) :
    storeInc Configuration.rv64i v s' = storeInc Configuration.rv64i v s := by
  unfold storeInc
  rw [hpos]
  cases ((v.lineFor Configuration.rv64i).access.bind (·.kind)) with
  | none => rfl
  | some k =>
    have hk : storeFormForTable Configuration.rv64i k = storeFormTable k := rfl
    simp only [Option.map_some, Option.getD_some, hk, hF _ (getD_avoid (store_avoid _) _)]

/-- The `rv64i` branch output agrees on two source assignments that agree on `ShouldBranch`
and on every form that avoids the delayed sources. -/
theorem branchOutput_congr (v : Variant) {s s' : Sources}
    (hF : ∀ f, avoidsPrev f = true → Form.eval s' f = Form.eval s f)
    (hsb : s' .ShouldBranch = s .ShouldBranch) :
    branchOutput Configuration.rv64i v s' = branchOutput Configuration.rv64i v s := by
  unfold branchOutput
  rw [hsb, hF _ (by decide)]

/-- The decoded `rv64i` outputs of a row whose variant is dense agree on two source
assignments that agree on `Pos`, `ShouldBranch` and every form that avoids the delayed
sources. The straddle and Exit outputs are zero for `rv64i`. -/
theorem outputs_congr (row : BytecodeRow) {s s' : Sources}
    (hv : ∀ v, row.variant = some v → v ∈ Configuration.rv64i.variants)
    (hF : ∀ f, avoidsPrev f = true → Form.eval s' f = Form.eval s f)
    (hpos : s' .Pos = s .Pos) (hsb : s' .ShouldBranch = s .ShouldBranch) :
    row.outputs Configuration.rv64i s' = row.outputs Configuration.rv64i s := by
  unfold BytecodeRow.outputs
  cases hrv : row.variant with
  | none => rfl
  | some v =>
    have hl : (v.lineFor Configuration.rv64i).forms.all avoidsPrev = true :=
      List.all_eq_true.mp lines_avoid v (hv v hrv)
    have hrd : avoidsPrev (v.lineFor Configuration.rv64i).rdExpected = true :=
      List.all_eq_true.mp hl _ (by simp [Line.forms])
    have hnp : avoidsPrev (v.lineFor Configuration.rv64i).nextPcExpected = true :=
      List.all_eq_true.mp hl _ (by simp [Line.forms])
    have hct : avoidsPrev (v.lineFor Configuration.rv64i).control = true :=
      List.all_eq_true.mp hl _ (by simp [Line.forms])
    have hst : ∀ t, straddleOutput Configuration.rv64i v t = 0#64 := fun _ => rfl
    have hex : ∀ e t, exitOutput Configuration.rv64i e t = 0#64 := fun _ _ => rfl
    simp only [hF _ hrd, hF _ hnp, hF _ hct, shiftOutput_congr v hF hpos,
      loadOutput_congr v hF hpos, storeInc_congr v hF hpos, branchOutput_congr v hF hsb, hst, hex]

/-- `Rv64i.laneWords` does not read the base words `prevAddress` and `prevFT2` when the row's
variant is a dense `rv64i` variant. These words enter only through the sources `PrevAddress`
and `PrevFT2`, which only the `CAPADDR` and `CAPRET` lines read. Hence the zero values in
`laneBase` do not change the lane words. -/
theorem laneWords_prev (lowestAddress : BitVec 64) (row : BytecodeRow) (base : BaseWords)
    (parts : SourceParts) (a b : BitVec 64)
    (hv : ∀ v, row.variant = some v → v ∈ Configuration.rv64i.variants) :
    Rv64i.laneWords lowestAddress row { base with prevAddress := a, prevFT2 := b } parts =
      Rv64i.laneWords lowestAddress row base parts := by
  have hF : ∀ f, avoidsPrev f = true →
      Form.eval (Sources.fromParts row { base with prevAddress := a, prevFT2 := b } parts lowestAddress) f =
        Form.eval (Sources.fromParts row base parts lowestAddress) f := by
    intro f hf
    refine form_eval_congr _ _ f fun t ht => ?_
    have := List.all_eq_true.mp hf t ht
    simp only [Bool.and_eq_true, bne_iff_ne, ne_eq] at this
    cases h : t.source <;> simp_all [Sources.fromParts]
  have hout := outputs_congr row hv hF rfl rfl
  unfold Rv64i.laneWords Rv64i.Configured.laneWords Rv64i.railWords
  cases hrv : row.variant with
  | none => rfl
  | some v =>
    have hl : (v.lineFor Configuration.rv64i).forms.all avoidsPrev = true :=
      List.all_eq_true.mp lines_avoid v (hv v hrv)
    simp only [hout]
    cases hr : (v.lineFor Configuration.rv64i).rails with
    | none => rfl
    | adder left right sum =>
      simp only [Line.forms, hr, List.all_append, List.all_cons, Bool.and_eq_true] at hl
      simp only [hF _ hl.1.1, hF _ hl.1.2.1, hF _ hl.1.2.2.1]
    | and left right out =>
      simp only [Line.forms, hr, List.all_append, List.all_cons, Bool.and_eq_true] at hl
      simp only [hF _ hl.1.1, hF _ hl.1.2.1, hF _ hl.1.2.2.1]
    | compare keys lessThan =>
      simp only [Line.forms, hr, List.all_append, List.all_cons, Bool.and_eq_true] at hl
      simp only [hF _ hl.1.1, hF _ hl.1.2.1, hF _ hl.1.2.2.1]

variable {T : ℕ} (boolBits : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths))

/-- The variant of `laneRow` is a dense `rv64i` variant whenever it is set: it is read from
`Configuration.rv64i.variants` at the selected index. -/
theorem laneRow_variant_mem (j : Fin T) (v : Variant)
    (h : (laneRow boolBits widths pub j).variant = some v) : v ∈ Configuration.rv64i.variants := by
  obtain ⟨q, -, hq⟩ := Option.bind_eq_some_iff.mp h
  exact List.mem_of_getElem? hq

/-- The lane witness does not depend on the placeholder fields: for any `exit`, `mode` and
`tag` in the row and any `prevAddress` and `prevFT2` in the base words, `Rv64i.laneWords` gives
`laneWitness`. Hence `LaneRowsHold` states the lane relation of the true values of these
fields. -/
theorem laneWitness_placeholders (lowestAddress : BitVec 64) (j : Fin T) (e : Bool)
    (m : Option Bytecode.Mode) (g : Option Bytecode.LaneTag) (a b : BitVec 64) :
    (Rv64i.laneWords lowestAddress { laneRow boolBits widths pub j with exit := e, mode := m, tag := g }
      { laneBase boolBits widths pub j with prevAddress := a, prevFT2 := b }
      (laneParts boolBits widths j)).witness = laneWitness boolBits widths pub lowestAddress j := by
  exact congrArg Lane.LaneWords.witness
    ((laneWords_prev lowestAddress { laneRow boolBits widths pub j with exit := e, mode := m, tag := g }
      (laneBase boolBits widths pub j) (laneParts boolBits widths j) a b
      (laneRow_variant_mem boolBits widths pub j)).trans (laneWords_metadata _ _ _ _ _ _ _))

end Placeholders

end BinaryJoltQed.Protocol
