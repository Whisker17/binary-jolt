import BinaryJoltQed.Bytecode.Table
import BinaryJoltQed.Machine

/-!
# Semantics of the decode table

`Bytecode/Table.lean` is generated from the Rust tables and holds only data. This file gives that
data its meaning. `Term.eval` and `Form.eval` are `Term::eval` and `eval`
(`crates/binary-jolt-arith/src/decode.rs::Term::eval`,
`crates/binary-jolt-arith/src/decode.rs::eval`). `Sources.fromParts` is
`crates/binary-jolt-arith/src/decode.rs::Sources::from_parts`, and `BytecodeRow.outputs` is the
local output computation. The files of `Tests/Decode/` check these semantics against values Rust
computes from the same table. They also check the extracted metadata against Rust's indices. Both
checks go through the `check*` functions here, which exist only for those tests. Their `#guard`s
are evaluated by Lean's compiler when the module builds: they are tests of the extraction, not
kernel-checked proofs. The only theorems here say which parts of a line the configuration leaves unchanged; the `Cycle` proofs
add them to their local simp sets.
-/

namespace BinaryJoltQed.Bytecode

/-- The twenty source words of `Sources`. -/
abbrev Sources := Source → BitVec 64

/-- The instruction family and flavour of an `ADVICE` row, Rust's `Mode`
(`crates/binary-jolt-arith/src/bytecode/mode.rs::Mode`). -/
inductive Mode where
  /-- An M operation: integer multiplication, division or remainder. The left alternative is
  one of the eight operations on 64-bit words. The right one is one of the five operations on
  32-bit words, whose result is sign-extended to 64 bits.
  `crates/binary-jolt-arith/src/bytecode/mode.rs::Mode::Mul` -/
  | mul (operation : Rv64i.MulDivOp ⊕ Rv64i.MulDivWOp)
  /-- An Xgf128 multiply of flavour `mode`, `Mode::Gf`. -/
  | gf (mode : BitVec 8)
  /-- A Zbc carry-less multiply of flavour `mode`, `Mode::Cl`. -/
  | cl (mode : BitVec 8)
  deriving DecidableEq, Repr

/-- One memory-family lane identifier, Rust's `LaneTag`
(`crates/binary-jolt-arith/src/bytecode/row.rs::LaneTag`). -/
structure LaneTag where
  /-- The memory family. -/
  family : BitVec 8
  /-- The lane tag within the family. -/
  tag : BitVec 16
  deriving DecidableEq, Repr

/-- The public decoded row, including expansion and family metadata. -/
structure BytecodeRow where
  exit : Bool
  mode : Option Mode
  tag : Option LaneTag
  variant : Option Variant
  pc : BitVec 64
  imm : BitVec 64
  fallThroughPc : BitVec 64
  pcPlusImm : BitVec 64
  rs1 : BitVec 8
  rs2 : BitVec 8
  rd : BitVec 8
  deriving DecidableEq, Repr

/-- Values authenticated by the surrounding state and successor arguments. -/
structure BaseWords where
  rs1Value : BitVec 64
  rs2Value : BitVec 64
  rdWriteValue : BitVec 64
  rdPreValue : BitVec 64
  ramReadValue : BitVec 64
  nextPc : BitVec 64
  prevAddress : BitVec 64
  prevFT2 : BitVec 64
  deriving DecidableEq, Repr

/-- The decoded inputs of the source bank, Rust's `SourceParts`
(`crates/binary-jolt-arith/src/decode.rs::SourceParts`). `Sources::from_parts` reads them besides
the row, the base words and the lowest address. -/
structure SourceParts where
  inc : BitVec 64
  ramIndex : BitVec 64
  pos : BitVec 8
  keysDiffer : Bool
  shouldBranch : Bool
  jalrLowBit : Bool
  deriving DecidableEq, Repr

/-- The four arguments of `Sources::from_parts`; address arithmetic wraps at 64 bits. -/
def Sources.fromParts (row : BytecodeRow) (base : BaseWords) (parts : SourceParts)
    (lowestAddress : BitVec 64) : Sources
  | .Rs1Value => base.rs1Value
  | .Rs2Value => base.rs2Value
  | .RdWriteValue => base.rdWriteValue
  | .Imm => row.imm
  | .FallThroughPC => row.fallThroughPc
  | .PCPlusImm => row.pcPlusImm
  | .PC => row.pc
  | .NextPC => base.nextPc
  | .Inc => parts.inc
  | .RamReadValue => base.ramReadValue
  | .RamAddress => (parts.ramIndex <<< 3) ^^^ ((parts.pos.zeroExtend 64) &&& 7#64)
  | .Pos => parts.pos.zeroExtend 64
  | .KeysDiffer => if parts.keysDiffer then 1#64 else 0#64
  | .ShouldBranch => if parts.shouldBranch then 1#64 else 0#64
  | .JalrLowBit => if parts.jalrLowBit then 1#64 else 0#64
  | .One => 1#64
  | .RdPreValue => base.rdPreValue
  | .PrevAddress => base.prevAddress
  | .PrevFT2 => base.prevFT2
  | .LowestAddress => lowestAddress

/-- Rust source-construction vectors cover every source, including on expansion rows. -/
def checkSources (row : BytecodeRow) (base : BaseWords) (parts : SourceParts)
    (lowestAddress : BitVec 64) (expected : List (BitVec 64)) : Bool :=
  Source.all.map (Sources.fromParts row base parts lowestAddress) == expected

/-- Configuration flags, membership in `Configuration::ALL` and dense catalogue sizes agree
with Rust for every mask. -/
def checkConfiguration (cfg : Configuration) (mask : Nat) (admitted ap hid adv : Bool)
    (variants accesses : Nat) : Bool :=
  cfg.mask == mask && Configuration.admitted.contains mask == admitted &&
    cfg.ap == ap && cfg.hid == hid && cfg.adv == adv &&
    cfg.variants.length == variants && cfg.accessKinds.length == accesses

/-- The dense access selector of `kind` in `cfg` agrees with Rust's value. -/
def checkAccessSelector (cfg : Configuration) (kind : AccessKind) (selector : Option Nat) : Bool :=
  cfg.accessSelector kind == selector

/-- `((source >> src) & mask(len)) << dst`; a fill repeats `source[src]` over the mask. -/
def Term.eval (s : Sources) (t : Term) : BitVec 64 :=
  let value := s t.source >>> t.src
  let mask := BitVec.allOnes 64 >>> (64 - t.len)
  if t.fill then (if value.getLsbD 0 then mask <<< t.dst else 0#64)
  else (value &&& mask) <<< t.dst

/-- The XOR of a form's terms. -/
def Form.eval (s : Sources) (f : Form) : BitVec 64 :=
  f.foldl (fun acc t => acc ^^^ t.eval s) 0#64

/-- The forms of a line in the order `forms_of` of the generator lists them. -/
def Line.forms (l : Line) : List Form :=
  let rails := match l.rails with
    | .none => []
    | .adder left right sum => [left, right, sum]
    | .and left right out => [left, right, out]
    | .compare keys lessThan => [keys.keys.1, keys.keys.2, lessThan]
  rails ++ [l.rdExpected, l.nextPcExpected, l.control, branchForm]

/-- Positional outputs for a single decoded position and byte offset. -/
def shiftOutput (cfg : Configuration) (v : Variant) (s : Sources) : BitVec 64 :=
  (((v.lineFor cfg).shift.map fun sh =>
    Form.eval s ((shiftFormTable sh.kind).getD (s .Pos).toNat []))).getD 0#64

/-- The configured load form of `v` at the decoded byte offset, or zero without an access kind.
Cost: one line lookup and at most one form of an eight-entry table. -/
def loadOutput (cfg : Configuration) (v : Variant) (s : Sources) : BitVec 64 :=
  (((v.lineFor cfg).access.bind (·.kind)).map fun k =>
    Form.eval s ((loadFormForTable cfg k).getD ((s .Pos).toNat % 8) [])).getD 0#64

/-- The store increment at the decoded byte offset. The evaluator looks up the configured
line and at most one form in an eight-entry table. Each term of that form takes one source
lookup and a constant number of word operations. -/
def storeInc (cfg : Configuration) (v : Variant) (s : Sources) : BitVec 64 :=
  (((v.lineFor cfg).access.bind (·.kind)).map fun k =>
    Form.eval s ((storeFormForTable cfg k).getD ((s .Pos).toNat % 8) [])).getD 0#64

/-- The retired hidden-register path's fetch-target correction. Every generated mask has
`cfg.hid` false and returns zero. The guarded branch looks up a configured line and at most
one entry in an eight-entry form table. Each form term takes one source lookup and a
constant number of word operations. -/
def straddleOutput (cfg : Configuration) (v : Variant) (s : Sources) : BitVec 64 :=
  if cfg.hid then
    (((v.lineFor cfg).access.bind (·.kind)).map fun k =>
      Form.eval s ((straddleFormTable k).getD ((s .Pos).toNat % 8) [])).getD 0#64
  else 0#64

/-- The next-PC correction of a taken branch, $\mathrm{FallThroughPC}\oplus\mathrm{PCPlusImm}$
(`crates/binary-jolt-arith/src/decode.rs::BRANCH_FORM`). It is set when the line of `v` has a branch
condition and `ShouldBranch` holds, and zero otherwise. Cost: one line lookup and at most one form.
-/
def branchOutput (cfg : Configuration) (v : Variant) (s : Sources) : BitVec 64 :=
  if (v.lineFor cfg).branch.isSome && (s .ShouldBranch).getLsbD 0 then
    branchForm.eval s else 0#64

/-- The next-PC correction of an exit row, $\mathrm{FallThroughPC}\oplus\mathrm{PCPlusImm}$
(`crates/binary-jolt-arith/src/decode.rs::BRANCH_FORM`). It is set when `ap` holds and the row has
`exit` set, and zero otherwise. Cost: at most one form. -/
def exitOutput (cfg : Configuration) (exit : Bool) (s : Sources) : BitVec 64 :=
  if cfg.ap && exit then branchForm.eval s else 0#64

/-- Whether an access of `width` bytes at byte offset `pos` crosses into the next word
(`crates/binary-jolt-arith/src/straddle.rs::straddles`). Cost: constant. -/
def straddles (width pos : Nat) : Bool := decide (pos < 8 ∧ 8 < pos + width)

/-- Control bit 3 of a row without straddle records. It is set under `zicclsm` at a byte offset
where the access of the decoded line `v.line` crosses a word
(`crates/binary-jolt-arith/src/decode.rs::CrossingControl`). Cost: one line lookup. -/
def crossingOutput (cfg : Configuration) (v : Variant) (s : Sources) : BitVec 64 :=
  match v.line.access with
  | some a => if cfg.zicclsm && straddles a.width ((s .Pos).toNat % 8) then 8#64 else 0#64
  | none => 0#64

/-- The decoded row's Exit word. Family mode and tag are metadata. -/
def BytecodeRow.exitSelector (cfg : Configuration) (row : BytecodeRow) : Bool :=
  cfg.ap && row.exit && row.variant.isSome

/-- Returns zero for every generated mask because each sets `cfg.hid` to false.
Rust's retired Capture used Variant source words 13 and 14
(`crates/binary-jolt-verifier/src/public/routes.rs::capture_weights`). The lookup takes
one flag test and at most two slot comparisons. -/
def captureWord (cfg : Configuration) (base : BaseWords) (slot : Nat) : BitVec 64 :=
  if cfg.hid then
    if slot = 9 then base.prevAddress else if slot = 10 then base.prevFT2 else 0#64
  else 0#64

/-- Expected outputs and controls for one decoded row at one valid position. -/
structure Decoded where
  rdExpected : BitVec 64
  nextPcExpected : BitVec 64
  storeInc : BitVec 64
  control : BitVec 64
  deriving DecidableEq, Repr

/-- The configured line and source words determine the local outputs. Under `zicclsm` the control
word omits `crossingOutput`, which the record argument cancels on a straddling access.
One-hot enforcement supplies the single-position premise to this model. -/
def BytecodeRow.outputs (cfg : Configuration) (row : BytecodeRow) (s : Sources) : Decoded :=
  match row.variant with
  | none => ⟨0#64, 0#64, 0#64, 1#64⟩
  | some v =>
    let l := v.lineFor cfg
    ⟨l.rdExpected.eval s ^^^ shiftOutput cfg v s ^^^ loadOutput cfg v s,
      l.nextPcExpected.eval s ^^^ branchOutput cfg v s ^^^ straddleOutput cfg v s ^^^
        exitOutput cfg row.exit s,
      storeInc cfg v s, l.control.eval s⟩

/-- The source words listed in the order of `Source.all`, with zero for a missing entry. -/
def sourcesOf (words : List (BitVec 64)) : Sources := fun src =>
  words.getD (Source.all.idxOf src) 0#64

/-- The composed outputs, with `crossingOutput` added to the control word, agree with
`Words::compute` on one-hot selector inputs. -/
def checkOutputs (cfg : Configuration) (exit : Bool) (variant : Option Variant)
    (words : List (BitVec 64)) (rd nextPc store control : BitVec 64) : Bool :=
  let row : BytecodeRow := ⟨exit, none, none, variant, 0#64, 0#64, 0#64, 0#64,
    0#8, 0#8, 0#8⟩
  let s := sourcesOf words
  let outputs := row.outputs cfg s
  let crossing := (variant.map (crossingOutput cfg · s)).getD 0#64
  outputs.rdExpected == rd && outputs.nextPcExpected == nextPc &&
    outputs.storeInc == store && (outputs.control ^^^ crossing) == control

/-- Checks the variant's line forms and its shift, configured load, base store and straddle
forms at the sources' position against Rust's values. `checkOutputs` exercises the configured
store form. -/
def check (cfg : Configuration) (words : List (BitVec 64)) (v : Variant) (values : List (BitVec 64))
    (shift load store straddle : BitVec 64) : Bool :=
  words.length == Source.all.length &&
  let s := sourcesOf words
  let l := v.lineFor cfg
  let pos := (s .Pos).toNat
  let kind := l.access.bind (·.kind)
  let shiftValue := (l.shift.map fun sh => Form.eval s ((shiftFormTable sh.kind).getD pos [])).getD 0#64
  let loadValue := (kind.map fun k => Form.eval s ((loadFormForTable cfg k).getD (pos % 8) [])).getD 0#64
  let storeValue := (kind.map fun k => Form.eval s ((storeFormTable k).getD (pos % 8) [])).getD 0#64
  let straddleValue := (kind.map fun k => Form.eval s ((straddleFormTable k).getD (pos % 8) [])).getD 0#64
  l.forms.map (Form.eval s) == values && shiftValue == shift && loadValue == load &&
    storeValue == store && straddleValue == straddle

/-- Every shift form of `kind` at positions `0..64` evaluates to Rust's values. -/
def checkShiftTable (words : List (BitVec 64)) (kind : ShiftKind) (values : List (BitVec 64)) :
    Bool :=
  let s := sourcesOf words
  (shiftFormTable kind).length == 64 && (shiftFormTable kind).map (Form.eval s) == values

/-- Checks the configured load, base store and straddle forms of `kind` at offsets 0 through 7
against Rust's values. `checkOutputs` exercises the configured store forms. -/
def checkAccessTable (cfg : Configuration) (words : List (BitVec 64)) (kind : AccessKind)
    (load store straddle : List (BitVec 64)) : Bool :=
  let s := sourcesOf words
  (loadFormForTable cfg kind).length == 8 && (storeFormTable kind).length == 8 &&
    (loadFormForTable cfg kind).map (Form.eval s) == load &&
    (storeFormTable kind).map (Form.eval s) == store &&
    (straddleFormTable kind).length == 8 && (straddleFormTable kind).map (Form.eval s) == straddle

/-- The variant's index and its line's shift (kind, amount), access (width, kind), branch
predicate and key kind agree with Rust's indices. An absent kind uses the enumeration's
length. The check uses one configured line lookup and a constant-time constructor index or the
`SUCCESS` index. It then searches the kind catalogues and `cfg.selector`, which are bounded, and
compares the shift amount form term by term when present. -/
def checkMetadata (cfg : Configuration) (v : Variant) (index : Nat)
    (shift : Option (Nat × Form)) (access : Option (Nat × Nat))
    (branch keys : Nat) (selector : Option Nat) : Bool :=
  let l := v.lineFor cfg
  let keyKind := match l.rails with
    | .compare k _ => KeyKind.all.idxOf k
    | .none | .adder .. | .and .. => KeyKind.all.length
  (if v == .SUCCESS then 50 else v.ctorIdx) == index &&
    l.shift.map (fun sh => (ShiftKind.all.idxOf sh.kind, sh.amount)) == shift &&
    l.access.map (fun a => (a.width, (a.kind.map AccessKind.all.idxOf).getD AccessKind.all.length))
      == access &&
    (l.branch.map BranchCondition.all.idxOf).getD BranchCondition.all.length == branch &&
    keyKind == keys && cfg.selector v == selector

/-! ## Configuration-independent parts of a line

A configuration changes a variant's alignment and access routing. Its rails, expected rd and
next-PC forms, and branch condition are those of the base line. -/

/-- The configuration leaves the rails of a line unchanged. -/
theorem Variant.lineFor_rails (cfg : Configuration) (v : Variant) :
    (v.lineFor cfg).rails = v.line.rails := by
  unfold Variant.lineFor
  cases cfg.zicclsm <;> cases cfg.ap <;> cases v <;> rfl

/-- The configuration leaves the expected `rd` form of a line unchanged. -/
theorem Variant.lineFor_rdExpected (cfg : Configuration) (v : Variant) :
    (v.lineFor cfg).rdExpected = v.line.rdExpected := by
  unfold Variant.lineFor
  cases cfg.zicclsm <;> cases cfg.ap <;> cases v <;> rfl

/-- The configuration leaves the expected next-PC form of a line unchanged. -/
theorem Variant.lineFor_nextPcExpected (cfg : Configuration) (v : Variant) :
    (v.lineFor cfg).nextPcExpected = v.line.nextPcExpected := by
  unfold Variant.lineFor
  cases cfg.zicclsm <;> cases cfg.ap <;> cases v <;> rfl

/-- The configuration leaves the branch condition of a line unchanged. -/
theorem Variant.lineFor_branch (cfg : Configuration) (v : Variant) :
    (v.lineFor cfg).branch = v.line.branch := by
  unfold Variant.lineFor
  cases cfg.zicclsm <;> cases cfg.ap <;> cases v <;> rfl

/-- A variant without a memory access has none in any configuration. -/
theorem Variant.lineFor_no_access (cfg : Configuration) (v : Variant) (h : v.line.access = none) :
    (v.lineFor cfg).access = none := by
  have sameAccess : (v.lineFor cfg).access.isNone = v.line.access.isNone := by
    unfold Variant.lineFor
    cases cfg.zicclsm <;> cases cfg.ap <;> cases v <;> rfl
  exact Option.isNone_iff_eq_none.mp (sameAccess.trans (Option.isNone_iff_eq_none.mpr h))

/-- A variant without a memory access has no straddle correction. -/
theorem straddleOutput_of_no_access (cfg : Configuration) (v : Variant) (s : Sources)
    (h : v.line.access = none) : straddleOutput cfg v s = 0#64 := by
  simp [straddleOutput, Variant.lineFor_no_access cfg v h]

end BinaryJoltQed.Bytecode
