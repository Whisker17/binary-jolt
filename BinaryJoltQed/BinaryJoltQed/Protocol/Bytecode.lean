import BinaryJoltQed.Bytecode.Flags
import BinaryJoltQed.Protocol.Defs.Bytecode
import BinaryJoltQed.Protocol.Tables

/-!
# The packed public bytecode sheet

This module defines the packed public bytecode sheet that the bytecode lookup reads (`packedSheet`).
It states the identities that `Semantics` assumes of the public bytecode rows (`RowsEncoded`). It
also gives the typed slots of the four kind factors that the bytecode folds read (`KindFactor`). The
lane layout and the `Pair` lane come from `Protocol/Defs/Bytecode.lean`. Here the sheet stores
`rowPair` at `pairLane` under `xgf128`, and `rowPair_iff` equates that bit with `Full.pairAt`.
`Constraints.lean` and `Semantics.lean` import this file: `Semantics` reads the static openings from
`packedSheet` and takes `RowsEncoded` as a premise of its evaluation context.
-/

namespace BinaryJoltQed.Protocol

open Tables (PublicRows)
open BinaryJoltQed.Bytecode (Configuration Variant)

section Sheet

variable {a b : ℕ}

/-! ## Rows and lanes of a configuration

Each definition in `Configured` takes the configuration `cfg` that Rust's codec is built for
(`crates/binary-jolt-arith/src/codec.rs::Codec::for_configuration`). The RV64I definitions after
them are these at `Configuration.rv64i`. -/

namespace Configured

/-- Whether the configured line of `v` has an access, `line_for(cfg).access.is_some()`
(`crates/binary-jolt-arith/src/variant.rs::Variant::line_for`). Cost: one line lookup. -/
def hasAccess (cfg : Configuration) (v : Variant) : Bool := (v.lineFor cfg).access.isSome

/-- The shift kind digit of `v`, `kind_digit(v, Shift)`
(`crates/binary-jolt-arith/src/configuration.rs::Configuration::kind_digit`). Cost: one line lookup
and one scan of the shift-kind catalogue. -/
def shiftDigit (cfg : Configuration) (v : Variant) : Option ℕ :=
  (v.lineFor cfg).shift.map fun s => Bytecode.ShiftKind.all.idxOf s.kind

/-- The access kind digit of `v`, `kind_digit(v, Access)`: the dense access selector of its access
kind (`crates/binary-jolt-arith/src/configuration.rs::Configuration::kind_digit`). Cost: one line
lookup and one `Configuration.accessSelector` (two 64-entry mask lookups and two scans of at most 14
kinds). -/
def accessDigit (cfg : Configuration) (v : Variant) : Option ℕ :=
  ((v.lineFor cfg).access.bind (·.kind)).bind cfg.accessSelector

/-- The key kind digit of `v`, `kind_digit(v, Key)`, the keys of its compare rails
(`crates/binary-jolt-arith/src/configuration.rs::Configuration::kind_digit`,
`crates/binary-jolt-arith/src/variant.rs::Variant::key_kind`). Cost: one line lookup and one scan of
the key-kind catalogue. -/
def keyDigit (cfg : Configuration) (v : Variant) : Option ℕ :=
  match (v.lineFor cfg).rails with
  | .compare k _ => some (Bytecode.KeyKind.all.idxOf k)
  | .none | .adder .. | .and .. => none

/-- Whether `v` is a conditional branch, `kind_digit(v, Branch)`
(`crates/binary-jolt-arith/src/configuration.rs::Configuration::kind_digit`). Cost: one line lookup.
-/
def isBranch (cfg : Configuration) (v : Variant) : Bool := (v.lineFor cfg).branch.isSome

/-- Whether `v` names a store access kind, `Variant::is_store`
(`crates/binary-jolt-arith/src/variant.rs::Variant::is_store`,
`crates/binary-jolt-arith/src/variant.rs::AccessKind::is_store`). It takes one line lookup and a
constant-time match on the optional access kind. -/
def isStore (cfg : Configuration) (v : Variant) : Bool :=
  match (v.lineFor cfg).access.bind (·.kind) with
  | some .SB | some .SH | some .SW | some .SD => true
  | _ => false

end Configured

/-- The high word of a 64-bit word. -/
def highWord (w : BitVec 64) : BitVec 32 := (w >>> 32).setWidth 32

/-- The high immediate word $U$ of an access row. It is the high word of $-2048$ minus the lowest
RAM byte address `lowestAddress` (Rust `lowest_address`), and the wrapped word is $U+1$
(`Codec::for_configuration`, `crates/binary-jolt-arith/src/codec.rs::Codec::for_configuration`). -/
def upperWord (lowestAddress : BitVec 64) : BitVec 32 := highWord (0#64 - 2048#64 - lowestAddress)

/-- The `PCImm` high word $W_d=H-1+d$ at window position `d`, with $H$ the high word of
$\mathrm{pc}_{\rm base}$ (`Codec::pc_plus_imm_high_words`,
`crates/binary-jolt-arith/src/codec.rs::Codec::pc_plus_imm_high_words`). -/
def pcWindow (pcBase : BitVec 64) (d : ℕ) : BitVec 32 :=
  highWord pcBase - 1#32 + BitVec.ofNat 32 d

/-- Whether a term list reads the source `PCPlusImm`. -/
def readsPcImm (f : Bytecode.Form) : Bool := f.any (·.source == .PCPlusImm)

namespace Configured

/-- Whether a relation reads the target `PCPlusImm` of a valid row of variant `v`. This holds when
the line has a branch form, or when one of its rails, `rd_expected`, `next_pc_expected` or control
terms reads `PCPlusImm`. These are the branch test and the form scan of `Codec::reads_pc_plus_imm`
(`crates/binary-jolt-arith/src/codec.rs::Codec::reads_pc_plus_imm`). `readsTarget` therefore models
that function on rows with `exit` clear. That function is also true on a row with `exit` set.
`PublicRows` holds no such row, and `Codec::check_line`
(`crates/binary-jolt-arith/src/codec.rs::Codec::check_line`) rejects such a row unless `cfg.ap`
holds. Cost: one line lookup and one scan of each of the line's forms, whose lengths the fixed line
table bounds. -/
def readsTarget (cfg : Configuration) (v : Variant) : Bool :=
  let line := v.lineFor cfg
  let rails := match line.rails with
    | .none => false
    | .adder l r s => readsPcImm l || readsPcImm r || readsPcImm s
    | .and l r o => readsPcImm l || readsPcImm r || readsPcImm o
    | .compare k lt => readsPcImm k.keys.1 || readsPcImm k.keys.2 || readsPcImm lt
  line.branch.isSome || rails || readsPcImm line.rdExpected || readsPcImm line.nextPcExpected ||
    readsPcImm line.control

/-- `readsTarget` reads only `zicclsm` and `ap`. -/
theorem readsTarget_eq_withFlags (cfg : Configuration) :
    readsTarget cfg = readsTarget (.withFlags cfg.zicclsm cfg.ap) := by
  funext v
  unfold readsTarget
  rw [Variant.lineFor_eq_withFlags cfg v]

/-- In a configuration without `ap`, the variants that read their target are the six branches,
`JAL`, `AUIPC` and `JAL_X0`. These are the variants for which `Rv64i.sourceRow` stores
$\mathrm{pc}+\mathrm{imm}$ (`Bytecode/Row.lean`). -/
theorem readsTarget_variants (cfg : Configuration) (hap : cfg.ap = false) :
    cfg.variants.filter (readsTarget cfg) =
      [.BEQ, .BNE, .BLT, .BGE, .BLTU, .BGEU, .JAL, .AUIPC, .JAL_X0] := by
  rw [readsTarget_eq_withFlags, Configuration.variants_eq, hap]
  cases cfg.zicclsm <;> cases cfg.adv <;> decide

/-- Whether bytecode row `k` selects a variant with an access (`hasAccess`). Cost: at most 64
selector positions, each one `variantAt` and at most one `hasAccess`. -/
def rowAccess (cfg : Configuration) (pub : PublicRows a b) (k : Fin (2 ^ b)) : Bool :=
  (List.finRange (2 ^ 6)).any fun q => pub.variant k q && (variantAt cfg q.val).any (hasAccess cfg)

/-- The `Pair` lane is lane `variantCount cfg + 162` when `ap` is off and the next lane when it
holds. `LaneLayout::new` places it after the `Exit` range
(`crates/binary-jolt-arith/src/lanes.rs::LaneLayout::new`). -/
theorem pairLane_eq (cfg : Configuration) : pairLane cfg = variantCount cfg + 162 + cfg.ap.toNat :=
  rfl

/-- The layout ends one past the `Pair` lane when `xgf128` holds, and at `pairLane` otherwise.
This is `LaneLayout::used` (`crates/binary-jolt-arith/src/lanes.rs::LaneLayout::used`), the end of
the `Pair` range. -/
theorem laneLayout_stop (cfg : Configuration) :
    (laneLayout cfg).stop = pairLane cfg + cfg.xgf128.toNat :=
  rfl

/-- Without `xgf128` the layout has an empty `Pair` range and ends after the `Exit` range, as in
`crates/binary-jolt-arith/src/lanes.rs::LaneLayout::new`. -/
theorem laneLayout_of_not_xgf128 (cfg : Configuration) (disabled : cfg.xgf128 = false) :
    laneLayout cfg =
      { rs1 := variantCount cfg, rs2 := variantCount cfg + 31, rd := variantCount cfg + 62,
        immLow := variantCount cfg + 93, signNonmem := variantCount cfg + 125,
        memUpperWrap := variantCount cfg + 126, pcImmLow := variantCount cfg + 127,
        pcImmHigh := variantCount cfg + 159, exit := variantCount cfg + 162,
        stop := variantCount cfg + 162 + cfg.ap.toNat } := by
  simp [laneLayout, disabled]

/-- The variant count is the length of the configuration's dense variant list
(`crates/binary-jolt-arith/src/configuration.rs::Configuration::variant_count`). -/
theorem variantCount_eq (cfg : Configuration) : variantCount cfg = cfg.variants.length := by
  rw [variantCount, Configuration.variants_length]

/-- Every configuration has at most 46 dense variants. -/
theorem variantCount_le (cfg : Configuration) : variantCount cfg ≤ 46 := by
  unfold variantCount
  cases cfg.adv <;> decide

/-- The `Pair` lane is a lane of the 256-lane sheet that
`crates/binary-jolt-arith/src/codec.rs::Codec::encode` writes. -/
theorem pairLane_lt (cfg : Configuration) : pairLane cfg < 256 := by
  have := variantCount_le cfg
  have := Bool.toNat_le cfg.ap
  rw [pairLane_eq]
  omega

/-- The packed public bytecode sheet of `cfg`: bit `y` of row `k`, at the lanes of `laneLayout cfg`.
An invalid row is zero. A valid row sets its variant's selector lane and the `rs1`, `rs2` and `rd`
indicators of names 1 to 31. It holds the low immediate word and `sign_nonmem`, which is immediate
bit 31 on a row without access. It holds `mem_upper_wrap`, set on an access row whose high
immediate word is $U+1$ (`upperWord`). It holds the low `PCImm` word and the `PCImm` window flags of
positions $d=1,2,3$ (`pcWindow`). When `xgf128` holds, the `Pair` lane (`pairLane`) holds `rowPair`.
The `Exit` lane and the lanes after the layout read `false`, since `PublicRows` holds no `exit` bit.
The correspondence with Rust holds for normalized rows that `Codec::encode`
(`crates/binary-jolt-arith/src/codec.rs::Codec::encode`) accepts for `cfg` with `exit` false. For
them this is the row that `encode` writes. `Tests/Protocol/Configured/Bytecode.lean` checks it on
every bit of one table for each of masks 1, 2 and 3. The offsets are written as `variantCount cfg`
plus constants, which are the fields of `laneLayout cfg` by its definition. Cost: one
`variantCount` and the `Configuration.xgf128` and `Configuration.ap` lookups. Then at most one
`rowAccess` or one `rowPair`, each a scan of at most 64 selector positions, and a constant number
of word operations. -/
def packedSheet (cfg : Configuration) (lowestAddress : BitVec 64) (pub : PublicRows a b)
    (k : Fin (2 ^ b)) (y : Fin 256) : Bool :=
  let n := variantCount cfg
  pub.valid k &&
    if h1 : y.val < n then
      pub.variant k ⟨y.val, by have := variantCount_le cfg; simp only [Nat.reducePow]; omega⟩
    else if h2 : y.val < n + 31 then pub.rs1Ra k ⟨y.val - (n - 1), by simp only [Nat.reducePow]; omega⟩
    else if h3 : y.val < n + 62 then pub.rs2Ra k ⟨y.val - (n + 30), by simp only [Nat.reducePow]; omega⟩
    else if h4 : y.val < n + 93 then pub.rdWa k ⟨y.val - (n + 61), by simp only [Nat.reducePow]; omega⟩
    else if y.val < n + 125 then (pub.imm k).getLsbD (y.val - (n + 93))
    else if y.val = n + 125 then !rowAccess cfg pub k && (pub.imm k).getLsbD 31
    else if y.val = n + 126 then
      rowAccess cfg pub k && highWord (pub.imm k) == upperWord lowestAddress + 1#32
    else if y.val < n + 159 then (pub.pcImm k).getLsbD (y.val - (n + 127))
    else if y.val < n + 162 then highWord (pub.pcImm k) == pcWindow pub.pcBase (y.val - (n + 158))
    else if cfg.xgf128 = true ∧ y.val = n + 162 + cfg.ap.toNat then rowPair cfg pub k
    else false

/-- Without `xgf128` the sheet has no `Pair` lane. Every lane from the `Exit` lane on reads `false`,
and the other lanes are those of `packedSheet`. This matches
`crates/binary-jolt-arith/src/codec.rs::Codec::encode`, which writes the `Pair` lane only under
`xgf128`. -/
theorem packedSheet_of_not_xgf128 (cfg : Configuration) (lowestAddress : BitVec 64)
    (pub : PublicRows a b) (k : Fin (2 ^ b)) (y : Fin 256) (disabled : cfg.xgf128 = false) :
    packedSheet cfg lowestAddress pub k y =
      let n := variantCount cfg
      (pub.valid k &&
        if h1 : y.val < n then
          pub.variant k ⟨y.val, by have := variantCount_le cfg; simp only [Nat.reducePow]; omega⟩
        else if h2 : y.val < n + 31 then
          pub.rs1Ra k ⟨y.val - (n - 1), by simp only [Nat.reducePow]; omega⟩
        else if h3 : y.val < n + 62 then
          pub.rs2Ra k ⟨y.val - (n + 30), by simp only [Nat.reducePow]; omega⟩
        else if h4 : y.val < n + 93 then
          pub.rdWa k ⟨y.val - (n + 61), by simp only [Nat.reducePow]; omega⟩
        else if y.val < n + 125 then (pub.imm k).getLsbD (y.val - (n + 93))
        else if y.val = n + 125 then !rowAccess cfg pub k && (pub.imm k).getLsbD 31
        else if y.val = n + 126 then
          rowAccess cfg pub k && highWord (pub.imm k) == upperWord lowestAddress + 1#32
        else if y.val < n + 159 then (pub.pcImm k).getLsbD (y.val - (n + 127))
        else if y.val < n + 162 then
          highWord (pub.pcImm k) == pcWindow pub.pcBase (y.val - (n + 158))
        else false) := by
  simp only [packedSheet, disabled, Bool.false_eq_true, false_and, ↓reduceIte]

/-- In every configuration, lane `pairLane cfg` of row `k` is `rowPair`. Under `xgf128` it is the
`Pair` lane that `crates/binary-jolt-arith/src/codec.rs::Codec::encode` writes. Otherwise it is the
first unused lane, and both sides are `false`. -/
theorem packedSheet_pairLane (cfg : Configuration) (lowestAddress : BitVec 64)
    (pub : PublicRows a b) (k : Fin (2 ^ b)) (y : Fin 256) (lane : y.val = pairLane cfg) :
    packedSheet cfg lowestAddress pub k y = rowPair cfg pub k := by
  have hap := Bool.toNat_le cfg.ap
  rw [pairLane_eq] at lane
  unfold packedSheet
  dsimp only
  split_ifs <;> first | omega | simp_all [rowPair]

end Configured

/-! ## RV64I

The RV64I sheet: each definition is its `Configured` counterpart at `Configuration.rv64i`, and an
`_eq` lemma gives its body at RV64I. A line lookup is a constant-time table lookup. -/

/-- The dense `rv64i` variant at selector position `q` (`Configured.variantAt`). Cost: one mask
lookup (`Configuration.variants`) and an index walk of at most 45 cells. -/
def variantAt (q : ℕ) : Option Variant := Configured.variantAt .rv64i q

/-- Whether the `rv64i` line of `v` has an access. Cost: one line lookup. -/
def hasAccess (v : Variant) : Bool := Configured.hasAccess .rv64i v

/-- The `rv64i` shift kind digit of `v`. Cost: one line lookup and one scan of the shift-kind
catalogue. -/
def shiftDigit (v : Variant) : Option ℕ := Configured.shiftDigit .rv64i v

/-- The `rv64i` access kind digit of `v`. Cost: one line lookup and one
`Configuration.accessSelector` (two mask lookups and two scans of at most 11 kinds). -/
def accessDigit (v : Variant) : Option ℕ := Configured.accessDigit .rv64i v

/-- The `rv64i` key kind digit of `v`. Cost: one line lookup and one scan of the key-kind
catalogue. -/
def keyDigit (v : Variant) : Option ℕ := Configured.keyDigit .rv64i v

/-- Whether `v` is a conditional branch in `rv64i`. Cost: one line lookup. -/
def isBranch (v : Variant) : Bool := Configured.isBranch .rv64i v

/-- Whether `v` names a store access kind in `rv64i`. Cost: one line lookup and a constant-time
match. -/
def isStore (v : Variant) : Bool := Configured.isStore .rv64i v

/-- Whether a relation reads the target `PCPlusImm` of a valid `rv64i` row of variant `v`
(`Configured.readsTarget`). Cost: one line lookup and one scan of each of the line's forms. -/
def readsTarget (v : Variant) : Bool := Configured.readsTarget .rv64i v

/-- The `rv64i` variants that read their target. -/
theorem readsTarget_variants :
    Configuration.rv64i.variants.filter readsTarget =
      [.BEQ, .BNE, .BLT, .BGE, .BLTU, .BGEU, .JAL, .AUIPC, .JAL_X0] :=
  Configured.readsTarget_variants .rv64i rfl

/-- Whether bytecode row `k` selects a variant with an access (`hasAccess`). Cost: at most 64
selector positions, each one `variantAt` and at most one `hasAccess`. -/
def rowAccess (pub : PublicRows a b) (k : Fin (2 ^ b)) : Bool := Configured.rowAccess .rv64i pub k

/-- The packed public bytecode sheet for `rv64i` (`Configured.packedSheet`). `rv64i` is the
configuration with no add-on bit set
(`crates/binary-jolt-arith/src/configuration.rs::Configuration::RV64I`). It therefore has 45
variants and no `Exit` lane (`configuration.rs::Configuration::variant_count`,
`configuration/port.rs::Configuration::ap`). Lanes 0–44 are the variant selector. Lanes 45–75,
76–106 and 107–137 are the `rs1`, `rs2` and `rd` indicators of names 1–31. Lanes 138–169 hold the
low immediate word, 170 is `sign_nonmem` and 171 is `mem_upper_wrap`. Lanes 172–203 hold the low
`PCImm` word, 204–206 are the `PCImm` window lanes and 207–255 are unused (`packedSheet_eq`). Cost:
one `variantCount` (one mask lookup), at most one `rowAccess`, and a constant number of word
operations. -/
def packedSheet (lowestAddress : BitVec 64) (pub : PublicRows a b) (k : Fin (2 ^ b)) (y : Fin 256) :
    Bool :=
  Configured.packedSheet .rv64i lowestAddress pub k y

/-- The `rv64i` dense variant at position `q` is entry `q` of its variant list. -/
theorem variantAt_eq (q : ℕ) : variantAt q = Configuration.rv64i.variants[q]? := rfl

/-- `hasAccess` at `rv64i` is the access test of the `rv64i` line. -/
theorem hasAccess_eq (v : Variant) : hasAccess v = (v.lineFor .rv64i).access.isSome := rfl

/-- `shiftDigit` at `rv64i` is the shift kind index of the `rv64i` line. -/
theorem shiftDigit_eq (v : Variant) :
    shiftDigit v = (v.lineFor .rv64i).shift.map fun s => Bytecode.ShiftKind.all.idxOf s.kind := rfl

/-- `accessDigit` at `rv64i` is the dense `rv64i` selector of the line's access kind. -/
theorem accessDigit_eq (v : Variant) :
    accessDigit v =
      ((v.lineFor .rv64i).access.bind (·.kind)).bind Configuration.rv64i.accessSelector := rfl

/-- `keyDigit` at `rv64i` is the key kind index of the compare rails of the `rv64i` line. -/
theorem keyDigit_eq (v : Variant) :
    keyDigit v = match (v.lineFor .rv64i).rails with
      | .compare k _ => some (Bytecode.KeyKind.all.idxOf k)
      | .none | .adder .. | .and .. => none := rfl

/-- `isBranch` at `rv64i` is the branch test of the `rv64i` line. -/
theorem isBranch_eq (v : Variant) : isBranch v = (v.lineFor .rv64i).branch.isSome := rfl

/-- `isStore` at `rv64i` is the store test of the `rv64i` line's access kind. -/
theorem isStore_eq (v : Variant) :
    isStore v = match (v.lineFor .rv64i).access.bind (·.kind) with
      | some .SB | some .SH | some .SW | some .SD => true
      | _ => false := rfl

/-- `rowAccess` at `rv64i` scans the 64 selector positions with the `rv64i` access test. -/
theorem rowAccess_eq (pub : PublicRows a b) (k : Fin (2 ^ b)) :
    rowAccess pub k =
      (List.finRange (2 ^ 6)).any fun q => pub.variant k q && (variantAt q.val).any hasAccess := rfl

/-- `rv64i` has 45 dense variants
(`crates/binary-jolt-arith/src/configuration.rs::Configuration::variant_count`). -/
theorem variantCount_rv64i : Configured.variantCount .rv64i = 45 := rfl

/-- The `rv64i` lane layout: the offsets 45, 76, 107, 138, 170, 171, 172, 204 and 207. -/
theorem laneLayout_rv64i :
    Configured.laneLayout .rv64i = ⟨45, 76, 107, 138, 170, 171, 172, 204, 207, 207⟩ := rfl

/-- The `rv64i` sheet at its literal lane offsets. -/
theorem packedSheet_eq (lowestAddress : BitVec 64) (pub : PublicRows a b) (k : Fin (2 ^ b))
    (y : Fin 256) :
    packedSheet lowestAddress pub k y =
      (pub.valid k &&
        if h : y.val < 45 then pub.variant k ⟨y.val, by simp only [Nat.reducePow]; omega⟩
        else if h : y.val < 76 then pub.rs1Ra k ⟨y.val - 44, by simp only [Nat.reducePow]; omega⟩
        else if h : y.val < 107 then pub.rs2Ra k ⟨y.val - 75, by simp only [Nat.reducePow]; omega⟩
        else if h : y.val < 138 then pub.rdWa k ⟨y.val - 106, by simp only [Nat.reducePow]; omega⟩
        else if y.val < 170 then (pub.imm k).getLsbD (y.val - 138)
        else if y.val = 170 then !rowAccess pub k && (pub.imm k).getLsbD 31
        else if y.val = 171 then
          rowAccess pub k && highWord (pub.imm k) == upperWord lowestAddress + 1#32
        else if y.val < 204 then (pub.pcImm k).getLsbD (y.val - 172)
        else if y.val < 207 then highWord (pub.pcImm k) == pcWindow pub.pcBase (y.val - 203)
        else false) := by
  unfold packedSheet Configured.packedSheet
  simp only [variantCount_rv64i, Nat.reduceAdd, Nat.reduceSub]
  rfl

/-- The identities that `Semantics` assumes of the public bytecode rows, a premise of `EvalContext`
(`EvalContext.encoded`). An invalid row is zero in every bytecode field (`invalid`). A valid row
selects one dense variant, whose digits are its kind, branch and store fields (`kinds`). Its
immediate is in the access window or sign-extended (`kinds`). It names one register each for
`rs1`, `rs2` and `rd` (`registers`). It has its canonical target as `PCImm` (`target`) and the high
`PCImm` word in the window (`window`). Under these identities the readers of
`Protocol/SheetReading.lean` recover the fields of a row from its packed sheet row
(`sheetReading_valid` to `sheetReading_pcImm`). These are the variant, kind, branch, store,
register, immediate and `PCImm` fields. `foldsFromColumns_spec`
(`Verifier/Stages/Memory/Bytecode/Folds.lean`) equates the RV64I bytecode folds computed from the
sheet columns with those of the rows. Rust computes the five folds from the column evaluations
(`crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeWeights::from_columns`).
-/
structure RowsEncoded (lowestAddress : BitVec 64) (pub : PublicRows a b) : Prop where
  /-- An invalid row is zero in every field but the geometric PC and FT. -/
  invalid : ∀ k, pub.valid k = false →
    (∀ q, pub.variant k q = false) ∧ (∀ s, pub.shiftKind k s = false) ∧
    (∀ s, pub.accessKind k s = false) ∧ (∀ s, pub.keyKind k s = false) ∧
    pub.branch k = false ∧ pub.store k = false ∧ (∀ u, pub.rs1Ra k u = false) ∧
    (∀ u, pub.rs2Ra k u = false) ∧ (∀ u, pub.rdWa k u = false) ∧ pub.imm k = 0 ∧
    pub.pcImm k = 0
  /-- A valid row selects one dense variant `v`, and its kind, branch and store fields are the
  digits of `v`. Its immediate is in the access window of `v` or sign-extended. -/
  kinds : ∀ k, pub.valid k = true → ∃ (q : Fin (2 ^ 6)) (v : Variant), variantAt q.val = some v ∧
    (∀ q', pub.variant k q' = decide (q' = q)) ∧
    (∀ s, pub.shiftKind k s = decide (shiftDigit v = some s.val)) ∧
    (∀ s, pub.accessKind k s = decide (accessDigit v = some s.val)) ∧
    (∀ s, pub.keyKind k s = decide (keyDigit v = some s.val)) ∧
    pub.branch k = isBranch v ∧ pub.store k = isStore v ∧
    (hasAccess v = true → (pub.imm k + lowestAddress + 2048#64).toNat < 4096 ∧
      (highWord (pub.imm k) = upperWord lowestAddress ∨
        highWord (pub.imm k) = upperWord lowestAddress + 1#32)) ∧
    (hasAccess v = false → pub.imm k = ((pub.imm k).setWidth 32).signExtend 64)
  /-- A valid row names one register each for `rs1`, `rs2` and `rd`. -/
  registers : ∀ k, pub.valid k = true → ∃ r₁ r₂ rd : Fin (2 ^ 5),
    (∀ u, pub.rs1Ra k u = decide (u = r₁)) ∧ (∀ u, pub.rs2Ra k u = decide (u = r₂)) ∧
    (∀ u, pub.rdWa k u = decide (u = rd))
  /-- `PCImm` of a valid row is $\mathrm{pc}_k+\mathrm{imm}_k$ (modulo $2^{64}$) if the row's
  variant reads it (`readsTarget`), and $\mathrm{pc}_k$ otherwise. -/
  target : ∀ k q, pub.valid k = true → pub.variant k q = true →
    pub.pcImm k = if (variantAt q.val).any readsTarget then pub.pc k + pub.imm k else pub.pc k
  /-- The high `PCImm` word of a valid row is in the codec window. That is one of the four words of
  `Codec::pc_plus_imm_high_words`
  (`crates/binary-jolt-arith/src/codec.rs::Codec::pc_plus_imm_high_words`). Outside it
  `Codec::encode` (`crates/binary-jolt-arith/src/codec.rs::Codec::encode`) fails with
  `CodecError::PcPlusImmWindow`. `target` implies it only when the table spans at most $2^{32}$
  bytes. Rust asserts at compile time that `Configuration::max_log_bytecode`
  (`crates/binary-jolt-arith/src/configuration.rs::Configuration::max_log_bytecode`) is at most 30.
  It checks every mask in an unnamed `const _` block that the doc of `Codec::pc_plus_imm_high_words`
  (`crates/binary-jolt-arith/src/codec.rs::Codec::pc_plus_imm_high_words`) names. `RowsEncoded` records the window property separately from
  `target`. -/
  window : ∀ k, pub.valid k = true → ∃ d : Fin 4,
    highWord (pub.pcImm k) = pcWindow pub.pcBase d.val

/-- `RowsEncoded` for the configuration `cfg`: the same fields, with the digits, the access test and
the target test of `cfg`. `rowsEncoded_iff` equates the two at `Configuration.rv64i`. When `cfg.ap`
holds, `target` excludes rows that Rust's codec accepts. `Codec::reads_pc_plus_imm`
(`crates/binary-jolt-arith/src/codec.rs::Codec::reads_pc_plus_imm`) is true on a row with `exit`
set. `Codec::check_line` (`crates/binary-jolt-arith/src/codec.rs::Codec::check_line`) accepts `exit`
on a straight line. Under mask 8, a `NOOP` row with `exit` set and $\mathrm{PCImm}\ne\mathrm{pc}$
therefore passes `Codec::encode` but not `target`. `PublicRows` has no `exit` bit.
Mask 8 lies outside the configured theorems (`docs/trust.md`). -/
structure Configured.RowsEncoded (cfg : Configuration) (lowestAddress : BitVec 64)
    (pub : PublicRows a b) : Prop where
  invalid : ∀ k, pub.valid k = false →
    (∀ q, pub.variant k q = false) ∧ (∀ s, pub.shiftKind k s = false) ∧
    (∀ s, pub.accessKind k s = false) ∧ (∀ s, pub.keyKind k s = false) ∧
    pub.branch k = false ∧ pub.store k = false ∧ (∀ u, pub.rs1Ra k u = false) ∧
    (∀ u, pub.rs2Ra k u = false) ∧ (∀ u, pub.rdWa k u = false) ∧ pub.imm k = 0 ∧
    pub.pcImm k = 0
  kinds : ∀ k, pub.valid k = true → ∃ (q : Fin (2 ^ 6)) (v : Variant),
    variantAt cfg q.val = some v ∧
    (∀ q', pub.variant k q' = decide (q' = q)) ∧
    (∀ s, pub.shiftKind k s = decide (shiftDigit cfg v = some s.val)) ∧
    (∀ s, pub.accessKind k s = decide (accessDigit cfg v = some s.val)) ∧
    (∀ s, pub.keyKind k s = decide (keyDigit cfg v = some s.val)) ∧
    pub.branch k = isBranch cfg v ∧ pub.store k = isStore cfg v ∧
    (hasAccess cfg v = true → (pub.imm k + lowestAddress + 2048#64).toNat < 4096 ∧
      (highWord (pub.imm k) = upperWord lowestAddress ∨
        highWord (pub.imm k) = upperWord lowestAddress + 1#32)) ∧
    (hasAccess cfg v = false → pub.imm k = ((pub.imm k).setWidth 32).signExtend 64)
  registers : ∀ k, pub.valid k = true → ∃ r₁ r₂ rd : Fin (2 ^ 5),
    (∀ u, pub.rs1Ra k u = decide (u = r₁)) ∧ (∀ u, pub.rs2Ra k u = decide (u = r₂)) ∧
    (∀ u, pub.rdWa k u = decide (u = rd))
  target : ∀ k q, pub.valid k = true → pub.variant k q = true →
    pub.pcImm k =
      if (variantAt cfg q.val).any (readsTarget cfg) then pub.pc k + pub.imm k else pub.pc k
  window : ∀ k, pub.valid k = true → ∃ d : Fin 4,
    highWord (pub.pcImm k) = pcWindow pub.pcBase d.val

/-- `RowsEncoded` is `Configured.RowsEncoded` at `Configuration.rv64i`. -/
theorem rowsEncoded_iff (lowestAddress : BitVec 64) (pub : PublicRows a b) :
    RowsEncoded lowestAddress pub ↔ Configured.RowsEncoded .rv64i lowestAddress pub :=
  ⟨fun ⟨h₁, h₂, h₃, h₄, h₅⟩ => ⟨h₁, h₂, h₃, h₄, h₅⟩, fun ⟨h₁, h₂, h₃, h₄, h₅⟩ => ⟨h₁, h₂, h₃, h₄, h₅⟩⟩

end Sheet

/-! ## The kind factors of the bytecode folds -/

/-- The four selector factors whose public kind fields enter the bytecode router fold. Each is
read at the slots that Rust's `factor_slots(router, factor)` returns
(`crates/binary-jolt-verifier/src/public/routes.rs::factor_slots_for`,
`crates/binary-jolt-verifier/src/public/routes.rs::factor_slots`), as `BytecodeReadPoints::new` does
for `q_variant`, `q_shift`, `q_access` and `q_key`
(`public/bytecode.rs::BytecodeReadPoints::configured`). -/
inductive KindFactor
  /-- `factor_slots(Variant, Variant)`. -/
  | variant
  /-- `factor_slots(Shift, ShiftKind)`. -/
  | shiftKind
  /-- `factor_slots(Memory, AccessKind)`. -/
  | accessKind
  /-- `factor_slots(Compare, KeyKind)`. -/
  | keyKind
  deriving DecidableEq, Repr

namespace KindFactor

/-- The router whose selector projection holds the factor. -/
def router : KindFactor → Tables.LaneRouter
  | .variant => .variant
  | .shiftKind => .shift
  | .accessKind => .memory
  | .keyKind => .compare

/-- The position of the factor's first bit in its router's selector projection
(`Tables.LaneRouter.selectSlot`). The projection lists the factors in Rust's source-list order,
with the `Pos` digits first. Variant comes first, ShiftKind after
$\mathrm{Pos}_0\mathrm{Pos}_1$, AccessKind after $\mathrm{Pos}_0$, KeyKind after
$\mathrm{Pos}_0\mathrm{Pos}_1$ (`RouterSlots::new`,
`public/routes.rs::RouterSlots::new`). These are the offsets at which `Tables.select` slices its
selector index. -/
def offset : KindFactor → ℕ
  | .variant => 0
  | .shiftKind => 6
  | .accessKind => 3
  | .keyKind => 6

/-- The number of bits of the factor: 6, 3, 4 and 3 (Rust `factor_bits`). -/
def bits : KindFactor → ℕ
  | .variant => 6
  | .shiftKind => 3
  | .accessKind => 4
  | .keyKind => 3

/-- Each factor lies inside its router's selector projection. -/
theorem fits (f : KindFactor) : f.offset + f.bits ≤ f.router.selectBits := by
  cases f <;> decide

/-- The slot of each bit of the factor, read from the shared typed slot map
`Tables.LaneRouter.selectSlot`. -/
def slot (f : KindFactor) (i : Fin f.bits) : Fin 17 :=
  f.router.selectSlot ⟨f.offset + i.val, by have := f.fits; omega⟩

end KindFactor

end BinaryJoltQed.Protocol

namespace BinaryJoltQed.Full

open BinaryJoltQed.Bytecode (Configuration)

/-- Without `xgf128` no row is a `Pair` row. In Rust, `Mode::Gf` is admitted only under `xgf128`
(`crates/binary-jolt-arith/src/bytecode/mode.rs::Mode::admitted`). `Codec::encode`
(`crates/binary-jolt-arith/src/codec.rs::Codec::encode`) therefore requires the `pair` bit to be
clear. -/
theorem not_pairAt_of_not_xgf128 {a b : ℕ} (cfg : Configuration)
    (pub : Protocol.Tables.PublicRows a b) (k : Fin (2 ^ b)) (disabled : cfg.xgf128 = false) :
    ¬ pairAt cfg pub k :=
  fun h => absurd h.1 (by simp [disabled])

/-- Without `xgf128` the register rule of `Pair` rows holds for every table, since no row is a
`Pair` row. `Codec::encode` (`crates/binary-jolt-arith/src/codec.rs::Codec::encode`) applies that
rule only to rows whose `pair` bit is set. -/
theorem pairRowsEncoded_of_not_xgf128 {a b : ℕ} (cfg : Configuration)
    (pub : Protocol.Tables.PublicRows a b) (disabled : cfg.xgf128 = false) :
    PairRowsEncoded cfg pub :=
  fun k h => absurd h (not_pairAt_of_not_xgf128 cfg pub k disabled)

end BinaryJoltQed.Full

namespace BinaryJoltQed.Protocol.Configured

open Tables (PublicRows)
open BinaryJoltQed.Bytecode (Configuration)

/-- The `Pair` bit that the sheet stores is the relation `Full.pairAt`. Both test the immediate
against the `Mode::Gf` codes (`crates/binary-jolt-arith/src/bytecode/mode.rs::Mode::code`), as the
`pair` test of `crates/binary-jolt-arith/src/codec.rs::Codec::encode` does through the row's
mode. -/
theorem rowPair_iff {a b : ℕ} (cfg : Configuration) (pub : PublicRows a b) (k : Fin (2 ^ b)) :
    rowPair cfg pub k = true ↔ Full.pairAt cfg pub k := by
  simp only [rowPair, Full.pairAt, Bool.and_eq_true, List.any_eq_true, List.mem_finRange, true_and,
    beq_iff_eq, List.contains_iff_mem, and_assoc, and_comm (a := pub.variant k _ = true)]

end BinaryJoltQed.Protocol.Configured
