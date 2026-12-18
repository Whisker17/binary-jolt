import BinaryJoltQed.Bytecode.Table.Configuration
import BinaryJoltQed.Protocol.Tables.Defs.Public

/-!
# Lanes of the packed bytecode sheet

The lane layout of a packed bytecode row and the `Pair` lane of Xgf128. `Configured.laneLayout`
follows `crates/binary-jolt-arith/src/lanes.rs::LaneLayout::new`, and `Configured.pairLane` is the
start of its `Pair` range. `Configured.rowPair` is the bit that the sheet stores in that lane.
`Full.pairAt` states which rows set it, and `Full.PairRowsEncoded` states the register rule of
those rows. `Protocol/Bytecode.lean` builds the sheet from these definitions and proves their
facts.
-/

namespace BinaryJoltQed.Protocol

open Tables (PublicRows)
open BinaryJoltQed.Bytecode (Configuration Variant)

namespace Configured

variable {a b : ℕ}

/-- The dense variant at selector position `q`, position `q` of `Configuration::variants`
(`crates/binary-jolt-arith/src/configuration.rs::Configuration::variants`). Cost: one lookup in the
64-entry mask list of `Configuration.variants` and an index walk of at most 46 cells. -/
def variantAt (cfg : Configuration) (q : ℕ) : Option Variant := cfg.variants[q]?

/-- The immediates of the three Xgf128 flavours. They are `Mode::code` of `Mode::Gf(f)` for `f`
in `0..3` (`crates/binary-jolt-arith/src/bytecode/mode.rs::Mode::code`), which is $256+8f+7$:
operation `f` of code block 1 at the register-pair shape 7. -/
def pairCodes : List (BitVec 64) := [263#64, 271#64, 279#64]

/-- Whether bytecode row `k` sets the `Pair` lane: `xgf128` holds, the row is valid, it selects
`ADVICE`, and its immediate is one of `pairCodes`. `Codec::encode`
(`crates/binary-jolt-arith/src/codec.rs::Codec::encode`) requires the row's `pair` bit to equal a
test on the row's `Mode`. Rust's test asks for `ADVICE` with an admitted `Mode::Gf` whose code is
the immediate. The two tests agree on lowered rows because no two family or port codes of an
`ADVICE` row are equal (`crates/binary-jolt-arith/src/bytecode/mode.rs::Mode::code`). Cost: at most
64 selector positions, each one `variantAt`, and three word comparisons. -/
def rowPair (cfg : Configuration) (pub : PublicRows a b) (k : Fin (2 ^ b)) : Bool :=
  cfg.xgf128 &&
    pub.valid k &&
    (List.finRange (2 ^ 6)).any (fun q => pub.variant k q && variantAt cfg q.val == some .ADVICE) &&
    pairCodes.contains (pub.imm k)

/-- The first lane of each field of a packed bytecode row, Rust's `LaneLayout`
(`crates/binary-jolt-arith/src/lanes.rs::LaneLayout`). The variant selector starts at lane 0, and
each field ends where the next begins. The `Pair` range starts at `pairLane`. -/
structure LaneLayout where
  /-- The first `rs1` lane, for register name 1. -/
  rs1 : ℕ
  /-- The first `rs2` lane, for register name 1. -/
  rs2 : ℕ
  /-- The first `rd` lane, for register name 1. -/
  rd : ℕ
  /-- The first lane of the low immediate word. -/
  immLow : ℕ
  /-- The `sign_nonmem` lane. -/
  signNonmem : ℕ
  /-- The `mem_upper_wrap` lane. -/
  memUpperWrap : ℕ
  /-- The first lane of the low `PCImm` word. -/
  pcImmLow : ℕ
  /-- The first `PCImm` window lane. -/
  pcImmHigh : ℕ
  /-- The start of the `Exit` range, which is empty unless `ap` holds. -/
  exit : ℕ
  /-- One past the last lane. -/
  stop : ℕ
  deriving DecidableEq, Repr

/-- `Configuration::variant_count`
(`crates/binary-jolt-arith/src/configuration.rs::Configuration::variant_count`) with `capture`
false. Cost: one lookup in the 64-entry mask list of `Configuration.adv`. -/
def variantCount (cfg : Configuration) : ℕ := 45 + cfg.adv.toNat

/-- `LaneLayout::new` (`crates/binary-jolt-arith/src/lanes.rs::LaneLayout::new`). The layout starts
with the variant selector and 31 lanes for each of the `rs1`, `rs2` and `rd` names 1 to 31
(`configuration.rs::Configuration::register_count`). Next come 32 low immediate lanes,
`sign_nonmem` and `mem_upper_wrap`. Then come 32 low `PCImm` lanes and 3 `PCImm` window lanes. One
`Exit` lane follows when `ap` holds, and one `Pair` lane (`pairLane`) when `xgf128` holds. Cost: one
`variantCount`, the `Configuration.ap` and `Configuration.xgf128` lookups and eleven additions. -/
def laneLayout (cfg : Configuration) : LaneLayout :=
  let n := variantCount cfg
  { rs1 := n, rs2 := n + 31, rd := n + 62, immLow := n + 93, signNonmem := n + 125,
    memUpperWrap := n + 126, pcImmLow := n + 127, pcImmHigh := n + 159, exit := n + 162,
    stop := n + 162 + cfg.ap.toNat + cfg.xgf128.toNat }

/-- The start of the `Pair` range `LaneLayout::pair`, the lane after the `Exit` range
(`crates/binary-jolt-arith/src/lanes.rs::LaneLayout::new`). The range holds this one lane when
`xgf128` holds and is empty otherwise. Cost: one `laneLayout` and one addition. -/
def pairLane (cfg : Configuration) : ℕ := (laneLayout cfg).exit + cfg.ap.toNat

end Configured

end BinaryJoltQed.Protocol

namespace BinaryJoltQed.Full

open BinaryJoltQed.Bytecode (Configuration)

/-- Row `k` encodes an Xgf128 instruction. That is, `xgf128` holds and the row is a valid
`ADVICE` row with immediate 263, 271 or 279 (`Protocol.Configured.pairCodes`). Its packed sheet then
sets the `Pair` lane (`Protocol.Configured.rowPair_iff`), the bit `pair` of
`crates/binary-jolt-arith/src/codec.rs::Codec::encode`. -/
def pairAt {a b : ℕ} (cfg : Configuration) (pub : Protocol.Tables.PublicRows a b)
    (k : Fin (2 ^ b)) : Prop :=
  cfg.xgf128 = true ∧
    pub.valid k = true ∧
    (∃ q, Protocol.Configured.variantAt cfg q.val = some .ADVICE ∧ pub.variant k q = true) ∧
    pub.imm k ∈ Protocol.Configured.pairCodes

/-- The register rule of `Pair` rows in `Codec::encode`
(`crates/binary-jolt-arith/src/codec.rs::Codec::encode`). On each row with `pairAt`, the named
`rs1`, `rs2` and `rd` registers are even numbers from 2 through 30 inclusive (Rust `2..=30`). Each
is the base of a register pair. The `registers` field of `Protocol.Configured.RowsEncoded` makes
each register field one-hot, and under it these are the row's registers. This rule is a separate
predicate because `Configured.RowsEncoded` keeps its five fields. -/
def PairRowsEncoded {a b : ℕ} (cfg : Configuration) (pub : Protocol.Tables.PublicRows a b) :
    Prop :=
  ∀ k, pairAt cfg pub k → ∃ r₁ r₂ rd : Fin (2 ^ 5),
    pub.rs1Ra k r₁ = true ∧
    pub.rs2Ra k r₂ = true ∧
    pub.rdWa k rd = true ∧
    ∀ r ∈ [r₁, r₂, rd], r.val % 2 = 0 ∧ 2 ≤ r.val ∧ r.val ≤ 30

end BinaryJoltQed.Full
