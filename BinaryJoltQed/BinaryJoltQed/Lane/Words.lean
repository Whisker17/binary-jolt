import BinaryJoltQed.Bytecode.Row
import BinaryJoltQed.Lane.Relation
import BinaryJoltQed.Lane.Adder
import BinaryJoltQed.Lane.Compare

/-!
# Lane words of a cycle

`Configured.laneWords cfg` computes the lane words of one cycle from the row's decode forms, as
Rust's `Words::compute` (`crates/binary-jolt-arith/src/words.rs::Words::compute`) does at one hot
position: the extracted decode forms evaluate the three exclusive rails (`railWords`) and the
residuals. `laneWords_relation` says what `CycleRelation` means for these words: at a position below
64 it holds exactly when the decoded equations `DecodedRelation` do. The position is the one hot
position decoded from the two three-bit position digits, so it is below 64; the mirror constraint
(`OneHotMirror.mirror_iff`) makes the selected position unique. The RV64I `laneWords`,
`DecodedRelation` and `laneWords_relation` are the configured ones at `Configuration.rv64i`. -/

namespace BinaryJoltQed.Rv64i

open BinaryJoltQed.Bytecode

/-- The rail words of a line with rails `rails`: LaneA, LaneB, LaneC, RightKeyBit and LessThan at
sources `s`, `KeysDiffer` bit `keysDiffer` and position `pos`. -/
def railWords (rails : Rails) (s : Sources) (keysDiffer : Bool) (pos : Nat) :
    Word × Word × Word × Bool × Bool :=
  match rails with
  | .none => (0, 0, 0, false, false)
  | .adder left right sum =>
    let a := left.eval s
    let b := right.eval s
    let c := sum.eval s
    (Adder.carryLeft a b c &&& (BitVec.allOnes 64 >>> 1),
      Adder.carryRight a b c, Adder.carryStep a b c, false, false)
  | .and left right output => (left.eval s, right.eval s, output.eval s, false, false)
  | .compare keys lessThan =>
    let a := keys.keys.1.eval s
    let b := keys.keys.2.eval s
    let diff := a ^^^ b
    (if keysDiffer then BitVec.allOnes 64 else 0#64,
      (diff &&& (BitVec.allOnes 64 >>> (64 - pos))) ^^^ (1#64 <<< pos), diff,
      b.getLsbD pos, (lessThan.eval s).getLsbD 0)

/-- The decoded rail relation at the supplied position. -/
def RailRelation (rails : Rails) (s : Sources) (parts : SourceParts) : Prop :=
  match rails with
  | .none => True
  | .adder left right sum => Adder.Rows (left.eval s) (right.eval s) (sum.eval s)
  | .and left right output => left.eval s &&& right.eval s = output.eval s
  | .compare keys lt => Compare.Rows (keys.keys.1.eval s) (keys.keys.2.eval s)
      (parts.pos.setWidth 64) parts.keysDiffer ((lt.eval s).getLsbD 0)

namespace Configured

/-- `Words::compute` at one hot position (`crates/binary-jolt-arith/src/words.rs::Words::compute`),
projected as `LaneWitness::compute`
(`crates/binary-jolt-arith/src/words/lane.rs::LaneWitness::compute`). For a valid row this evaluates
a bounded number of forms from the fixed tables of `cfg`. Each term uses one source lookup and a
constant number of word operations, giving constant time per cycle. -/
def laneWords (cfg : Configuration) (lowestAddress : Word) (row : BytecodeRow) (base : BaseWords)
    (parts : SourceParts) : Lane.LaneWords :=
  match row.variant with
  | none => ⟨0, 0, 0, 0, 0, 0, 1, false, false⟩
  | some v =>
    let s := Sources.fromParts row base parts lowestAddress
    let out := row.outputs cfg s
    let rail := railWords (v.lineFor cfg).rails s parts.keysDiffer parts.pos.toNat
    { laneA := rail.1, laneB := rail.2.1, laneC := rail.2.2.1
      rdResidual := base.rdWriteValue ^^^ out.rdExpected
      ramResidual := (if stores row then parts.inc else 0#64) ^^^ out.storeInc
      nextPCResidual := base.nextPc ^^^ out.nextPcExpected
      controlResidual := out.control.setWidth 11
      rightKeyBit := rail.2.2.2.1, lessThan := rail.2.2.2.2 }

/-- The decoded rail and output equations, with invalid variants rejected. -/
def DecodedRelation (cfg : Configuration) (lowestAddress : Word) (row : BytecodeRow) (base : BaseWords)
    (parts : SourceParts) : Prop :=
  match row.variant with
  | none => False
  | some v =>
    RailRelation (v.lineFor cfg).rails (Sources.fromParts row base parts lowestAddress) parts ∧
    base.rdWriteValue = (row.outputs cfg (Sources.fromParts row base parts lowestAddress)).rdExpected ∧
    (if stores row then parts.inc else 0#64) =
      (row.outputs cfg (Sources.fromParts row base parts lowestAddress)).storeInc ∧
    base.nextPc = (row.outputs cfg (Sources.fromParts row base parts lowestAddress)).nextPcExpected ∧
    (row.outputs cfg (Sources.fromParts row base parts lowestAddress)).control.setWidth 11 = 0

/-- The lane predicate separates into its decoded rail and residual equations. -/
private theorem laneWords_iff (cfg : Configuration) (lowestAddress : Word) (row : BytecodeRow) (base : BaseWords)
    (parts : SourceParts) (v : Variant) (hv : row.variant = some v)
    (hp : parts.pos.toNat < 64) :
    Lane.CycleRelation (laneWords cfg lowestAddress row base parts) ↔ DecodedRelation cfg lowestAddress row base parts := by
  have perm (x y z : Word) : (x &&& z) &&& y = (x &&& y) &&& z := by ac_rfl
  have hn : (parts.pos.setWidth 64).toNat = parts.pos.toNat := by
    rw [BitVec.toNat_setWidth]
    exact Nat.mod_eq_of_lt (by have := parts.pos.isLt; omega)
  unfold laneWords railWords Lane.CycleRelation DecodedRelation
  rw [hv]
  cases hr : (v.lineFor cfg).rails with
  | none => simp [RailRelation, hr, BitVec.xor_eq_zero_iff]
  | adder left right sum =>
    simp [RailRelation, hr, Adder.Rows, perm, BitVec.xor_eq_zero_iff]
  | and left right output => simp [RailRelation, hr, BitVec.xor_eq_zero_iff]
  | compare keys lt =>
    have hh := Compare.rows_iff_words
      (keys.keys.1.eval (Sources.fromParts row base parts lowestAddress))
      (keys.keys.2.eval (Sources.fromParts row base parts lowestAddress)) (parts.pos.setWidth 64)
      parts.keysDiffer ((lt.eval (Sources.fromParts row base parts lowestAddress)).getLsbD 0)
      (by simpa [hn] using hp)
    simp only [RailRelation, hr]
    rw [hh]
    simp only [Compare.bitAt, hn]
    have hb : (if parts.keysDiffer then BitVec.allOnes 64 else 0#64).getLsbD 0 =
        parts.keysDiffer := by cases parts.keysDiffer <;> decide
    constructor
    · rintro ⟨a, b, c, d, e, f⟩
      rw [hb] at f
      exact ⟨⟨a, f⟩, BitVec.xor_eq_zero_iff.mp b, BitVec.xor_eq_zero_iff.mp c,
        BitVec.xor_eq_zero_iff.mp d, e⟩
    · rintro ⟨⟨a, f⟩, b, c, d, e⟩
      rw [← hb] at f
      exact ⟨a, BitVec.xor_eq_zero_iff.mpr b, BitVec.xor_eq_zero_iff.mpr c,
        BitVec.xor_eq_zero_iff.mpr d, e, f⟩

/-- A valid position identifies the lane predicate with the decoded equations. -/
theorem laneWords_relation (cfg : Configuration) (lowestAddress : Word) (row : BytecodeRow) (base : BaseWords)
    (parts : SourceParts) (hp : parts.pos.toNat < 64) :
    Lane.CycleRelation (laneWords cfg lowestAddress row base parts) ↔ DecodedRelation cfg lowestAddress row base parts := by
  cases hv : row.variant with
  | none => simp [DecodedRelation, laneWords, Lane.CycleRelation, hv]
  | some v => exact laneWords_iff cfg lowestAddress row base parts v hv hp

end Configured

/-- `Words::compute` for RV64I at one hot position (`Configured.laneWords`). Cost: one
`Configured.laneWords` at `Configuration.rv64i`, constant time per cycle. -/
def laneWords (lowestAddress : Word) (row : BytecodeRow) (base : BaseWords)
    (parts : SourceParts) : Lane.LaneWords :=
  Configured.laneWords .rv64i lowestAddress row base parts

/-- The decoded RV64I rail and output equations (`Configured.DecodedRelation`). -/
def DecodedRelation (lowestAddress : Word) (row : BytecodeRow) (base : BaseWords)
    (parts : SourceParts) : Prop :=
  Configured.DecodedRelation .rv64i lowestAddress row base parts

/-- A valid position identifies the RV64I lane predicate with the decoded equations. -/
theorem laneWords_relation (lowestAddress : Word) (row : BytecodeRow) (base : BaseWords)
    (parts : SourceParts) (hp : parts.pos.toNat < 64) :
    Lane.CycleRelation (laneWords lowestAddress row base parts) ↔ DecodedRelation lowestAddress row base parts :=
  Configured.laneWords_relation .rv64i lowestAddress row base parts hp


end BinaryJoltQed.Rv64i
