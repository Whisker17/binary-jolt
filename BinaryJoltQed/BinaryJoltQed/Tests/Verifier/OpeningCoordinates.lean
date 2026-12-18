import BinaryJoltQed.Exec.OpeningPoints
import BinaryJoltQed.Tests.Protocol.OpeningPoints
import CompPoly.Fields.Binary.BF128Ghash.Impl

/-!
# Opening coordinates against the Rust verifier

At each of the nine sample layouts, compare every coordinate of `Exec.pointOf` with the
tagged point derived by the Rust verifier. Each challenge vector and index has a distinct
field element. The low bit records complementation, so reversing a slice, substituting
another vector or complementing a cycle coordinate changes the comparison.
-/

namespace BinaryJoltQed.Tests.Verifier.OpeningCoordinates

open BinaryJoltQed.Protocol BinaryJoltQed.Exec BF128Ghash
open BinaryJoltQed.Tests.Protocol.OpeningPoints

/-- Constant-time encoding of a vector name and coordinate index at the sampled dimensions. -/
private def tag (source : PointSource) (i : Nat) : ConcreteBF128Ghash :=
  ofBitVec (BitVec.ofNat 128 (2 * (16 * i + source.ctorIdx + 1)))

/-- Construct a context in constant space. Its point functions compute each tag on demand. -/
private def taggedContext (t : Nat) (w : Layout.ChunkWidths) (dims : ExponentRange t w) :
    EvalContext ConcreteBF128Ghash where
  logT := t
  widths := w
  dims := dims
  pub := Guard.zeroRows _ _
  inputRam _ := 0
  protectedWords := []
  lowestAddress := 0
  encoded := Guard.zeroRows_encoded _ _ 0
  pcRange := ⟨rfl, by simpa [Guard.zeroRows] using dims.fits⟩
  θ := 0
  τ i := tag .outerInput i
  ρ₁ i := tag .outerRows i
  r₁ i := tag .outerCycles i
  x i := tag .slots i
  r₃ i := tag .routerCycles i
  τOut i := tag .outputCheckInput i
  aRam i := tag .ramAddress i
  r₄ i := tag .readCycles i
  r₅ i := tag .valueCycles i
  aBc i := tag .bytecodeAddress i
  r₆ i := tag .reduceCycles i
  laneA := 0
  laneB := 0
  γRead _ := 0
  γProtect := 0
  γRamVal _ := 0
  γBc _ := 0
  γRamRa _ := 0
  δ _ := 0
  μ _ := 0

/-- Rust complements the digit coordinates of a flipped chunk in
`crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::derive_opening_points`.
Lean complements the digit in the table. Convert the prefix preceding the final `logT`
cycle coordinates. The conversion takes linear time in the point length. -/
private def agrees (ctx : EvalContext ConcreteBF128Ghash) (o : OpeningId)
    (rust : Array Coordinate) : Bool := Id.run do
  let some lean := pointOf ctx o | return false
  let digits := match o.polynomial with
    | .virtual (.mirrorFlip _) => rust.size - ctx.logT
    | _ => 0
  if lean.size != rust.size then return false
  for h : i in [:rust.size] do
    let (source, index, flipped) := rust[i]
    let plain := tag source index
    let expected := if flipped != decide (i < digits) then plain + 1 else plain
    if (lean[i]?.map (·.toBitVec)) != some expected.toBitVec then return false
  return true

-- keep: (c) every sampled opening agrees with Rust in vector, index, order and complement
#guard rustPointSamples.all fun (t, w, groups) =>
  if h : ExponentRange t w then
    let ctx := taggedContext t w h
    groups.all fun (ids, rust) => ids.all fun o => agrees ctx o rust
  else false

end BinaryJoltQed.Tests.Verifier.OpeningCoordinates
