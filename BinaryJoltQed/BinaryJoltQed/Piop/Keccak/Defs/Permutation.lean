import Mathlib.Data.Fin.VecNotation
import Mathlib.Data.ZMod.Defs
import VCVio.Algorithms.Keccak

/-!
# Keccak-f[1600] one bit position at a time

The Keccak GKR sees a state as 1600 bits. Position `z + 64 * lane` holds bit `z` of the lane, and
lane `x + 5 * y` is lane `(x, y)`. A round is the linear map `θ, ρ, π`, then `χ`, then `ι`.
The definitions follow `crates/binary-jolt-keccak-gkr/src/keccak.rs::along` and the functions
next to it.

## Main definitions

* `along`: the position some columns along in the same row and slice.
* `linear`, `linearTranspose`: the map `π ∘ ρ ∘ θ` over any additive structure, and its transpose
  on weights.
* `chi`, `iota`, `roundCore`, `round`, `rounds`: the rest of a round and runs of rounds.
* `materialize`: a state stored as its bits, which keeps runs of rounds fast to evaluate.
* `ofLanes`: the bits of 25 machine lanes, to compare with VCVio's `f1600`.
-/

namespace BinaryJoltQed.Piop.Keccak

/-- A state as 1600 bits. Position `z + 64 * lane` holds bit `z` of the lane
(`crates/binary-jolt-keccak-gkr/src/keccak.rs::BITS`). -/
abbrev BitState := Fin 1600 → ZMod 2

/-- The position of bit `z` of a lane, with the six bit coordinates below the five lane
coordinates (`crates/binary-jolt-keccak-gkr/src/keccak.rs::WORD_VARS`). -/
def position (lane : Fin 25) (z : Fin 64) : Fin 1600 :=
  ⟨64 * lane.val + z.val, by have := lane.isLt; have := z.isLt; omega⟩

/-- The entry of a position table at lane `lane` and bit `z`, both reduced into range. Rust
indexes the same entry as `64 * lane + z`
(`crates/binary-jolt-keccak-gkr/src/keccak.rs::linear`). -/
def cell {R : Type} (a : Fin 1600 → R) (lane z : ℕ) : R :=
  a ⟨(64 * lane + z % 64) % 1600, Nat.mod_lt _ (by decide)⟩

/-- The lane with index `lane` reduced modulo 25. It is a Lean helper for the lane loop of
`crates/binary-jolt-keccak-gkr/src/keccak.rs::linear_transpose`. -/
def laneOf (lane : ℕ) : Fin 25 :=
  ⟨lane % 25, Nat.mod_lt _ (by decide)⟩

/-- The position `k` columns along from `j`, in the same row and slice
(`crates/binary-jolt-keccak-gkr/src/keccak.rs::along`). -/
def along (j : Fin 1600) (k : ℕ) : Fin 1600 :=
  ⟨64 * ((j.val / 64 % 5 + k) % 5 + 5 * (j.val / 64 / 5)) + j.val % 64,
    by have := j.isLt; omega⟩

/-- The left rotation that `ρ` applies to each lane
(`crates/binary-jolt-keccak-gkr/src/keccak.rs::RHO`). -/
def rho : Fin 25 → ℕ :=
  ![0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14]

/-- The lane where `π` sends lane `x + 5y`, namely `y + 5 * ((2x + 3y) mod 5)`
(`crates/binary-jolt-keccak-gkr/src/keccak.rs::PI`). -/
def pi (lane : Fin 25) : Fin 25 :=
  ⟨lane.val / 5 + 5 * ((2 * (lane.val % 5) + 3 * (lane.val / 5)) % 5),
    by have := lane.isLt; omega⟩

/-- The lane that `π` sends to lane `x + 5y`, namely `((x + 3y) mod 5) + 5x`. It inverts
`crates/binary-jolt-keccak-gkr/src/keccak.rs::PI`. -/
def piInv (lane : Fin 25) : Fin 25 :=
  ⟨(lane.val % 5 + 3 * (lane.val / 5)) % 5 + 5 * (lane.val % 5), by have := lane.isLt; omega⟩

/-- The parity of column `x` at bit `z`: the sum of the five lanes `x + 5y`
(`crates/binary-jolt-keccak-gkr/src/keccak.rs::linear`). -/
def parity {R : Type} [Add R] (a : Fin 1600 → R) (x z : ℕ) : R :=
  cell a x z + cell a (x + 5) z + cell a (x + 10) z + cell a (x + 15) z + cell a (x + 20) z

/-- The term that `θ` adds to every lane of column `x` at bit `z`
(`crates/binary-jolt-keccak-gkr/src/keccak.rs::linear`). -/
def thetaEffect {R : Type} [Add R] (a : Fin 1600 → R) (x z : ℕ) : R :=
  parity a ((x + 4) % 5) z + parity a ((x + 1) % 5) (z + 63)

/-- The linear part `π ∘ ρ ∘ θ` of a round over any additive structure
(`crates/binary-jolt-keccak-gkr/src/keccak.rs::linear`). Rust writes each source position into its
target. This definition reads each target position from its source instead. -/
def linear {R : Type} [Add R] (a : Fin 1600 → R) (j : Fin 1600) : R :=
  let lane := piInv ⟨j.val / 64, by have := j.isLt; omega⟩
  let z := (j.val % 64 + 64 - rho lane) % 64
  cell a lane z + thetaEffect a (lane.val % 5) z

/-- The transpose of `linear` on weights: `Σ w · linear a = Σ linearTranspose w · a`
(`crates/binary-jolt-keccak-gkr/src/keccak.rs::linear_transpose`). -/
def linearTranspose {R : Type} [AddCommMonoid R] (w : Fin 1600 → R) (j : Fin 1600) : R :=
  let rotated := fun (lane z : ℕ) => cell w (pi (laneOf lane)).val (z + rho (laneOf lane))
  let column := fun (x z : ℕ) =>
    rotated x z + rotated (x + 5) z + rotated (x + 10) z + rotated (x + 15) z + rotated (x + 20) z
  let lane := j.val / 64
  let z := j.val % 64
  rotated lane z + column ((lane % 5 + 1) % 5) z + column ((lane % 5 + 4) % 5) (z + 1)

/-- The nonlinear step `χ`: position `j` gains the product of the complement of the next column
and the column after it (`crates/binary-jolt-keccak-gkr/src/round_state.rs::chi`). -/
def chi {R : Type} [Add R] [Mul R] [One R] (u : Fin 1600 → R) (j : Fin 1600) : R :=
  u j + (1 + u (along j 1)) * u (along j 2)

/-- The `ι` constant of round `r`, counted from 0, or zero past round 23
(`crates/binary-jolt-keccak-gkr/src/keccak.rs::RC`). -/
def roundConstant (r : ℕ) : UInt64 :=
  VCVio.Algorithms.Keccak.roundConstants.getD r 0

/-- The bits that `ι` flips in round `r`. They lie in lane 0
(`crates/binary-jolt-keccak-gkr/src/round_state.rs::forward`). -/
def iota (r : ℕ) (j : Fin 1600) : ZMod 2 :=
  if j.val < 64 && (roundConstant r).toNat.testBit j.val then 1 else 0

/-- A round without `ι`. A padded segment of the GKR runs this map, which keeps zero at zero
(`crates/binary-jolt-keccak-gkr/src/round_state.rs::pre_chi`). -/
def roundCore (s : BitState) : BitState :=
  chi (linear s)

/-- Round `r` of Keccak-f[1600], counted from 0
(`crates/binary-jolt-keccak-gkr/src/round_state.rs::forward`). -/
def round (r : ℕ) (s : BitState) : BitState :=
  fun j => roundCore s j + iota r j

/-- The state `s` stored as a vector of its 1600 bits and read back. It equals `s`. Running code
computes each bit once, and a run of rounds then costs time linear in its length
(`crates/binary-jolt-keccak-gkr/src/round_state.rs::forward`). -/
def materialize (s : BitState) : BitState :=
  let bits := Vector.ofFn s
  fun j => bits[j]

/-- The rounds `first`, …, `first + count - 1` in order, storing the state after each round
(`crates/binary-jolt-keccak-gkr/src/round_state.rs::forward`). -/
def rounds (first count : ℕ) (s : BitState) : BitState :=
  (List.range' first count).foldl (fun state r => materialize (round r state)) s

/-- The bits of an array of lanes. A missing lane reads as zero and lanes past 24 are ignored.
Rust keeps a state as 25 lanes of `u64`
(`crates/binary-jolt-keccak-gkr/src/round_state.rs::forward`). -/
def ofLanes (lanes : Array UInt64) : BitState :=
  fun j => if (lanes.getD (j.val / 64) 0).toNat.testBit (j.val % 64) then 1 else 0

end BinaryJoltQed.Piop.Keccak
