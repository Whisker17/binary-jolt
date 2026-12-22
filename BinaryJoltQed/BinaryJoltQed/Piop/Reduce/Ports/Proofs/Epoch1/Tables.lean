import BinaryJoltQed.Piop.Reduce.Ports.Defs.Epoch1.Members
import BinaryJoltQed.Piop.Straddle.Proofs.KeyLink.Tiles
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Terminals
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.WordProofs
import BinaryJoltQed.Records.PublicTiles.Proofs.Mass

/-!
# The public tables of the epoch-1 record members

The verifier evaluates the public tables of the members from the census alone: the live
selector is the live mass, and the joint tile table is the joint tile mass. Each holds when the
live prefix fits the table.

## Main results

* `selector_extension`, `jointTable_extension`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Epoch1

open BinaryJoltQed.Verifier.Transcript (F128)

open BinaryJoltQed.Records.PublicTiles (cubeWeight prefixSum)

/-- The field equality uses the same low-bit order as the public census. -/
theorem weight_bits {m : ℕ} (x : Fin m → F128) (i : Fin (2 ^ m)) :
    equalityWeight x (Protocol.bits i) = cubeWeight x i.val := by
  unfold equalityWeight Protocol.eq cubeWeight
  refine Finset.prod_congr rfl fun j _ => ?_
  cases h : i.val.testBit j.val <;>
    simp [Protocol.bits, h, CharTwo.sub_eq_add]
  rw [add_right_comm, CharTwo.add_self_eq_zero, zero_add]

theorem weight_vertex {m : ℕ} (x : Fin m → F128) (g : Vertex m) :
    equalityWeight x (vertexPoint g) = cubeWeight x (vertexIndex g) := by
  rw [← vertex_bits]
  exact weight_bits x (finFunctionFinEquiv g)

variable (geometry : Geometry) (family : StraddleFamily)

/-- The live ranks fit in the table: $L \le R \le 2^m$. -/
theorem Geometry.live_le (fits : geometry.Fits family) :
    geometry.live family ≤ 2 ^ geometry.recordBits family :=
  Nat.le_trans fits (Nat.le_pow_clog (by norm_num) _)

/-- A Boolean sum with the live selector is the sum over the census prefix. -/
theorem sum_live (fits : geometry.Fits family)
    (f : Vertex (geometry.recordBits family) → F128) (w : ℕ → F128)
    (live : ∀ g, vertexIndex g < geometry.live family → f g = w (vertexIndex g)) :
    ∑ g, selector geometry family g * f g =
      ∑ i ∈ Finset.range (geometry.live family), w i := by
  have bound := geometry.live_le family fits
  calc
    _ = ∑ i : Fin (2 ^ geometry.recordBits family),
        if i.val < geometry.live family then w i.val else 0 := by
      refine Fintype.sum_equiv finFunctionFinEquiv _ _ fun g => ?_
      change _ = if vertexIndex g < geometry.live family then w (vertexIndex g) else 0
      by_cases h : vertexIndex g < geometry.live family
      · simp [selector, bitValue, h, live g h]
      · simp [selector, bitValue, h]
    _ = _ := by
      rw [Fin.sum_univ_eq_sum_range (fun i => if i < geometry.live family then w i else 0),
        ← Finset.sum_filter]
      apply congrArg (fun s : Finset ℕ => ∑ i ∈ s, w i)
      ext i
      simp only [Finset.mem_filter, Finset.mem_range]
      omega

/-- **The selector's extension is the live mass.**
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs::Builder::selector` -/
theorem selector_extension (fits : geometry.Fits family)
    (point : Fin (geometry.recordBits family) → F128) :
    MvPolynomial.eval point (recordColumn (selector geometry family)) =
      (geometry.census family).liveMass point := by
  rw [Terminal.row_sum, (geometry.census family).liveMass_eq (geometry.live_le family fits)]
  simp only [weight_vertex, prefixSum, mul_one, mul_comm _ (selector geometry family _)]
  exact sum_live geometry family fits (fun g => cubeWeight point (vertexIndex g))
    (cubeWeight point) (fun _ _ => rfl)

/-- **The joint tile table's extension is the joint tile mass.**
`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs::TileTable::joint_mass` -/
theorem jointTable_extension (fits : geometry.Fits family)
    (u point : Fin (geometry.recordBits family) → F128) :
    MvPolynomial.eval point (recordColumn (jointTable geometry family u)) =
      Straddle.jointTileMass (geometry.census family) u point := by
  rw [Terminal.row_sum, Straddle.jointTileMass_eq _ (geometry.live_le family fits)]
  simp only [weight_vertex, jointTable]
  refine Eq.trans ?_ (sum_live geometry family fits
    (fun g => cubeWeight u (vertexIndex g) * cubeWeight point (vertexIndex g))
    (fun i => cubeWeight u i * cubeWeight point i) (fun _ _ => rfl))
  exact Finset.sum_congr rfl fun _ _ => by ac_rfl

end BinaryJoltQed.Piop.Reduce.Ports.Epoch1
