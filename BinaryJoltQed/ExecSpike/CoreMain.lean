import ExecSpike.Bench
import BinaryJoltQed.Exec.Defs.Kernels
import CompPoly.Fields.Binary.Tower.FastDefs

/-!
# Spike only: the core-only executable

Its import closure is core, the spike modules and one zero-import CompPoly runtime module
(`Tower/FastDefs`, standing in for the GHASH runtime module that CompPoly does not have yet).
It times the multilinear-extension prototypes over the two-limb stand-in, boxed (`Array G`) and
flat (`ByteArray`), and the kernels of `Exec/Defs/Kernels.lean` over `Array G`. Usage:
`exec-spike-core n₁ n₂ …`.
-/

open ExecSpike

def runN (n : Nat) (seed : UInt64) : IO Unit := do
  let u := randomVec G.mk n seed
  let f := randomVec G.mk (2 ^ n) (seed + 1)
  let uf := toFlat u
  let ff := toFlat f
  let a ← timeIt s!"n={n} fold   Array G  " checkG fun _ => mle u f
  let b ← timeIt s!"n={n} eqTable+dot Array G" checkG fun _ => mleViaEq u f
  let _ ← timeIt s!"n={n} eqTable Array G  " (fun t => checkG (rd t 1)) fun _ => eqTable u
  let c ← timeIt s!"n={n} fold   flat     " checkG fun _ => mleFlat n uf ff
  let _ ← timeIt s!"n={n} eqTable flat     " (fun t => checkG (rdG t 1)) fun _ => eqTableFlat n uf
  let et := eqTable u
  let etf := eqTableFlat n uf
  let _ ← timeIt s!"n={n} dot    Array G  " checkG fun _ => dotFrom et f f.size 0 0
  let _ ← timeIt s!"n={n} dot    flat     " checkG fun _ => dotFlat (2 ^ n) etf ff
  let _ ← timeIt s!"n={n} mleRec flat     " checkG fun _ => mleRec n uf ff
  let d ← timeIt s!"n={n} Exec.mle Array G" checkG fun _ => BinaryJoltQed.Exec.mle u f
  let _ ← timeIt s!"n={n} Exec.eqTable Array G" (fun t => checkG (rd t 1)) fun _ =>
    BinaryJoltQed.Exec.eqTable u
  let e ← timeIt s!"n={n} Exec.mleViaEq Array G" checkG fun _ => BinaryJoltQed.Exec.mleViaEq u f
  let _ := (a, b, c, d, e)
  IO.println s!"n={n} agree: {mle u f == mleViaEq u f && mle u f == mleFlat n uf ff && mle u f == mleRec n uf ff && mle u f == dotFlat (2 ^ n) etf ff}"
  IO.println s!"n={n} Exec kernels agree with the spike: {BinaryJoltQed.Exec.mle u f == mle u f && BinaryJoltQed.Exec.mleViaEq u f == mle u f && BinaryJoltQed.Exec.eqTable u == eqTable u}"

def main (args : List String) : IO Unit := do
  let seed : UInt64 := (args.length.toUInt64 + 0x9e3779b97f4a7c15)
  let a := randomVec G.mk 1 seed
  let reps := 10000000
  let t0 ← IO.monoNanosNow
  let r := mulChain reps a[0]! (xs seed |> fun s => ⟨s, xs s⟩)
  IO.println (checkG r)
  let t1 ← IO.monoNanosNow
  IO.println s!"stand-in mul+add: {(t1 - t0) / reps} ns"
  let t2 ← IO.monoNanosNow
  let r2 := addChain (10 * reps) a[0]! (xs seed |> fun s => ⟨s, xs s⟩)
  IO.println (checkG r2)
  let t3 ← IO.monoNanosNow
  IO.println s!"stand-in add+add: {(t3 - t2) * 100 / (10 * reps)} ns/100"
  -- Keep the tower kernel live so that the link really includes it.
  IO.println s!"tower mul8 {ConcreteBinaryTower.Fast.mul4 (args.length.toUInt64 + 3) 5}"
  for s in args do
    runN s.toNat! seed
