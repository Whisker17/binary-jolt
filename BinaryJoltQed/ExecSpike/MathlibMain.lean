import ExecSpike.Bench
import BinaryJoltQed.Exec.Defs.Kernels
import BinaryJoltQed.Protocol.Catalogue.Semantics

/-!
# Spike only: the executable whose closure includes Mathlib

It imports `Protocol/Catalogue/Semantics.lean`, so its native link holds every module of that
closure. It times the spec's `EvalContext.mleAt` against the fold prototype over CompPoly's
`ConcreteBF128Ghash`, checks that the two agree, times the kernels of `Exec/Defs/Kernels.lean`
against the prototypes, and checks the spike's two-limb stand-in
against `ConcreteBF128Ghash.mul`. Usage: `exec-spike-mathlib maxSpecN n₁ n₂ …`; the spec
evaluation runs only for `n ≤ maxSpecN`.
-/

open ExecSpike BF128Ghash BinaryJoltQed.Protocol

abbrev F := ConcreteBF128Ghash

def toF (g : G) : F := ofBitVec (BitVec.ofNat 128 (g.lo.toNat + 2 ^ 64 * g.hi.toNat))

def checkF (x : F) : String := s!"{x.toBitVec.toNat % 1000000}/{(x.toBitVec.toNat >>> 64) % 1000000}"

def runN (maxSpec n : Nat) (seed : UInt64) : IO Unit := do
  let uG := randomVec G.mk n seed
  let fG := randomVec G.mk (2 ^ n) (seed + 1)
  let u := uG.map toF
  let f := fG.map toF
  let fold ← timeIt s!"n={n} fold    Array F" checkF fun _ => mle u f
  let _ ← timeIt s!"n={n} eqTable Array F" (fun t => checkF (rd t 1)) fun _ => eqTable u
  let viaEq ← timeIt s!"n={n} eqTable+dot Array F" checkF fun _ => mleViaEq u f
  let _ ← timeIt s!"n={n} Exec.mle Array F" checkF fun _ => BinaryJoltQed.Exec.mle u f
  let _ ← timeIt s!"n={n} Exec.eqTable Array F" (fun t => checkF (rd t 1)) fun _ =>
    BinaryJoltQed.Exec.eqTable u
  let _ ← timeIt s!"n={n} Exec.mleViaEq Array F" checkF fun _ =>
    BinaryJoltQed.Exec.mleViaEq u f
  IO.println s!"n={n} Exec kernels = prototypes: {BinaryJoltQed.Exec.mle u f == mle u f && BinaryJoltQed.Exec.mleViaEq u f == mleViaEq u f && BinaryJoltQed.Exec.eqTable u == eqTable u}"
  let _ := (fold, viaEq)
  IO.println s!"n={n} fold = eqTable+dot: {mle u f == mleViaEq u f}"
  IO.println s!"n={n} fold over F = fold over stand-in: {mle u f == toF (mle uG fG)}"
  if n ≤ maxSpec then
    let uf : Fin n → F := fun i => u[i.val]!
    let ff : Fin (2 ^ n) → F := fun k => f[k.val]!
    let _ ← timeIt s!"n={n} EvalContext.mleAt" checkF fun _ => EvalContext.mleAt uf ff
    IO.println s!"n={n} mleAt = fold: {EvalContext.mleAt uf ff == mle u f}"

def main (args : List String) : IO Unit := do
  if args == ["startup"] then return
  let seed : UInt64 := args.length.toUInt64 + 0x9e3779b97f4a7c15
  let xs := randomVec G.mk 2000 seed
  let ok := (List.range 1999).all fun i => toF (xs[i]! * xs[i + 1]!) == toF xs[i]! * toF xs[i + 1]!
  IO.println s!"stand-in mul = ConcreteBF128Ghash.mul on 1999 pairs: {ok}"
  let a := toF xs[0]!
  let b := toF xs[1]!
  let reps := 20000
  let t0 ← IO.monoNanosNow
  let r := (List.range reps).foldl (fun x _ => x * b + a) a
  IO.println (checkF r)
  let t1 ← IO.monoNanosNow
  IO.println s!"ConcreteBF128Ghash mul+add: {(t1 - t0) / reps} ns"
  let areps := 1000000
  let t2 ← IO.monoNanosNow
  let r2 := (List.range areps).foldl (fun x _ => x + b + a) a
  IO.println (checkF r2)
  let t3 ← IO.monoNanosNow
  IO.println s!"ConcreteBF128Ghash add+add: {(t3 - t2) / areps} ns"
  match args with
  | [] => pure ()
  | m :: ns => for s in ns do runN m.toNat! s.toNat! seed
