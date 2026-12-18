import ExecSpike.Mle

/-!
# Spike only: timing helpers and inputs
-/

namespace ExecSpike

/-- xorshift64 step. -/
@[inline] def xs (s : UInt64) : UInt64 :=
  let s := s ^^^ (s <<< 13)
  let s := s ^^^ (s >>> 7)
  s ^^^ (s <<< 17)

/-- `m` pseudo-random elements from `seed`, through any element constructor from two words. -/
def randomVec {α : Type} (mk : UInt64 → UInt64 → α) (m : Nat) (seed : UInt64) : Array α :=
  (go m seed #[]).2
where
  go : Nat → UInt64 → Array α → UInt64 × Array α
  | 0, s, acc => (s, acc)
  | k + 1, s, acc =>
    let s1 := xs s
    let s2 := xs s1
    go k s2 (acc.push (mk s1 s2))

/-- Run `f` once, print its label, wall time in microseconds and a checksum. -/
def timeIt {β : Type} (label : String) (check : β → String) (f : Unit → β) : IO Nat := do
  let t0 ← IO.monoNanosNow
  let r := f ()
  let c := check r
  let t1 ← IO.monoNanosNow
  let us := (t1 - t0) / 1000
  IO.println s!"{label}: {us} us  [{c}]"
  return us

/-- The checksum of a stand-in element. -/
def checkG (g : G) : String := s!"{g.lo.toNat % 1000000}/{g.hi.toNat % 1000000}"

/-- Time `reps` multiplications chained through the stand-in, in ns per multiplication. -/
def mulChain (reps : Nat) (a b : G) : G :=
  go reps a
where
  go : Nat → G → G
  | 0, x => x
  | k + 1, x => go k (x * b + a)

/-- `reps` additions chained through the stand-in. -/
def addChain (reps : Nat) (a b : G) : G :=
  go reps a
where
  go : Nat → G → G
  | 0, x => x
  | k + 1, x => go k (x + b + a)

end ExecSpike
