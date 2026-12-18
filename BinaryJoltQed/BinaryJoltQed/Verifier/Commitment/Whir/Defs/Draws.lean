import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Messages
import BinaryJoltQed.Verifier.Commitment.Interface

/-!
# WHIR challenges

This module groups the field elements an opening draws from the transcript. The opening first
draws the bridge challenge $\alpha$. It draws the challenge $\gamma_0$ when there are commit
samples. Then come each level's draws and one challenge per closing round. Each element is a
separate 16-byte draw.

The fold challenge $a$ of each round becomes one coordinate of the final point. The affine
challenge $b$ does not enter it.

## Main definitions

* `LevelDraws`, `Draws`: the draws of one level and of a whole opening.
* `LevelDraws.flatten`, `Draws.flatten`: the draws in transcript order.
* `Draws.point`: the final point.

## Main results

This module states no theorems. `Commitment/Whir/Draws.lean` proves that a schedule splits the
draws uniquely.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- The field elements one level draws, grouped by step.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk` -/
structure LevelDraws where
  /-- The batching challenges $(\lambda, \gamma)$ that start the level. Level 0 has none, and
  $\gamma_0$ batches its commit samples instead. Under `LevelDraws.Shaped`, a later level has
  $\gamma$ exactly when it is a Johnson level. -/
  seeds : Option (F128 × Option F128)
  /-- The challenges of each fold round. -/
  rounds : Array Challenge
  /-- The out-of-domain sample points for the next level. -/
  points : Array F128
  /-- The elements whose 32-bit words give the opened positions. -/
  words : Array F128

instance : Inhabited LevelDraws := ⟨⟨none, #[], #[], #[]⟩⟩

/-- The field elements a whole opening draws, grouped by step. -/
structure Draws where
  /-- The bridge challenge $\alpha$. -/
  alpha : F128
  /-- The challenge $\gamma_0$ that batches the commit samples, present when there are some. -/
  gamma₀ : Option F128
  /-- The draws of each level. -/
  levels : Array LevelDraws
  /-- The challenge of each closing round. -/
  closing : Array F128

/-- The draws of a level in transcript order. First come the batching challenges, if any:
$\lambda$, then $\gamma$ when present. Each round's challenges, the sample points and the
position elements follow. -/
def LevelDraws.flatten (draws : LevelDraws) : List F128 :=
  let seeds := match draws.seeds with
    | none => []
    | some (lambda, gamma) => lambda :: gamma.toList
  seeds ++ draws.rounds.toList.flatMap Challenge.toList ++ draws.points.toList ++
    draws.words.toList

/-- The draws of an opening in transcript order: $\alpha$, then $\gamma_0$ when present, then
each level, then the closing challenges. -/
def Draws.flatten (draws : Draws) : List F128 :=
  draws.alpha :: draws.gamma₀.toList ++ draws.levels.toList.flatMap LevelDraws.flatten ++
    draws.closing.toList

/-- The final point, low coordinate first: the challenge $a$ of every fold round, level by
level, then the closing challenges. -/
def Draws.point (draws : Draws) : Array F128 :=
  draws.levels.flatMap (fun level => level.rounds.map Challenge.a) ++ draws.closing

end BinaryJoltQed.Verifier.Whir
