import BinaryJoltQed.Trust.Noninteractive.Games
import VCVio.EvalDist.ProbabilityBounds

/-! # Phase prices and simulation losses

Each phase has one gate for its joint interactive and opening error. The adversary
may try unrelated prefixes. Completion follows one admissible path.
-/

namespace BinaryJoltQed.Trust.Noninteractive

open OracleComp
open scoped ENNReal

/-- The simulator must justify its own query limits. Setup and verification have
separate uniform caps per external oracle in both games. -/
structure Costs (p : Protocol) where
  Q : ℕ
  extraDigests : ℕ
  setup : ℕ
  verify : ℕ
  duplex : ℝ≥0∞
  bind : ℝ≥0∞
  bits : p.Phase → ℕ
  iop : p.Phase → ℝ≥0∞
  opening : p.Phase → ℝ≥0∞

variable {p : Protocol}

noncomputable section

/-- Local error for a fresh phase, including its gate exactly once. -/
def Costs.price (c : Costs p) (h : p.Phase) : ℝ≥0∞ :=
  ((2 : ℝ≥0∞) ^ c.bits h)⁻¹ * (c.iop h + c.opening h)

/-- Uniform price over reachable keys before the adversary chooses its submission. -/
def Costs.eta (c : Costs p) : ℝ≥0∞ :=
  ⨆ h, ⨆ (_ : p.reachable h), c.price h

/-- The supremum of the charges of the declared completion paths. It enters the loss through
`queryLoss`; `compose_losses` takes the bound on bad transitions as its `localBound`
hypothesis and does not assume that `completionPaths` lists the paths verification takes. -/
def Costs.completion (c : Costs p) : ℝ≥0∞ :=
  ⨆ path, ⨆ (_ : path ∈ p.completionPaths), (path.map c.price).sum

/-- Adversarial trials and the remaining queries needed to complete the proof. -/
def Costs.queryLoss (c : Costs p) : ℝ≥0∞ :=
  c.Q * c.eta + c.completion

/-- Total loss, capped by the probability of the entire experiment. -/
def epsilon (c : Costs p) : ℝ≥0∞ :=
  min 1 (c.duplex + c.bind + c.queryLoss)

end

/-- The digest cap includes any additional calls that the simulator makes. -/
def WithinCached (q : Budget) (c : Costs p) (B : Adversary p.cached) : Prop :=
  p.cached.Bounded otherCall c.Q B ∧ p.cached.Bounded digestCall (q.tS + c.extraDigests) B

/-- Binding must cover the entire digest transcript, including setup and verification. -/
def WithinDigestBudget (q : Budget) (c : Costs p) (B : Adversary p.cached) : Prop :=
  IsQueryBoundP (p.cached.program B) digestCall (c.setup + ((q.tS + c.extraDigests) + c.verify))

/-- Uniform bounds for both external interfaces of each game. -/
structure Overhead (c : Costs p) : Prop where
  duplexDigest : p.duplex.Overhead digestCall c.setup c.verify
  permutation : p.duplex.Overhead otherCall c.setup c.verify
  cachedDigest : p.cached.Overhead digestCall c.setup c.verify
  phase : p.cached.Overhead otherCall c.setup c.verify

/-- The simulator is chosen before the public test. Only the common observation,
including the submitted bytes, crosses the simulation boundary. -/
def DuplexROM (q : Budget) (c : Costs p) : Prop :=
  ∀ A, Within p q A → ∃ B, WithinCached q c B ∧
    ∀ D : Observation p.Public p.Request p.Error → Prop,
      Pr{let o ← p.runDuplex A}[D o.observed] ≤
        Pr{let o ← p.runCached B}[D o.observed] + c.duplex

/-- A cached trace includes all answers needed by the commitment reduction. -/
abbrev CachedOutcome (p : Protocol) :=
  Outcome p.Public p.Request p.Error (Interface p.digest p.phaseAnswer)

/-- The commitment protocol specifies its prefix resolver, stability law and
disagreement event independently of the probability bound. -/
structure Binding (p : Protocol) where
  Resolver : Type
  PrefixStable : Resolver → Prop
  BindBad : Resolver → CachedOutcome p → Prop

/-- One stable resolver must work for every simulator within the digest budget. -/
def MerkleBinding (b : Binding p) (q : Budget) (c : Costs p) : Prop :=
  ∃ resolve, b.PrefixStable resolve ∧
    ∀ B, WithinDigestBudget q c B →
      Pr{let o ← p.runCached B}[b.BindBad resolve o] ≤ c.bind

end BinaryJoltQed.Trust.Noninteractive
