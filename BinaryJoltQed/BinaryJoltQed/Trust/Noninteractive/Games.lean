import VCVio.OracleComp.StatefulOracle.Basic

/-! # Adaptive byte submissions in a shared oracle experiment

Setup, the adversary and verification run in order. Only the public setup value goes
to the adversary. The experiment retains all three query logs, even on rejection.
-/

namespace BinaryJoltQed.Trust.Noninteractive

open OracleComp OracleSpec

/-- Both games expose the same public data, including any digests computed at setup. -/
structure Observation (Public Request Error : Type) where
  setup : Public
  request : Request
  bytes : ByteArray
  verdict : Except Error Unit

/-- Acceptance without a witness for this exact request and byte string. -/
def Bad {Public Request Error : Type} (hasRun : Public → Request → ByteArray → Prop)
    (o : Observation Public Request Error) : Prop :=
  o.verdict = .ok () ∧ ¬ hasRun o.setup o.request o.bytes

/-- The logs include private coin draws. Public predicates see only the observation. -/
structure Outcome (Public Request Error : Type) {ι : Type} (spec : OracleSpec ι) where
  observed : Observation Public Request Error
  setupLog : QueryLog spec
  adversaryLog : QueryLog spec
  verifierLog : QueryLog spec

/-- The oracle interface separates private coins, digests and permutation or phase calls. -/
abbrev Interface {D K : Type} (digest : OracleSpec D) (other : OracleSpec K) :=
  unifSpec + (digest + other)

/-- Verification receives the unfiltered submission, including malformed bytes.
The public entry point is `crates/binary-jolt-verifier/src/verifier/entry.rs::verify`. A
single-execution request built by `VerifyRequest::bytes` reaches the shared byte-stream helper
`Encoded::run_stream`. -/
structure Game (Public Request Error : Type) {D K : Type}
    (digest : OracleSpec D) (other : OracleSpec K) where
  setup : OracleComp (Interface digest other) Public
  verify : Public → Request → ByteArray → OracleComp (Interface digest other) (Except Error Unit)

/-- The adversary may choose both the request and the proof after querying the oracles. -/
abbrev Adversary {Public Request Error D K : Type} {digest : OracleSpec D} {other : OracleSpec K}
    (_ : Game Public Request Error digest other) :=
  Public → OracleComp (Interface digest other) (Request × ByteArray)

variable {Public Request Error D K : Type} {digest : OracleSpec D} {other : OracleSpec K}

/-- Log each stage separately without revealing its log to the next stage. -/
def Game.program (g : Game Public Request Error digest other) (A : Adversary g) :
    OracleComp (Interface digest other) (Outcome Public Request Error (Interface digest other)) := do
  let s ← g.setup.withQueryLog
  let a ← (A s.1).withQueryLog
  (fun v => ⟨⟨s.1, a.1.1, a.1.2, v.1⟩, s.2, a.2, v.2⟩) <$>
    (g.verify s.1 a.1.1 a.1.2).withQueryLog

/-- Initialize both oracles once and preserve their state across all three stages. -/
def runGame (g : Game Public Request Error digest other)
    (world : StatefulOracle unifSpec (digest + other)) (A : Adversary g) :
    ProbComp (Outcome Public Request Error (Interface digest other)) :=
  world.experiment (g.program A)

/-- One protocol fixes public preprocessing, both verifiers and the interpretation of keys.
A phase key includes its prefix and any nonce. Completion paths include setup phase
queries, if any, and verifier queries after the submission. -/
structure Protocol where
  Public : Type
  Request : Type
  Error : Type
  DigestKey : Type
  PermutationQuery : Type
  Phase : Type
  digest : OracleSpec DigestKey
  permutation : OracleSpec PermutationQuery
  phaseAnswer : OracleSpec Phase
  [digestEq : DecidableEq DigestKey]
  [phaseEq : DecidableEq Phase]
  [sampleDigest : ∀ d, SampleableType (digest d)]
  [samplePhase : ∀ k, SampleableType (phaseAnswer k)]
  permutationWorld : StatefulOracle unifSpec permutation
  duplex : Game Public Request Error digest permutation
  cached : Game Public Request Error digest phaseAnswer
  reachable : Phase → Prop
  completionPaths : Set (List Phase)

attribute [instance] Protocol.digestEq Protocol.phaseEq Protocol.sampleDigest Protocol.samplePhase

/-- Run the supplied permutation model with an independent random digest function. -/
def Protocol.runDuplex (p : Protocol) (A : Adversary p.duplex) :=
  runGame p.duplex ((StatefulOracle.cached p.digest).prod p.permutationWorld) A

/-- Keep the digest model and replace permutation access by cached phase answers. -/
def Protocol.runCached (p : Protocol) (B : Adversary p.cached) :=
  runGame p.cached ((StatefulOracle.cached p.digest).prod (.cached p.phaseAnswer)) B

/-- The permutation budget counts forward and inverse calls together. -/
structure Budget where
  tψ : ℕ
  tS : ℕ

/-- Select each digest call, including cache hits. -/
abbrev digestCall (i : ℕ ⊕ (D ⊕ K)) : Prop :=
  Sum.elim (fun _ => false) Sum.isLeft i = true

/-- Select each permutation or phase call, including discarded trials. -/
abbrev otherCall (i : ℕ ⊕ (D ⊕ K)) : Prop :=
  Sum.elim (fun _ => false) Sum.isRight i = true

/-- Bound adaptive calls on every branch after every possible setup. -/
def Game.Bounded (g : Game Public Request Error digest other)
    (select : ℕ ⊕ (D ⊕ K) → Prop) [DecidablePred select] (n : ℕ) (A : Adversary g) : Prop :=
  ∀ s ∈ support g.setup.withQueryLog, IsQueryBoundP (A s.1) select n

/-- Account separately for setup and verification, including rejected requests. -/
def Game.Overhead (g : Game Public Request Error digest other)
    (select : ℕ ⊕ (D ⊕ K) → Prop) [DecidablePred select] (setup verify : ℕ) : Prop :=
  IsQueryBoundP g.setup select setup ∧
    ∀ s ∈ support g.setup.withQueryLog, ∀ x b, IsQueryBoundP (g.verify s.1 x b) select verify

/-- Bound the original adversary's calls to the two external oracles. -/
def Within (p : Protocol) (q : Budget) (A : Adversary p.duplex) : Prop :=
  p.duplex.Bounded otherCall q.tψ A ∧ p.duplex.Bounded digestCall q.tS A

end BinaryJoltQed.Trust.Noninteractive
