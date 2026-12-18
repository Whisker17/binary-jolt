import BinaryJoltQed.Piop.Composition.Defs.FrontPhases
import BinaryJoltQed.Piop.Composition.Proofs.Front
import BinaryJoltQed.Piop.Integer.Proofs.PrimePlan
import BinaryJoltQed.Piop.Integer.Proofs.Phases
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Hosted.Openings

/-!
# The configured BitZ argument

The prime is fixed or drawn uniformly from the primes of the selected interval. A single
level leaves the original commitment alone. More levels require the auxiliary commitment
after the modular reductions and before the first exponent challenge.

## Main definitions

* `idealInterval` uses the published endpoints and only a nonemptiness proof.
* `LivePlan.front` reads the logical vector from the placed records.
* `LivePlan.arithmetic` runs the prime and exponent checks and the sparse prologue.

## Main results

The statements for the live and empty branches are in `Statements.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Integer Integer.Records Integer.Bridge Spec Verifier.Transcript

/-- A uniform draw among all primes in the selected interval. The lower bound stored
here witnesses nonemptiness. The soundness statement separately requires the published
prime counts to justify the ledger price.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::choose` -/
def idealInterval (rank : Fin 12) (choice : Fin 5) : SamplingInterval where
  low := modulusLowAt rank choice
  high := modulusHighAt rank
  primeCountLower := 1
  low_ge := by revert rank choice; decide
  low_lt_high := by revert rank choice; decide
  high_lt := by revert rank; decide
  low_even := by revert rank choice; decide
  high_even := by revert rank; decide
  primeCountLower_pos := Nat.one_pos
  prime_count_lower_le := interval_nonempty rank choice

/-- A fixed plan makes no prime draw.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::ProthPrime::q0` -/
def fixedSource (rank : Fin 12) : Integer.PrimeSource :=
  .fixed (fixedPrimeAt rank) (prothPrimes_prime rank) (fixed_bounds rank).1 (fixed_bounds rank).2

/-- With a fixed prime the joint arithmetic challenge is the first draw.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::arithmetic_rows` -/
def PhaseMap.fixed (system : IntegerSystem) (rank : Fin 12) :
    PhaseMap (bitzFrontProtocolSpec (fixedSource rank) system) :=
  PhaseMap.append (primeProtocolSpec (fixedSource rank)) (modularFrontProtocolSpec system)
    (fun _ => none) (PhaseMap.modular system false)

namespace LivePlan

variable {shape : Spec.Shape} {inst : Instance shape} (live : LivePlan inst)

-- CHECK: crates/binary-jolt-verifier/src/bitz/leaves.rs::planned_classes
/-- The order of the source classes is the order of the first primitive reads. -/
def catalogue :
    SourceCatalogue (live.layout live.valid) live.sparse.leafSources := by
  have count := LeafProof.piece_count (admitted_sparse inst _ live.admitted_plan)
  refine Integer.Bridge.admittedCatalogue (live.layout live.valid) _ count ?_
  intro index
  have bound : index.val < live.sparse.layout.originalClasses.length := by
    rw [← count]
    exact index.isLt
  change ((live.sparse.layout.originalClasses[index.val]?).map fun entry => entry.2.kind).getD
    .native = _
  rw [List.getElem?_eq_getElem bound]
  rfl

/-- The logical projection of the original sheets. No prover-supplied values determine
the order of the sources or the auxiliary levels.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
def front : CommittedFront :=
  MachineProofs.committedFront (live.packing live.valid) live.placement_admitted
    live.sparse.schedule live.sparse.leafSources live.catalogue
    Unit Set.univ

/-- The sparse member descriptions determined by the split and the prologue draw.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify` -/
def members (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount) :=
  let stage := live.front.stage
  sparseBatch_exists stage.extended (stage.sparseShape split) (stage.sparseInput split)
    (stage.sourcesForSparse (stage.sparseShape split)) (stage.prologueOutput split prologue).2
    (configured_routing stage split).1.valid |>.choose

/-- Run the selected front followed by the one joint draw for comparisons, decoders,
sign extensions and auxiliary claims. The continuation sees the split even if that draw
has no coordinates.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic`,
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
def arithmetic
    (single : live.front.levels.nonterminalCount = 0 → (split : live.front.stage.Split) →
      SparseOutput Unit (live.front.stage.sparseShape split).drawCount → Batches (original shape))
    (multiple : live.front.levels.nonterminalCount ≠ 0 → (split : live.front.stage.Split) →
      SparseOutput Unit (live.front.stage.sparseShape split).drawCount →
        Batches live.front.stage.extended) : Batches (original shape) :=
  let stage := live.front.stage
  if one : live.front.levels.nonterminalCount = 0 then
    let next := fun result : Unit × stage.Split =>
      Batches.applyBatch (sparseDraw Unit stage.bundle (stage.sparseShape result.2).drawCount)
        result.1 (fun _ => some (Ledger.bridgeId .sparsePrologue)) (single one result.2)
    match live.plan.prime with
    | .fixed => Batches.applyBatch (stage.singleFront one (fixedSource live.plan.rank)) ()
        (PhaseMap.single stage (PhaseMap.fixed stage.plan.system live.plan.rank)) next
    | .sampled choice => Batches.applyBatch
        (stage.idealSingleFront one (idealInterval live.plan.rank choice)) ()
        (PhaseMap.single stage (PhaseMap.sampled stage.plan.system
          (idealInterval live.plan.rank choice))) next
  else
    let next := fun result : Unit × stage.Split =>
      Batches.applyBatch (sparseDraw Unit stage.extended (stage.sparseShape result.2).drawCount)
        result.1 (fun _ => some (Ledger.bridgeId .sparsePrologue)) (multiple one result.2)
    match live.plan.prime with
    | .fixed => Batches.applyBatch (stage.bitzFront (fixedSource live.plan.rank)) ()
        (PhaseMap.multiple stage (PhaseMap.fixed stage.plan.system live.plan.rank)) next
    | .sampled choice => Batches.applyBatch
        (stage.idealBitzFront (idealInterval live.plan.rank choice)) ()
        (PhaseMap.multiple stage (PhaseMap.sampled stage.plan.system
          (idealInterval live.plan.rank choice))) next

end LivePlan

end BinaryJoltQed.Piop.Composition
