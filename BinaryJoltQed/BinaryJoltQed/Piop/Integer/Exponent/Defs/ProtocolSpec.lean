import BinaryJoltQed.Piop.Integer.Defs.Composition
import BinaryJoltQed.Piop.Integer.Exponent.Defs.Layer
import BinaryJoltQed.Piop.Integer.Exponent.Defs.Sources

/-!
# Message and challenge types of the exponent argument

The exponent argument runs after the front modulo $q$
(`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic`):
1. the auxiliary oracle: the partial bits of the nonterminal levels;
2. the terminal partials, 128-bit words;
3. the column point $\kappa \in \mathbb{F}_{2^{128}}^C$;
4. the asserted roots of the $L - 1$ nonterminal levels;
5. the slot point $\sigma \in \mathbb{F}_{2^{128}}^s$;
6. $J$ arity-four layers: $C + 2j + s$ rounds of four coefficients and one challenge each, then the
   four child values and a two-coordinate selector;
7. the $F$ leaf values;
8. one coefficient per bit equation;
9. the split values of the combined claim.

Empty vectors make no move. Every challenge is drawn from $\mathbb{F}_{2^{128}}$.

## Main definitions

* `auxiliaryProtocolSpec`, `terminalPartialsProtocolSpec`, `columnPointProtocolSpec`,
  `assertedRootsProtocolSpec`, `slotPointProtocolSpec`: the moves before the layers.
* `layerCodec`, `layerChildrenProtocolSpec`, `selectorProtocolSpec`,
  `layerProtocolSpec`: one layer.
* `leafValuesProtocolSpec`, `combinationProtocolSpec`, `splitValuesProtocolSpec`,
  `leafProtocolSpec`: the moves after the layers.
* `exponentArgumentProtocolSpec`, `exponentFrontProtocolSpec`: the exponent argument without and
  with the auxiliary oracle.
* `fullBitzFrontProtocolSpec`, `idealFullBitzFrontProtocolSpec`: the whole front, from the prime
  to the pending claims.
* `fieldAtom`, `exponentFrontRoundError`, `fullBitzFrontRoundError`,
  `idealFullBitzFrontRoundError`: the round-by-round error charged to each challenge.

## Main results

This file states no theorems.
-/

namespace BinaryJoltQed.Piop.Integer

open scoped ENNReal
open Interactive Interaction PFunctor FreeM BF128Ghash

variable {inputLogBits : ℕ} (schedule : ExponentSchedule inputLogBits)

/-- The terminal partials $T_j$, one 128-bit word per terminal column.
`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::bind_terminal_partials` -/
abbrev terminalPartialsProtocolSpec : OracleProtocolSpec :=
  OracleProtocolSpec.message (Fin (2 ^ schedule.columnLog schedule.terminal) → Word) fun _ =>
    OracleProtocolSpec.done

/-- The verifier draws one point, omitting the move in dimension zero.
`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::draw_point` -/
def pointProtocolSpec : ℕ → OracleProtocolSpec
  | 0 => OracleProtocolSpec.done
  | dimension + 1 => OracleProtocolSpec.challenge (Fin (dimension + 1) → ConcreteBF128Ghash)
      OracleProtocolSpec.done

/-- The prover sends a vector of field elements only when it has entries. -/
def fieldValuesProtocolSpec : ℕ → OracleProtocolSpec
  | 0 => OracleProtocolSpec.done
  | count + 1 => OracleProtocolSpec.message (Fin (count + 1) → ConcreteBF128Ghash) fun _ =>
      OracleProtocolSpec.done

/-- The column point $\kappa$ of the batched forest. -/
abbrev columnPointProtocolSpec : OracleProtocolSpec := pointProtocolSpec schedule.maxColumnLog

/-- The asserted roots of the nonterminal levels.
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::bind_roots` -/
abbrev assertedRootsProtocolSpec : OracleProtocolSpec :=
  fieldValuesProtocolSpec schedule.nonterminalCount

/-- The slot point $\sigma$, empty for a single level. -/
abbrev slotPointProtocolSpec : OracleProtocolSpec := pointProtocolSpec schedule.slotLog

/-- The four child values at the end of a layer.
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::LayerVerifier::absorb_children` -/
abbrev layerChildrenProtocolSpec : OracleProtocolSpec :=
  OracleProtocolSpec.message (Fin 4 → ConcreteBF128Ghash) fun _ => OracleProtocolSpec.done

/-- The two-coordinate selector that combines the four children.
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::LayerVerifier::draw_child` -/
abbrev selectorProtocolSpec : OracleProtocolSpec :=
  OracleProtocolSpec.challenge (Fin 2 → ConcreteBF128Ghash) OracleProtocolSpec.done

/-- **One arity-four layer**: $C + 2j + s$ rounds, the children and the selector.
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::verify_layer` -/
abbrev layerProtocolSpec (layer : ℕ) : OracleProtocolSpec :=
  FreeM.append (layerCodec.sumcheckProtocolSpec (schedule.parentVars layer)) fun _ =>
    FreeM.append layerChildrenProtocolSpec fun _ => selectorProtocolSpec

/-- The leaf values $v_f$, one per slot.
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::bind_leaves` -/
abbrev leafValuesProtocolSpec : OracleProtocolSpec :=
  OracleProtocolSpec.message (Fin schedule.slotCount → ConcreteBF128Ghash) fun _ =>
    OracleProtocolSpec.done

/-- The coefficients of the bit equations, one per equation in `planned_claim_tables` order.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::draw_combination` -/
abbrev combinationProtocolSpec : OracleProtocolSpec :=
  OracleProtocolSpec.challenge (Fin schedule.equationCount → ConcreteBF128Ghash)
    OracleProtocolSpec.done

/-- One piece per source class in first-use order, then one per auxiliary table.
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::classes_for_tables` -/
def pieceCount (sources : LeafSources) : ℕ :=
  sources.classes.length + schedule.nonterminalCount

/-- A single piece takes the target directly. Multiple pieces each need a value.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::split_arity` -/
def splitArity (sources : LeafSources) : ℕ :=
  if 1 < pieceCount schedule sources then pieceCount schedule sources else 0

/-- The split values on the wire.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind` -/
abbrev splitValuesProtocolSpec (sources : LeafSources) : OracleProtocolSpec :=
  FreeM.append (fieldValuesProtocolSpec (splitArity schedule sources)) fun _ => OracleProtocolSpec.done

/-- The moves after the layers: the leaf values, the equation coefficients and the splits. -/
abbrev leafProtocolSpec (sources : LeafSources) : OracleProtocolSpec :=
  FreeM.append (leafValuesProtocolSpec schedule) fun _ =>
    FreeM.append (combinationProtocolSpec schedule) fun _ => splitValuesProtocolSpec schedule sources

/-- **The exponent argument after the auxiliary oracle**: the terminal partials, $\kappa$, the
asserted roots, $\sigma$, $J$ layers, then `leafProtocolSpec`. -/
abbrev exponentArgumentProtocolSpec (sources : LeafSources) : OracleProtocolSpec :=
  FreeM.append (terminalPartialsProtocolSpec schedule) fun _ =>
    FreeM.append (columnPointProtocolSpec schedule) fun _ =>
      FreeM.append (assertedRootsProtocolSpec schedule) fun _ =>
        FreeM.append (slotPointProtocolSpec schedule) fun _ =>
          Choreo.repeatProtocolSpec (layerProtocolSpec schedule) schedule.layerCount
            (leafProtocolSpec schedule sources)

/-- The schedule requires the oracle exactly when a level has undisclosed partials. -/
def ExponentSchedule.hasAuxiliary : Bool := decide (0 < schedule.nonterminalCount)

/-- The auxiliary commitment, omitted for one level.
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::commit_session` -/
def payloadProtocolSpec : Bool → OracleProtocolSpec
  | false => OracleProtocolSpec.done
  | true => auxiliaryProtocolSpec schedule.AuxiliaryPayload schedule.auxiliaryInterface

/-- The exponent argument sends the optional payload before the first exponent challenge. -/
abbrev exponentFrontProtocolSpec (sources : LeafSources) : OracleProtocolSpec :=
  FreeM.append (payloadProtocolSpec schedule schedule.hasAuxiliary) fun _ =>
    exponentArgumentProtocolSpec schedule sources

/-- **The whole front with Rust's prime source**: the prime, the front modulo $q$, then the
exponent argument. `crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic` -/
abbrev fullBitzFrontProtocolSpec (source : PrimeSource) (system : IntegerSystem)
    (schedule : ExponentSchedule system.logBits) (sources : LeafSources) :
    OracleProtocolSpec :=
  FreeM.append (bitzFrontProtocolSpec source system) fun _ =>
    exponentFrontProtocolSpec schedule sources

/-- **The whole front with the ideal sampler**. -/
abbrev idealFullBitzFrontProtocolSpec (interval : SamplingInterval) (system : IntegerSystem)
    (schedule : ExponentSchedule system.logBits) (sources : LeafSources) :
    OracleProtocolSpec :=
  FreeM.append (idealBitzFrontProtocolSpec interval system) fun _ =>
    exponentFrontProtocolSpec schedule sources

/-! ### Uniform challenges -/

/-- Every nonempty point is uniform on its field power. -/
noncomputable instance pointUniformChallenges : (dimension : ℕ) →
    Choreo.HasUniformChallenges (pointProtocolSpec dimension)
  | 0 => Choreo.HasUniformChallenges.done
  | dimension + 1 => Choreo.HasUniformChallenges.challenge
      (Fin (dimension + 1) → ConcreteBF128Ghash) OracleProtocolSpec.done

/-- Neither branch of a vector message has a challenge. -/
instance fieldValuesUniformChallenges : (count : ℕ) →
    Choreo.HasUniformChallenges (fieldValuesProtocolSpec count)
  | 0 => Choreo.HasUniformChallenges.done
  | count + 1 => Choreo.HasUniformChallenges.message
      (Fin (count + 1) → ConcreteBF128Ghash) (fun _ => OracleProtocolSpec.done)

/-- Neither branch of the auxiliary commitment has a challenge. -/
instance payloadUniformChallenges : (present : Bool) →
    Choreo.HasUniformChallenges (payloadProtocolSpec schedule present)
  | false => Choreo.HasUniformChallenges.done
  | true => Choreo.HasUniformChallenges.oracle schedule.AuxiliaryPayload
      schedule.auxiliaryInterface OracleProtocolSpec.done

/-- Every challenge of a layer is uniform on $\mathbb{F}_{2^{128}}$ or its powers. -/
noncomputable instance layerUniformChallenges (layer : ℕ) :
    Choreo.HasUniformChallenges (layerProtocolSpec schedule layer) :=
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance

/-- Every challenge after the layers is uniform. -/
noncomputable instance leafUniformChallenges (sources : LeafSources) :
    Choreo.HasUniformChallenges (leafProtocolSpec schedule sources) :=
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
    @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance

/-- Every challenge of the exponent argument after the auxiliary oracle is uniform. -/
noncomputable instance exponentArgumentUniformChallenges (sources : LeafSources) :
    Choreo.HasUniformChallenges (exponentArgumentProtocolSpec schedule sources) :=
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
    @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
        @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
          @Choreo.HasUniformChallenges.repeatProtocolSpec _ _ _
            (fun layer => layerUniformChallenges schedule layer)
            (leafUniformChallenges schedule sources)

/-- Every challenge of the exponent argument is uniform. -/
noncomputable instance exponentFrontUniformChallenges (sources : LeafSources) :
    Choreo.HasUniformChallenges (exponentFrontProtocolSpec schedule sources) :=
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
    exponentArgumentUniformChallenges schedule sources

/-- Every challenge of the whole front with Rust's prime source is uniform. -/
noncomputable instance fullBitzFrontUniformChallenges (source : PrimeSource)
    (system : IntegerSystem) (schedule : ExponentSchedule system.logBits)
    (sources : LeafSources) :
    Choreo.HasUniformChallenges (fullBitzFrontProtocolSpec source system schedule sources) :=
  @Choreo.HasUniformChallenges.append _ _ (bitzFrontUniformChallenges source system) fun _ =>
    exponentFrontUniformChallenges schedule sources

/-- Every challenge of the whole front with the ideal sampler is uniform. -/
noncomputable instance idealFullBitzFrontUniformChallenges (interval : SamplingInterval)
    (system : IntegerSystem) (schedule : ExponentSchedule system.logBits)
    (sources : LeafSources) :
    Choreo.HasUniformChallenges
      (idealFullBitzFrontProtocolSpec interval system schedule sources) :=
  @Choreo.HasUniformChallenges.append _ _ (idealBitzFrontUniformChallenges interval system)
    fun _ => exponentFrontUniformChallenges schedule sources

/-! ### Errors -/

/-- The probability $1/|\mathbb{F}_{2^{128}}| = 2^{-128}$ that a uniform field element takes a
given value. -/
noncomputable def fieldAtom : ℝ≥0∞ := ((2 : ℝ≥0∞) ^ 128)⁻¹

/-- The error of each challenge of a layer: $4/2^{128}$ per round, for a round polynomial of
degree four, and $2/2^{128}$ for the selector. -/
noncomputable def layerRoundError (layer : ℕ) :
    ChallengeNode oracleRoles (layerProtocolSpec schedule layer) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (layerCodec.sumcheckProtocolSpec (schedule.parentVars layer))
    (fun _ => FreeM.append layerChildrenProtocolSpec fun _ => selectorProtocolSpec)
    (layerCodec.sumcheckRbrError (schedule.parentVars layer)) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles layerChildrenProtocolSpec
    (fun _ => selectorProtocolSpec) (fun _ => 0) fun _ _ => 2 * fieldAtom

/-- The error of each challenge after the layers: $1/2^{128}$ for the equation coefficients, whose
discrepancy is linear in them. -/
noncomputable def leafRoundError (sources : LeafSources) :
    ChallengeNode oracleRoles (leafProtocolSpec schedule sources) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (leafValuesProtocolSpec schedule)
    (fun _ => FreeM.append (combinationProtocolSpec schedule) fun _ =>
      splitValuesProtocolSpec schedule sources) (fun _ => 0) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (combinationProtocolSpec schedule)
    (fun _ => splitValuesProtocolSpec schedule sources) (fun _ => fieldAtom) fun _ _ => 0

/-- **The error of each challenge of the exponent argument**, by the ledger of spec section 9.4
(`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::grind_sites):
* the column point $\kappa$: $C/2^{128}$;
* the slot point $\sigma$: $s/2^{128}$;
* each layer round: $4/2^{128}$, and each selector: $2/2^{128}$;
* the equation coefficients: $1/2^{128}$.
The auxiliary oracle, the partials, the roots, the leaf values and the splits draw nothing. -/
noncomputable def exponentFrontRoundError (sources : LeafSources) :
    ChallengeNode oracleRoles (exponentFrontProtocolSpec schedule sources) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (payloadProtocolSpec schedule schedule.hasAuxiliary)
    (fun _ => exponentArgumentProtocolSpec schedule sources) (fun _ => 0) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (terminalPartialsProtocolSpec schedule)
    (fun _ => FreeM.append (columnPointProtocolSpec schedule) fun _ =>
      FreeM.append (assertedRootsProtocolSpec schedule) fun _ =>
        FreeM.append (slotPointProtocolSpec schedule) fun _ =>
          Choreo.repeatProtocolSpec (layerProtocolSpec schedule) schedule.layerCount
            (leafProtocolSpec schedule sources))
    (fun _ => 0) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (columnPointProtocolSpec schedule)
    (fun _ => FreeM.append (assertedRootsProtocolSpec schedule) fun _ =>
      FreeM.append (slotPointProtocolSpec schedule) fun _ =>
        Choreo.repeatProtocolSpec (layerProtocolSpec schedule) schedule.layerCount
          (leafProtocolSpec schedule sources))
    (fun _ => (schedule.maxColumnLog : ℝ≥0∞) * fieldAtom) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (assertedRootsProtocolSpec schedule)
    (fun _ => FreeM.append (slotPointProtocolSpec schedule) fun _ =>
      Choreo.repeatProtocolSpec (layerProtocolSpec schedule) schedule.layerCount
        (leafProtocolSpec schedule sources))
    (fun _ => 0) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (slotPointProtocolSpec schedule)
    (fun _ => Choreo.repeatProtocolSpec (layerProtocolSpec schedule) schedule.layerCount
      (leafProtocolSpec schedule sources))
    (fun _ => (schedule.slotLog : ℝ≥0∞) * fieldAtom) fun _ =>
  Choreo.repeatNodes (M := fun _ => ℝ≥0∞) (roles := oracleRoles)
    (p := layerProtocolSpec schedule) schedule.layerCount (leafProtocolSpec schedule sources)
    (fun layer => layerRoundError schedule layer) (leafRoundError schedule sources)

/-- **The error of each challenge of the whole front with Rust's prime source**:
`bitzFrontRoundError`, then `exponentFrontRoundError`. -/
noncomputable def fullBitzFrontRoundError (source : PrimeSource) (system : IntegerSystem)
    (schedule : ExponentSchedule system.logBits) (sources : LeafSources) :
    ChallengeNode oracleRoles (fullBitzFrontProtocolSpec source system schedule sources) →
      ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (bitzFrontProtocolSpec source system)
    (fun _ => exponentFrontProtocolSpec schedule sources) (bitzFrontRoundError source system)
    fun _ => exponentFrontRoundError schedule sources

/-- **The error of each challenge of the whole front with the ideal sampler**:
`idealBitzFrontRoundError`, then `exponentFrontRoundError`. -/
noncomputable def idealFullBitzFrontRoundError (interval : SamplingInterval)
    (system : IntegerSystem) (schedule : ExponentSchedule system.logBits)
    (sources : LeafSources) :
    ChallengeNode oracleRoles (idealFullBitzFrontProtocolSpec interval system schedule sources) →
      ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (idealBitzFrontProtocolSpec interval system)
    (fun _ => exponentFrontProtocolSpec schedule sources)
    (idealBitzFrontRoundError interval system)
    fun _ => exponentFrontRoundError schedule sources

end BinaryJoltQed.Piop.Integer
