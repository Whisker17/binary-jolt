import BinaryJoltQed.Piop.Composition.Defs.Reduction.CrossingRegistrationSlots
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Registered
import BinaryJoltQed.Piop.Straddle.Proofs.ValueCheck.Identity

/-!
# Crossing responses and the slot products

The value check rejects before the coefficient draw. On success, the continuation
receives the response and the three new coefficients on the unchanged oracles.
With live pointers in range, the honest response passes at any zero of the value polynomial.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles
open Spec.Epoch1 (PlacedHeader)
open Straddle (Family ValueFields)

variable {bundle out : OracleBundle} {frame : PlacedHeader} {family : Family}
    {Result : Type} {tail : OracleProtocolSpec}

/-- The rejecting transcript ends at the message, even if the next batch has challenges. -/
theorem reject (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : Sample frame family → Script bundle out Result tail)
    (x : Point frame family) (msg : Message family) (bad : decode family msg = none)
    (data : bundle.Data) :
    ((afterMessage stop next x msg none bad).eval data ⟨⟩).1.all Choreo.VerifierCheck.holds =
      false := by
  rfl

/-- The next three coordinates are precisely the trace, low and high coefficients. -/
theorem accept (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : Sample frame family → Script bundle out Result tail)
    (x : Point frame family) (msg : Message family) (sent : ValueFields F128)
    (ok : decode family msg = some sent) (coefficients : Fin 3 → F128)
    (data : bundle.Data) (tr : OracleTranscript tail) :
    (afterMessage stop next x msg (some sent) ok).eval data ⟨coefficients, tr⟩ =
      (next ⟨x, msg, sent, ok, coefficients⟩).eval data tr := rfl

/-- An absent family makes no move. -/
theorem absent (zero : frame.ranks family = 0) :
    reservedSpec frame family tail = tail := by
  simp [reservedSpec, portGeometry, zero]

/-- A positive reservation runs the full protocol, irrespective of its live count. -/
theorem reserved_positive (positive : frame.ranks family ≠ 0) :
    reservedSpec frame family tail = oneSpec frame family tail := by
  simp [reservedSpec, portGeometry, positive]

private theorem decode_encode (v : ValueFields F128)
    (delta : v.delta.isSome = decide (family = .store)) (zero : v.total = 0) :
    decode family (encode v family) = some v := by
  obtain ⟨t, l, h, d⟩ := v
  cases family <;> cases d <;> simp at delta
  · simp only [decode, encode, arity, List.ofFn_succ, List.ofFn_zero]
    change t + l + h + (0 : F128) = 0 at zero
    rw [add_zero] at zero
    change Straddle.readValues .load [t, l, h] = some ⟨t, l, h, none⟩
    simp only [Straddle.readValues, ite_eq_left zero]
  · simp only [decode, encode, arity, List.ofFn_succ, List.ofFn_zero]
    rename_i inc
    change t + l + h + inc = 0 at zero
    change Straddle.readValues .store [t, l, h, inc] = some ⟨t, l, h, some inc⟩
    simp only [Straddle.readValues, ite_eq_left zero]

variable {admitted : Admitted} {view : Reduce.Cycles.TableView admitted bundle}
    (placed : Placement view) (sources : Sources bundle)

/-- Verification reads the prover's actual vector at the sampled point. -/
theorem one_eval (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : Sample placed.frame family → Script bundle out Result tail)
    (x : Point placed.frame family) (msg : Message family)
    (data : bundle.Data) (tr : OracleTranscript (afterSpec tail (decode family msg))) :
    (one placed sources family stop next).eval data ⟨x, msg, tr⟩ =
      (afterMessage stop next x msg (decode family msg) rfl).eval data tr := rfl

/-- The honest response passes whenever the live pointers are in range and the
tested polynomial vanishes. -/
theorem honest_checked (data : bundle.Data) (x : Point placed.frame family)
    (inside : ∀ i < (placed.frame.census family).live,
      sources.pointer family i < 2 ^ admitted.logT)
    (zero : Straddle.valuePoly (shape placed.frame family)
      (placedSources placed sources data family) (records x) (theta x) = 0) :
    decode family (honest placed sources family x data) =
      some (Straddle.trueFields admitted.logT (shape placed.frame family)
        (placedSources placed sources data family) (records x) (theta x)) := by
  apply decode_encode
  · exact Straddle.trueFields_delta _ _ _ _ _
  · exact (Straddle.trueFields_total admitted.logT (shape placed.frame family)
      (placedSources placed sources data family)
      ⟨placed.frame.census_live_le_ranks family, placed.frame.ranks_le_pow family⟩
      inside (records x) (theta x)).trans zero

/-- The honest response uses the very trace and old words of the registered products. -/
theorem witness_eq (data : bundle.Data) (sample : Sample placed.frame family) :
    registeredWitness (sample.gather sources) data
      (placedSources placed sources data family).committed =
      placedSources placed sources data family := rfl

/-- The registration keeps the store target unscaled, independently of the three
coefficients used for the slot products. -/
theorem Sample.shares (sample : Sample frame family) (sources : Sources bundle) :
    let c := sample.gather sources
    c.gather.value = sample.coefficients 0 * sample.sent.trace ∧
    c.ram.value = sample.coefficients 1 * sample.sent.low +
      sample.coefficients 2 * sample.sent.high ∧
    c.sent.delta = sample.sent.delta ∧ c.sent.delta.isSome = decide (family = .store) :=
  ⟨rfl, rfl, rfl, Straddle.readValues_delta (values := List.ofFn sample.message) sample.checked⟩

/-- The slot prefix sees any earlier M gathers first, followed by the trace and RAM
pair of each selected family, including a store without a load. -/
theorem gather_order {logT : ℕ} (earlier : Earlier frame bundle logT)
    (samples : Selections frame) :
    (register earlier sources samples).gathers =
      earlier.provider.toList.flatMap Join.Provider.gathers ++
        (register earlier sources samples).crossings.flatMap (fun c => [c.gather, c.ram]) := by
  unfold Join.Registered.gathers Join.Registered.scalar Join.Registered.ram
    Join.Registered.crossings
  simp only [register, Option.toList_none, List.append_nil]
  cases samples.load.entry sources <;> cases samples.store.entry sources <;> rfl

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
