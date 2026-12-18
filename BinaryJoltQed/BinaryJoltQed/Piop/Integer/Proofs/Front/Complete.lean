import BinaryJoltQed.Piop.Integer.Proofs.Front.Batch

/-! # Perfect completeness of the two integer Sum-checks

The scripts below name the continuations of `modularFront` at the loop boundaries.
Their composition is definitionally the original script.
-/

namespace BinaryJoltQed.Piop.Integer.Front

open Interactive Interaction OracleComp
open scoped Interactive.Choreo.ProtocolNotation

set_option exponentiation.threshold 320

variable (s : IntegerSystem) (q : ℕ)

/-- The value word and the final inner-product check. -/
def report : Choreo.OracleScript (BitRoundState s q s.logBits) (integerBitsOracle s)
    (BitQuery s) (integerBitsOracle s) bitValueProtocolSpec :=
  protocol
    input x, oracles tables
    prover sends value : Word :=
      encodeResidue q (multilinearAt x.challenges (s.bitTable q tables))
    verifier checks "canonical value word" : (decodeWord q value).isSome
    verifier checks "inner check" :
      x.claim = queryWeightAt s x x.challenges * decodeWordOrZero q value
    output ⟨q, x.challenges, decodeWordOrZero q value⟩, oracles tables

/-- The inner loop followed by its terminal check. -/
def bits : Choreo.OracleScript (BitRoundState s q 0) (integerBitsOracle s)
    (BitQuery s) (integerBitsOracle s)
    (Choreo.repeatProtocolSpec (fun _ => innerRoundProtocolSpec) s.logBits bitValueProtocolSpec) :=
  Choreo.repeatUp (T := BitRoundState s q) (B := fun _ => integerBitsOracle s)
    (W := fun _ => Unit) (p := fun _ => innerRoundProtocolSpec) s.logBits
    (bitRound s q) (report s q)

/-- Form values, batching challenge and the inner loop. -/
def query : Choreo.OracleScript (RecordRoundState s q s.logRecords) (integerBitsOracle s)
    (BitQuery s) (integerBitsOracle s) (queryProtocolSpec s) :=
  protocol
    input x, oracles tables
    prover sends claims : Fin s.equationCount → FormSide → Word :=
      fun e l => encodeResidue q (s.formAt q tables e l x.challenges)
    verifier checks "canonical claim words" :
      ∀ e l, (decodeWord q (claims e l)).isSome
    verifier checks "outer check" :
      x.claim = ∑ e, x.equationWeight e *
        (decodeWordOrZero q (claims e .left) * decodeWordOrZero q (claims e .right) -
          decodeWordOrZero q (claims e .output))
    verifier sends challenge weights : Fin (3 * s.equationCount) → WideDraw
    run (fun _ => bits s q (initialBitState s x.challenges
      (fun e l => decodeWordOrZero q (claims e l)) weights))

/-- The outer loop followed by the claim and bit checks. -/
def records : Choreo.OracleScript (RecordRoundState s q 0) (integerBitsOracle s)
    (BitQuery s) (integerBitsOracle s)
    (Choreo.repeatProtocolSpec (fun _ => outerRoundProtocolSpec) s.logRecords (queryProtocolSpec s)) :=
  Choreo.repeatUp (T := RecordRoundState s q) (B := fun _ => integerBitsOracle s)
    (W := fun _ => Unit) (p := fun _ => outerRoundProtocolSpec) s.logRecords
    (recordRound s q) (query s q)

/-- The continuation starts the outer loop at the sampled point. -/
def afterJoint : Choreo.OracleScript (ℕ × (Fin s.jointDrawCount → WideDraw)) (integerBitsOracle s)
    (BitQuery s) (integerBitsOracle s)
    (Choreo.repeatProtocolSpec (fun _ => outerRoundProtocolSpec) s.logRecords (queryProtocolSpec s))
  | (p, g) => records s p (initialRecordState s p g)

/-- Truth of the residual claim at a given prefix of record challenges. -/
def recordLang (j : ℕ) : Set (RecordRoundState s q j × s.Bits) :=
  {x | x.1.claim = recordSum x.2 x.1}

/-- Truth of the product claim at a given prefix of bit challenges. -/
def bitLang (j : ℕ) : Set (BitRoundState s q j × s.Bits) :=
  {x | x.1.claim = bitSum x.2 x.1}

variable {s q}

/-- Honest record coefficients are canonical and give the next cofactor. -/
private theorem record_complete (pos : 0 < q) (fits : q < 2 ^ 128) (i : Fin s.logRecords) :
    Choreo.PerfectlyComplete (recordRound s q i)
      {x | x.1 ∈ recordLang s q i} {x | x.1 ∈ recordLang s q (i.val + 1)} := by
  rintro ⟨x, b⟩ w valid obs ho
  change x.claim = recordSum b x at valid
  simp only [Choreo.jointRun, recordRound, recordRoundOn, Choreo.withInputOracles,
    Choreo.jointRunAux_check, Choreo.jointRunAux, Choreo.liftUnif_pure, pure_bind,
    mem_support_bind_iff, Choreo.support_simulateQ_liftChalMessage,
    Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at ho
  obtain ⟨_, ⟨_, ⟨d, -, _, rfl, rfl⟩, rfl⟩, rfl⟩ := ho
  dsimp only [Choreo.VerifierComp.eval, OracleMap.weaken, Choreo.PrefixOf.map, OracleMap.comp,
    OracleMap.id, Function.comp_apply, id_eq]
  simp only [decode_encode pos fits, Option.isSome_some, and_self, decide_true, Bool.and_true]
  refine ⟨rfl, ?_⟩
  change (nextRecordState s i x _ _ d).claim = recordAt b x (decodeWide q d)
  simp only [nextRecordState, decodeWordOrZero, decode_encode pos fits, Option.getD_some,
    valid, record_poly b i]

/-- Honest bit coefficients are canonical and give the next product sum. -/
private theorem bit_complete (pos : 0 < q) (fits : q < 2 ^ 128) (i : Fin s.logBits) :
    Choreo.PerfectlyComplete (bitRound s q i)
      {x | x.1 ∈ bitLang s q i} {x | x.1 ∈ bitLang s q (i.val + 1)} := by
  rintro ⟨x, b⟩ w valid obs ho
  change x.claim = bitSum b x at valid
  simp only [Choreo.jointRun, bitRound, bitRoundOn, Choreo.withInputOracles,
    Choreo.jointRunAux_check, Choreo.jointRunAux, Choreo.liftUnif_pure, pure_bind,
    mem_support_bind_iff, Choreo.support_simulateQ_liftChalMessage,
    Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at ho
  obtain ⟨_, ⟨_, ⟨d, -, _, rfl, rfl⟩, rfl⟩, rfl⟩ := ho
  dsimp only [Choreo.VerifierComp.eval, OracleMap.weaken, Choreo.PrefixOf.map, OracleMap.comp,
    OracleMap.id, Function.comp_apply, id_eq]
  simp only [decode_encode pos fits, Option.isSome_some, and_self, decide_true, Bool.and_true]
  refine ⟨rfl, ?_⟩
  change (nextBitState s i x _ _ d).claim = bitAt b x (decodeWide q d)
  simp only [nextBitState, decodeWordOrZero, decode_encode pos fits, Option.getD_some,
    valid, bit_poly b i]

/-- The message at the end of the inner loop is the actual bit extension. -/
private theorem report_complete (pos : 0 < q) (fits : q < 2 ^ 128) :
    Choreo.PerfectlyComplete (report s q)
      {x | x.1 ∈ bitLang s q s.logBits} {x | x.1 ∈ bitQueryLanguage s} := by
  rintro ⟨x, b⟩ w valid obs ho
  change x.claim = bitSum b x at valid
  rw [bit_finish] at valid
  simp only [Choreo.jointRun, report, Choreo.withInputOracles, Choreo.jointRunAux,
    Choreo.liftUnif_pure, pure_bind, mem_support_bind_iff, Choreo.support_simulateQ_liftChalMessage,
    mem_support_pure_iff] at ho
  obtain ⟨_, rfl, rfl⟩ := ho
  simp only [OracleMap.weaken,
    Choreo.PrefixOf.map, OracleMap.comp, OracleMap.id, Function.comp_apply, decodeWordOrZero,
    decode_encode pos fits, Option.getD_some, valid, Option.isSome_some, decide_true]
  exact ⟨rfl, rfl⟩

/-- Iterating the inner invariant through the value check gives a true query. -/
private theorem bits_complete (pos : 0 < q) (fits : q < 2 ^ 128) :
    Choreo.PerfectlyComplete (bits s q)
      {x | x.1 ∈ bitLang s q 0} {x | x.1 ∈ bitQueryLanguage s} :=
  Choreo.PerfectlyComplete.repeatUp (m := .oracle) (T := BitRoundState s q)
    (B := fun _ => integerBitsOracle s) (W := fun _ => Unit) (p := fun _ => innerRoundProtocolSpec)
    s.logBits (fun j => {x | x.1 ∈ bitLang s q j}) (bit_complete pos fits) (report_complete pos fits)

/-- The honest form claims pass the outer check and initialize a true inner sum. -/
private theorem query_complete (pos : 0 < q) (fits : q < 2 ^ 128) :
    Choreo.PerfectlyComplete (query s q)
      {x | x.1 ∈ recordLang s q s.logRecords} {x | x.1 ∈ bitQueryLanguage s} := by
  rintro ⟨x, b⟩ w valid obs ho
  change x.claim = recordSum b x at valid
  rw [record_finish, IntegerSystem.constraintAt] at valid
  simp only [Choreo.jointRun, query, Choreo.withInputOracles, Choreo.jointRunAux_check,
    Choreo.jointRunAux, Choreo.liftUnif_pure, pure_bind, mem_support_bind_iff,
    Choreo.support_simulateQ_liftChalMessage, Choreo.support_simulateQ_liftChalChallenge,
    mem_support_pure_iff] at ho
  obtain ⟨_, ⟨g, -, result, run, rfl⟩, rfl⟩ := ho
  simp only [OracleMap.weaken, Choreo.PrefixOf.map, OracleMap.comp, OracleMap.id,
    Function.comp_apply, decodeWordOrZero, decode_encode pos fits, Option.getD_some, valid,
    Option.isSome_some, decide_true, implies_true, Bool.and_true] at run
  let y := initialBitState s x.challenges (fun e l => s.formAt q b e l x.challenges) g
  have init : y.claim = bitSum b y := (bit_start b y).symm
  exact bits_complete pos fits (y, b) w init result run

/-- Outer rounds preserve the claim needed by the form checks. -/
private theorem records_complete (pos : 0 < q) (fits : q < 2 ^ 128) :
    Choreo.PerfectlyComplete (records s q)
      {x | x.1 ∈ recordLang s q 0} {x | x.1 ∈ bitQueryLanguage s} :=
  Choreo.PerfectlyComplete.repeatUp (m := .oracle) (T := RecordRoundState s q)
    (B := fun _ => integerBitsOracle s) (W := fun _ => Unit) (p := fun _ => outerRoundProtocolSpec)
    s.logRecords (fun j => {x | x.1 ∈ recordLang s q j}) (record_complete pos fits)
    (query_complete pos fits)

/-- The joint draw leaves the modular relation unchanged, including at length zero. -/
private theorem joint_complete (s : IntegerSystem) (n : ℕ) :
    Choreo.PerfectlyComplete (drawJointOn (integerBitsOracle s) n) (modularRelation s)
      {x | ((x.1.1.1, x.1.2), x.2) ∈ modularRelation s} := by
  cases n <;> simp only [jointDrawProtocolSpecOf, drawJointOn] <;> rintro ⟨q, b⟩ w valid obs ho
  · simp only [Choreo.jointRun, Choreo.jointRunAux,
      mem_support_pure_iff] at ho
    subst obs
    exact ⟨rfl, valid⟩
  · simp only [Choreo.jointRun, Choreo.jointRunAux,
      mem_support_bind_iff, Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at ho
    obtain ⟨_, -, _, rfl, rfl⟩ := ho
    exact ⟨rfl, valid⟩

/-- The modular script composes the joint draw and both loops. -/
theorem modular_complete (s : IntegerSystem) :
    Choreo.PerfectlyComplete (modularFront s) (modularRelation s)
      {x | x.1 ∈ bitQueryLanguage s} := by
  refine Choreo.PerfectlyComplete.bind (s₂ := afterJoint s) (joint_complete s _) ?_
  rintro ⟨⟨q, g⟩, b⟩ w ⟨pos, fits, valid⟩
  exact records_complete pos fits (initialRecordState s q g, b) w (joint_valid b valid g)

end BinaryJoltQed.Piop.Integer.Front
