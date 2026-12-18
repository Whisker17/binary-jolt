import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Value
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Payload

/-!
# The terminal check and the input language

The product and parity equations, together with the verifier's terminal check, imply the
original bit query.
-/

namespace BinaryJoltQed.Piop.Integer.ExponentModel

open BF128Ghash (ConcreteBF128Ghash)
local notation "F" => ConcreteBF128Ghash

open Interactive Interaction OracleComp Choreo
open scoped ENNReal

variable (s : LeafSources) (a : ExponentSchedule s.system.logBits)
  (mode : Option (AdvicePlacement s))
local notation "D" => OracleBundle.Data (exponentOracles s a)
local notation "V" => Fin (2 ^ a.columnLog a.terminal) → Word

/-- Choose either the Boolean bit query or the physical product and parity language. -/
def inputLanguage : Set (BitQuery s.system × s.bundle.Data) :=
  match mode with
  | none => {i | (i.1, s.bitsOf i.2) ∈ bitQueryLanguage s.system}
  | some placement => placement.queryLanguage a

/-- Successor tables are independent of the advice interpretation. -/
theorem entries_bits (d : D) : PartialBits (entries s a mode d) (frontTables s a d) := by
  intro l i
  cases mode <;> rfl

/-- Product and parity correctness plus the checked target imply the input query. -/
theorem query_of_checks (z : BitQuery s.system) (d : D) (v : V)
    (hq : 0 < z.prime) (ha : a.AdmitsModulus z.prime)
    (ht : a.terminalTarget z.point v = z.value)
    (hr : RootsHold a z.point (entries s a mode d) v)
    (hp : Parities a z.point (entries s a mode d) v) :
    (z, configuredData s a a.hasAuxiliary d) ∈ inputLanguage s a mode := by
  let b := frontTables s a d
  have hb := entries_bits s a mode d
  have hc := checks_of_roots a z.point _ b v hb hr hp
  have he : z.value = wordValue a z.point b v 0 := by
    rw [← ht]
    apply terminal_value a z.point b v hq
    intro l hpos hl j hj
    cases l with
    | zero => omega
    | succ l =>
      exact (checks_bits a z.point _ b v hq ha _ j hl (hb l)).mp (hc _ _ hl hj)
  cases mode with
  | none =>
    change z.value = multilinearAt z.point (s.system.bitTable z.prime
      (s.bitsOf (configuredData s a a.hasAuxiliary d)))
    rw [he, exact_value a z.point b v hq 0 (Nat.zero_le _) (fun j hj =>
      (checks_bits a z.point (entries s a none d) b v hq ha 0 j (Nat.zero_le _)
        (fun _ => rfl)).mp (hc _ _ (Nat.zero_le _) hj))]
    exact inputLevelValue_eq _ a _ z.point _
  | some placement =>
    refine ⟨fun j => word a b v 0 j, he, fun j => ?_⟩
    have h := hc 0 j (Nat.zero_le _) j.isLt
    exact ⟨h.1, (cast_parity _).symm.trans h.2⟩

/-- Every word equals the corresponding integer partial on live columns. -/
def ExactWords (z : BitQuery s.system) (v : V) (d : D) : Prop :=
  ∀ l ≤ a.nonterminalCount, ∀ j < 2 ^ a.columnLog l,
    (word a (frontTables s a d) v l j).val =
      a.partialSum z.point l (frontTables s a d l) j

/-- The oracle extension keeps the initial relation and carries the honest partial bits. -/
def HonestInput (z : BitQuery s.system) (d : D) : Prop :=
  let data := configuredData s a a.hasAuxiliary d
  ((z, data), ()) ∈ exponentRelation s a ∧
    (0 < a.nonterminalCount → auxiliaryData s a a.hasAuxiliary d =
      a.honestPayload z.point (s.bitsOf data))

/-- The committed bits and terminal words give exact partials at every level. -/
theorem exact_honest (z : BitQuery s.system) (d : D) (h : HonestInput s a z d) :
    ExactWords s a z (a.honestTerminalPartials z.point (frontTables s a d)) d :=
  honest_words a z.point (frontTables s a d) h.1.1 h.1.2.1 (honest_chain a z.point _ _ h.2)

/-- An honest disclosure passes the terminal target check. -/
theorem honest_target (z : BitQuery s.system) (d : D) (h : HonestInput s a z d) :
    a.terminalTarget z.point (a.honestTerminalPartials z.point (frontTables s a d)) = z.value := by
  have he := exact_honest s a z d h
  let b := frontTables s a d
  let v := a.honestTerminalPartials z.point b
  rw [terminal_value a z.point b v h.1.1 (fun l _ => he l),
    exact_value a z.point b v h.1.1 0 (Nat.zero_le _) (he 0 (Nat.zero_le _))]
  exact (inputLevelValue_eq s.system a _ z.point
    (s.bitsOf (configuredData s a a.hasAuxiliary d))).trans h.1.2.2.symm

end BinaryJoltQed.Piop.Integer.ExponentModel
