import BinaryJoltQed.Spec.Defs.Plan
import Batteries.Tactic.OpenPrivate

/-!
# An exponent schedule within the work budget for shared M tables of `2^n` bits with `7 ≤ n ≤ 36`

For each bit exponent from 7 through 36, `affordableChain` finds a schedule in the planner's
list of candidates. The bound includes the largest charge for sampling a prime.
-/

namespace BinaryJoltQed.Spec

open Piop.Integer hiding choosePrime
open Piop.Integer.Records (MLayout Block)
open private frontier checkedSchedule levelChains scaledWork levelWork auxiliaryCost
  primeCost scheduleCost ScheduleCost.reservation samplerCharge choosePrime projectionBits primeSites
  frontProducts sparseCost Candidate Candidate.plan priceSchedule bestSchedule from BinaryJoltQed.Spec.Defs.Plan

/-- Upper bound on the reservation using the shared layout's census limits.
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::select`,
`crates/binary-jolt-verifier/src/bitz/leaves.rs::combination_transcript_bytes` -/
def reservationBound {n : ℕ} (chain : ExponentSchedule n) : ℕ :=
  let layers := chain.layerCount
  let rounds := ((List.range layers).map chain.parentVars).sum
  let forest := chain.nonterminalCount + chain.slotCount + 4 * (rounds + layers)
  let columns := 2 ^ chain.columnLog chain.terminal
  let plain := 16 * (forest + columns + (3 * 52 + 2 * 27 + 2 * n + 1) + 300)
  let absorbed := plain + 16 * (layers + 2)
  let perms := 27 + n + 3 + 50 + (absorbed + 127) / 128 + (16 * chain.equationCount + 127) / 128
  let levels := ((List.range chain.levelCount).map (levelWork chain)).sum
  (levels + scaledWork (5 * rounds + 6 * layers) 0 0 rounds +
    scaledWork 300 4000 0 perms + 24) / 25

/-- A chain in the prime tables, within the default version's row cap, that can pay even the
largest sampler charge.
`crates/binary-jolt-verifier/src/bitz/plan/version.rs::BitzVersion::r_log_cap_for` -/
def affordable {n : ℕ} (chain : ExponentSchedule n) : Bool :=
  decide (0 < chain.maxRowLog ∧ chain.maxRowLog - 1 < 12 ∧ chain.maxRowLog ≤ rowLogCap n) &&
    (auxiliaryCost (exponentLevels chain)).isSome &&
    decide (reservationBound chain + 22500 ≤ workBudget)

/-- A structurally recursive version of the legacy space splitter for kernel reduction. -/
private def splitWords (line : String) (start pos : String.Pos.Raw) (acc : List String) :
    ℕ → Option (List String)
  | 0 => none
  | fuel + 1 =>
    if pos.atEnd line then some ((start.extract line pos :: acc).reverse)
    else if pos.get line == ' ' then
      splitWords line (pos.next line) (pos.next line)
        (start.extract line ((pos.next line).unoffsetBy ⟨1⟩) :: acc) fuel
    else splitWords line start (pos.next line) acc fuel

/-- Upon reaching the end the bounded scan agrees with the planner's space splitter. -/
private theorem splitWords_eq {line : String} {start pos : String.Pos.Raw} {acc result : List String}
    {fuel : ℕ} (ok : splitWords line start pos acc fuel = some result) :
    String.splitOnAux line " " start pos 0 acc = result := by
  induction fuel generalizing start pos acc with
  | zero => contradiction
  | succ fuel ih =>
    rw [splitWords] at ok
    rw [String.splitOnAux]
    split at ok
    · rename_i h
      rw [ite_eq_left h]
      exact Option.some.inj ok
    · rename_i h
      rw [ite_eq_right h, show (0 : String.Pos.Raw).get " " = ' ' by decide +kernel]
      split at ok
      · rename_i space
        rw [ite_eq_left space]
        exact ih ok
      · rename_i other
        rw [ite_eq_right other]
        exact ih ok

/-- Check a single named word of the published frontier at its actual dimensions. -/
private def witness (n line : ℕ) (word : String) : Bool :=
  let digits := word.toList.map fun digit =>
    if digit ≤ '9' then digit.toNat - '0'.toNat else digit.toNat - 'a'.toNat + 10
  decide (word ∈ (splitWords ((frontier n)[line]?.getD "") 0 0 [] 128).getD []) &&
    decide (line < (frontier n).length) &&
    (checkedSchedule n digits).any affordable

/-- Short feasible words for each size, indexed from the smallest M slot of 128 bits. -/
private def words : Fin 29 → String :=
  !["4", "4", "4", "6", "6", "6", "7", "7", "8", "88", "888", "8888", "899", "8999", "8999",
    "89999", "89999", "899999", "899999", "8999999", "8999999", "89999999", "89999999",
    "899999999", "899999999", "8999999999", "9999999999", "a999999999", "b999999999"]

/-- Index the frontier line containing each word so the check parses only that line. -/
private def lines : Fin 29 → ℕ :=
  ![0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,0,1,1]

/-- Once the splitter records a word, the rest of the line cannot remove it. -/
private theorem mem_split_of_mem {line word : String} {start pos : String.Pos.Raw}
    {acc : List String} (present : word ∈ acc) :
    word ∈ String.splitOnAux line " " start pos 0 acc := by
  rw [String.splitOnAux]
  split
  · exact List.mem_reverse.mpr (List.mem_cons_of_mem _ present)
  · rw [show (0 : String.Pos.Raw).get " " = ' ' by decide +kernel]
    split
    · exact mem_split_of_mem (line := line) (start := pos.next line) (pos := pos.next line)
        (List.mem_cons_of_mem _ present)
    · exact mem_split_of_mem (line := line) (start := start) (pos := pos.next line) present
termination_by line.rawEndPos.1 - pos.1
decreasing_by
  all_goals
    have before : pos.1 < line.rawEndPos.1 := Nat.gt_of_not_le (mt decide_eq_true (by assumption))
    exact Nat.sub_lt_sub_left before (String.Pos.Raw.lt_next line pos)

/-- Read up to the space ending a candidate word. The fuel counts the characters before
that space, including any earlier words on the same line. -/
private def frontierWord (line : String) (start pos : String.Pos.Raw) : ℕ → Option String
  | 0 =>
    if !pos.atEnd line && pos.get line == ' ' then
      some (start.extract line ((pos.next line).unoffsetBy ⟨1⟩))
    else none
  | fuel + 1 =>
    if pos.atEnd line then none
    else if pos.get line == ' ' then frontierWord line (pos.next line) (pos.next line) fuel
    else frontierWord line start (pos.next line) fuel

/-- The bounded scan returns only words that the planner reads from the same line. -/
private theorem frontierWord_mem {line word : String} {start pos : String.Pos.Raw}
    {fuel : ℕ} (found : frontierWord line start pos fuel = some word) (acc : List String) :
    word ∈ String.splitOnAux line " " start pos 0 acc := by
  induction fuel generalizing start pos acc with
  | zero =>
    rw [frontierWord] at found
    split at found
    · rename_i atSpace
      obtain ⟨before, space⟩ := Bool.and_eq_true_iff.mp atSpace
      cases found
      rw [String.splitOnAux, ite_eq_right (by simpa using before),
        show (0 : String.Pos.Raw).get " " = ' ' by decide +kernel, ite_eq_left space]
      exact mem_split_of_mem (line := line) (start := pos.next line) (pos := pos.next line)
        (acc := _ :: acc) List.mem_cons_self
    · cases found
  | succ fuel ih =>
    rw [frontierWord] at found
    split at found
    · cases found
    · rename_i before
      rw [String.splitOnAux, ite_eq_right before,
        show (0 : String.Pos.Raw).get " " = ' ' by decide +kernel]
      split at found
      · rename_i space
        rw [ite_eq_left space]
        exact ih found (_ :: acc)
      · rename_i other
        rw [ite_eq_right other]
        exact ih found acc

-- Check all 30 frontier witnesses, including string decoding and the auxiliary prices.
set_option maxHeartbeats 8000000 in
/-- Each possible shared bit exponent has an affordable chain on the published frontier. -/
theorem affordableChain {n : ℕ} (small : 7 ≤ n) (large : n ≤ 36) :
    ∃ chain ∈ levelChains n, affordable chain = true := by
  let position : Fin 30 → ℕ × ℕ :=
    ![(0,1), (0,1), (0,1), (0,1), (0,1), (0,1), (0,1), (0,1), (0,1), (0,1),
      (0,1), (0,1), (0,1), (0,1), (0,8), (0,9), (1,4), (1,4), (1,5), (1,6),
      (1,5), (3,5), (3,5), (7,5), (7,5), (8,5), (7,6), (4,5), (0,6), (0,5)]
  let read := fun (size : ℕ) (index : Fin 30) => do
    let line ← (frontier size)[(position index).1]?
    frontierWord line 0 0 (position index).2
  let digits := fun (word : String) => word.toList.map fun digit =>
    if digit ≤ '9' then digit.toNat - '0'.toNat else digit.toNat - 'a'.toNat + 10
  have table : ∀ i : Fin 30, (read (i.val + 7) i).any (fun word =>
      (checkedSchedule (i.val + 7) (digits word)).any affordable) = true := by
    intro i
    fin_cases i <;> decide +kernel
  let index : Fin 30 := ⟨n - 7, by omega⟩
  have check := table index
  rw [show index.val + 7 = n by dsimp [index]; omega] at check
  obtain ⟨word, found, check⟩ := (Option.any_eq_true _ _).mp check
  obtain ⟨line, listed, found⟩ := Option.bind_eq_some_iff.mp found
  have member : word ∈ (frontier n).flatMap (fun line => line.splitOn " ") := by
    refine List.mem_flatMap.mpr ⟨line, List.mem_of_getElem? listed, ?_⟩
    unfold String.splitOn
    rw [ite_eq_right (by decide +kernel)]
    exact frontierWord_mem found []
  unfold Option.any at check
  split at check
  · rename_i schedule decoded
    exact ⟨schedule, List.mem_filterMap.mpr ⟨_, member, decoded⟩, check⟩
  · exact Bool.false_ne_true check |>.elim

/-- The first 23 difficulties include one that pays for the single possible bad prime. -/
theorem projectionLimit {layout : MLayout} (bound : layout.logBound ≤ 128)
    (rank : Fin 12) (choice : Fin 5) : projectionBits layout rank choice ≤ 22 := by
  let low := modulusLowAt rank choice
  let floor := publishedPrimeCountFloor rank choice
  have facts : 2 ^ 114 ≤ low ∧
      2 ^ (128 - 22 : ℕ) ≤ floor - (floor + 2 ^ 22 - 1) / 2 ^ 22 := by
    exact (by decide +kernel : ∀ r : Fin 12, ∀ c : Fin 5, 2 ^ 114 ≤ modulusLowAt r c ∧
      2 ^ (128 - 22 : ℕ) ≤ publishedPrimeCountFloor r c -
        (publishedPrimeCountFloor r c + 2 ^ 22 - 1) / 2 ^ 22) rank choice
  let bad := primeFactorCap low layout.logBound
  have few : bad ≤ 1 := by
    by_contra! h
    have pos : 0 < layout.logBound := by
      have : bad ≤ layout.logBound := Nat.findGreatest_le _
      omega
    have lt : low ^ bad < 2 ^ layout.logBound :=
      Nat.findGreatest_spec (P := fun k => low ^ k < 2 ^ layout.logBound) (Nat.zero_le layout.logBound) (by simpa using Nat.one_lt_two_pow pos.ne')
    have lower : (2 ^ 114 : ℕ) ^ 2 ≤ low ^ bad :=
      (Nat.pow_le_pow_left facts.1 _).trans (Nat.pow_le_pow_right (by omega) h)
    exact (not_lt_of_ge (show (2 : ℕ) ^ 128 ≤ (2 ^ 114 : ℕ) ^ 2 by decide))
      (lower.trans_lt (lt.trans_le (Nat.pow_le_pow_right (by decide) bound)))
  change projectionGrindBitsOf bad floor ≤ 22
  unfold projectionGrindBitsOf
  split
  · decide
  · have one : bad = 1 := by omega
    let passes := fun g : ℕ => decide (bad * 2 ^ (128 - g) ≤ floor - (floor + 2 ^ g - 1) / 2 ^ g)
    have hit : ((List.range 23).find? passes).isSome := List.find?_isSome.mpr
      ⟨22, by decide, by simp only [passes, one, one_mul, decide_eq_true_eq]; exact facts.2⟩
    obtain ⟨g, hg⟩ := Option.isSome_iff_exists.mp hit
    have lt := List.mem_range.mp (List.mem_of_find?_eq_some hg)
    change ((List.range 129).find? passes).getD 129 ≤ 22
    rw [show List.range 129 = List.range 23 ++ List.range' 23 106 by decide,
      List.find?_append, hg]
    exact Nat.le_of_lt_succ lt

end BinaryJoltQed.Spec
