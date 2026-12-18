import BinaryJoltQed.Piop.Integer.Defs.Replay
import BinaryJoltQed.Piop.Integer.Proofs.Sampler.Bounds
import BinaryJoltQed.Verifier.Stream.Defs.Cursor

/-!
# The native prime sampler's work meter and unread bytes

The meter advances a copy of the lane before charging each operation. A failed raw debit
therefore advances the copy but leaves the challenge bytes unread. The proof cursor supplies
the optional nonce separately from the challenge bytes. The hash check result is an input.

`sample_exact` relates the native loops to `runSampler`, including errors and short streams.
`verifyWith` checks the reservation and reads the projection nonce. This models native sampling
with the default M weights, using the integer predicates for trial division and strong tests.
Node certificate replay and the prover's retry loop are separate routes.
-/

namespace BinaryJoltQed.Piop.Integer.SamplerCursor

variable {α β : Type}

/-- The two cursor positions lie in the closed interval from zero to the lane rate. -/
def Bounded (c : LaneCursor) : Prop := c.absorbed ≤ laneRate ∧ c.squeezed ≤ laneRate

/-- A squeeze ending exactly at the rate stays in the current block. The next byte
requires a permutation. This covers the check, raw draw and wide draw.
`crates/binary-jolt-transcript/src/lane_cursor.rs::LaneCursor::squeeze` -/
theorem squeeze_exact {c : LaneCursor} (hc : Bounded c) {n : ℕ} (hn : 0 < n) (le : n ≤ 128) :
    c.squeeze n = if c.squeezed + n ≤ 128 then (0, ⟨0, c.squeezed + n⟩)
      else (1, ⟨0, c.squeezed + n - 128⟩) := by
  unfold Bounded laneRate at hc
  simp only [LaneCursor.squeeze, Nat.ne_of_gt hn, ↓reduceIte, laneRate,
    Nat.mod_eq_of_lt (show n - 1 < 128 by omega), Nat.div_eq_of_lt (show n - 1 < 128 by omega)]
  split <;> simp only [Prod.mk.injEq, LaneCursor.mk.injEq, true_and] <;> constructor <;> omega

/-- A nonce that fits the current block needs no permutation. In both cases the
following check starts at the squeeze boundary.
`crates/binary-jolt-transcript/src/lane_cursor.rs::LaneCursor::absorb` -/
theorem absorb_nonce {c : LaneCursor} (hc : Bounded c) :
    c.absorb 8 = if c.absorbed ≤ 120 then (0, ⟨c.absorbed + 8, 128⟩)
      else (1, ⟨c.absorbed - 120, 128⟩) := by
  unfold Bounded laneRate at hc
  simp only [LaneCursor.absorb, laneRate, show (8 : ℕ) ≠ 0 by decide, ↓reduceIte]
  split <;> simp only [Prod.mk.injEq, LaneCursor.mk.injEq, and_true] <;> constructor <;> omega

/-- Scaled work left and the private copy of the transcript position.
`crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter` -/
structure Meter where
  left : ℕ
  cursor : LaneCursor

/-- Checked subtraction precedes the budget comparison.
`crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter::new` -/
def newMeter (work sampler : ℕ) (c : LaneCursor) : Option Meter :=
  if sampler ≤ work ∧ work - sampler ≤ 262144 then
    some ⟨(262144 - (work - sampler)) * 125, c⟩
  else none

/-- Invalid reservations fail even on the fixed route. -/
theorem reservation_error (work sampler : ℕ) (c : LaneCursor) :
    newMeter work sampler c = none ↔ work < sampler ∨ sampler + 262144 < work := by
  unfold newMeter
  split <;> simp <;> omega

/-- At the budget boundary the meter starts with zero work. -/
theorem reservation_limit (sampler : ℕ) (c : LaneCursor) :
    newMeter (sampler + 262144) sampler c = some ⟨0, c⟩ := by
  simp [newMeter]

/-- An accepted reservation gives exactly the schedule's initial scaled allowance. -/
theorem newMeter_schedule (s : PrimeSchedule) {work sampler : ℕ}
    (valid : sampler ≤ work) (fixed : work - sampler = s.reservation) :
    newMeter work sampler s.entryCursor = some ⟨s.initialWork, s.entryCursor⟩ := by
  have h : s.reservation ≤ 262144 := s.reservation_le
  simp only [newMeter, valid, fixed, h, and_self, ↓reduceIte]
  rfl

/-- All default scaled charges fit the checked arithmetic for a 128-bit candidate.
`crates/binary-jolt-verifier/src/bitz/plan/version.rs::BitzVersion::DEFAULT`,
`crates/binary-jolt-verifier/src/bitz/prime/meter.rs::strong_test_products` -/
theorem charges {n : ℕ} (pos : 0 < n) (fits : n < 2^128) (s : PrimeSchedule) :
    workBudget = 262144 ∧ meterScale = 125 ∧ workBudget * meterScale < 2^128 ∧
    permutationCharge = 3825 ∧ s.samplerWork.sieve = 6875 ∧ productCharge = 205 ∧
    s.samplerWork.strongTest n = 205 * (8 + n.size + (n.size + 3) / 4) ∧
    205 * (8 + n.size + (n.size + 3) / 4) < 2^128 := by
  have hpos := Nat.size_pos.mpr pos
  have := Nat.size_le.mpr fits
  refine ⟨rfl, rfl, by decide, rfl, rfl, rfl, ?_, by omega⟩
  change 205 * (1 + 8 + (n.size - 1) + (n.size + 3) / 4) = _
  omega

/-- Advance the copy first. On underflow only the balance stays unchanged.
`crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter::debit` -/
def advance (m : Meter) (step : ℕ × LaneCursor) : Bool × Meter :=
  let cost := 3825 * step.1
  if cost ≤ m.left then (true, ⟨m.left - cost, step.2⟩)
  else (false, ⟨m.left, step.2⟩)

/-- The check is charged only after the nonce debit succeeds.
`crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter::grind` -/
def grind (m : Meter) : Bool × Meter :=
  let a := advance m (m.cursor.absorb 8)
  if a.1 then advance a.2 (a.2.cursor.squeeze 8) else a

/-- The nonce and check can fail separately. A successful grind always leaves
eight bytes squeezed, including when the final debit spends the entire balance. -/
theorem grind_exact (m : Meter) (hc : Bounded m.cursor) :
    let cost := if m.cursor.absorbed ≤ 120 then 0 else 3825
    grind m = if m.left < cost then (false, ⟨m.left, (m.cursor.absorb 8).2⟩)
      else if m.left < cost + 3825 then (false, ⟨m.left - cost, ⟨0, 8⟩⟩)
      else (true, ⟨m.left - (cost + 3825), ⟨0, 8⟩⟩) := by
  simp only [grind, absorb_nonce hc, advance]
  split
  · simp [LaneCursor.squeeze, laneRate]
    split_ifs <;> simp_all
    omega
  · by_cases h : 3825 ≤ m.left
    · simp [h, LaneCursor.squeeze, laneRate, Nat.sub_sub, Nat.not_lt.mpr h]
      split_ifs <;> simp_all <;> omega
    · simp [h, Nat.lt_of_not_ge h]

/-- A zero-bit projection makes no transcript call. -/
def project (bits : ℕ) (m : Meter) : Bool × Meter :=
  if bits = 0 then (true, m) else grind m

/-- The copy used for the first sampling attempt of a sampled branch. -/
def prepare (s : PrimeSchedule) : Bool × Meter :=
  project s.projectionGrindBits ⟨s.initialWork, s.entryCursor⟩

/-- The two checked debits succeed exactly when the combined charge fits.
The scheduled subtraction alone would hide an underflow. -/
theorem prepare_exact (s : PrimeSchedule) (sampled : ¬s.UsesFixedPrime) :
    (prepare s).1 = !s.preSamplingFails ∧
    ((prepare s).1 = true →
      (prepare s).2 = ⟨s.samplerWork.allowance, s.preSampling.2⟩) := by
  have hc : Bounded s.entryCursor := s.entry_bounded
  unfold prepare project
  split
  · rename_i hz
    simp [PrimeSchedule.preSamplingFails, PrimeSchedule.samplerWork, PrimeSchedule.preSampling, hz]
  · rename_i hz
    rw [grind_exact _ hc]
    simp only [PrimeSchedule.preSamplingFails, sampled, PrimeSchedule.samplerWork,
      PrimeSchedule.preSampling, hz, ↓reduceIte, grindBytes, absorb_nonce hc]
    split <;> simp [LaneCursor.squeeze, laneRate, permutationCharge] <;>
      split_ifs <;> simp_all
    omega

/-- State at a native sampler step. The challenge tape excludes nonce checks.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::Draws` -/
structure State where
  meter : Meter
  remaining : ℕ
  unread : List (Fin 256)

/-- Failures in the default native branch. An unavailable squeeze is distinct
from exhausting a sampler cap. The model compares error variants and omits
diagnostic payloads: `projectionGrind` drops the rejected difficulty that Rust
reports in `PrimeError::ProjectionGrind { bits }`.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::PrimeError` -/
inductive Failure where
  | reservation | projectionGrind | unexpectedNonce | missingNonce | nonceOutOfRange
  | grindFailed | transcript | emptyRange
  | wire (error : Verifier.Stream.WireError)
  | abort (reason : SamplerAbort)

/-- Steps retain the unread suffix and meter even on failure. -/
abbrev Step (α : Type) := State → Except Failure α × State

/-- Stop at the first error, retaining the state at that point. -/
def next (x : Step α) (f : α → Step β) : Step β := fun st =>
  match x st with
  | (.error e, t) => (.error e, t)
  | (.ok a, t) => f a t

/-- A successful return makes no further debit. -/
def done (a : α) : Step α := fun st => (.ok a, st)

/-- A failed operation makes no further draw. -/
def stop (e : Failure) : Step α := fun st => (.error e, st)

/-- Debit trial division or products without moving either cursor. -/
def pay (cost : ℕ) : Step Unit := fun st =>
  if cost ≤ st.meter.left then
    (.ok (), { st with meter.left := st.meter.left - cost })
  else (.error (.abort .work), st)

/-- Equality succeeds, even for the last strong test. -/
theorem pay_last (st : State) :
    pay st.meter.left st = (.ok (), { st with meter.left := 0 }) := by
  simp [pay]

/-- Reserve one draw and advance the meter copy. -/
def reserveDraw (st : State) : State :=
  { st with remaining := st.remaining - 1, meter.cursor := (st.meter.cursor.squeeze 16).2 }

/-- Check the shared cap, charge the permutation, then request the raw word.
A latched failure ends the range draw before its dummy zero can be used.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::Draws`,
`crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter::raw_draw` -/
def raw (bits : ℕ) : Step ℕ := fun st =>
  if st.remaining = 0 then (.error (.abort .rawDraws), st)
  else
    let a := advance st.meter (st.meter.cursor.squeeze 16)
    let t := { st with meter := a.2, remaining := st.remaining - 1 }
    if !a.1 then (.error (.abort .work), t)
    else if st.unread.length < 16 then (.error .transcript, t)
    else
      let word := Fin.ofNat (2^128) (littleEndian (st.unread.take 16))
      (.ok (word.val % 2^bits), { t with unread := st.unread.drop 16 })

private def attempts (bound : ℕ) : ℕ → Step ℕ
  | 0 => stop (.abort .rangeAttempts)
  | k+1 => next (raw (bound-1).size) fun v =>
      if v < bound then done v else attempts bound k

/-- Check the range before entering the attempt loop.
`crates/binary-jolt-integer/src/sample.rs::sample_below` -/
def below (bound k : ℕ) : Step ℕ :=
  if bound = 0 then stop .emptyRange else attempts bound k

/-- An empty range takes precedence over all draw and work errors. -/
theorem below_empty (k : ℕ) (st : State) :
    below 0 k st = (.error .emptyRange, st) := by
  simp [below, stop]

/-- Debit each accepted base before testing it. A failed test ends this candidate.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::test_bases` -/
def tests (n : ℕ) : ℕ → Step Bool
  | 0 => done true
  | k+1 => next (below (n-3) 256) fun v =>
      next (pay (205 * (8 + n.size + (n.size + 3) / 4))) fun _ =>
        if StrongProbablePrime n (2+v) then tests n k else done false

/-- Native search reuses the same draw counter across all candidates and bases.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::sample` -/
def search (i : SamplingInterval) : ℕ → Step ℕ
  | 0 => stop (.abort .candidates)
  | k+1 => next (below i.oddCount 256) fun v =>
      let n := i.low + 2*v + 1
      next (pay 6875) fun _ =>
        if HasSmallPrimeFactor n then search i k
        else next (tests n 70) fun passed => if passed then done n else search i k

/-- The full candidate cap starts with one shared raw allowance. -/
def sample (i : SamplingInterval) (m : Meter) (bytes : List (Fin 256)) :=
  search i 4096 ⟨m, 19788, bytes⟩

/-- The native state at a completed draw boundary. -/
def image (s : PrimeSchedule) (bytes : List (Fin 256)) (w : SamplerState) : State :=
  ⟨⟨w.workLeft, s.preSampling.2.afterRawDraws w.drawsUsed⟩,
    rawDrawCap - w.drawsUsed, bytes.drop (16 * w.drawsUsed)⟩

/-- An unavailable word leaves the partial word unread. The meter has already
charged for that word. -/
def Short (s : PrimeSchedule) (bytes : List (Fin 256)) (y : Except Failure α × State) : Prop :=
  ∃ left, y = (.error .transcript, reserveDraw (image s bytes ⟨bytes.length / 16, left⟩))

/-- Given enough bytes, the sampler preserves the result, remaining work and exact
suffix. Only a failed raw charge can leave the private copy one step ahead. -/
def Complete (s : PrimeSchedule) (bytes : List (Fin 256)) (r : Except SamplerAbort α)
    (t : SamplerState) (y : Except Failure α × State) : Prop :=
  y = (r.mapError Failure.abort, image s bytes t) ∨
  (r = .error .work ∧ t.drawsUsed < rawDrawCap ∧ t.workLeft < s.samplerWork.rawDraw t.drawsUsed ∧
    y = (.error (.abort .work), reserveDraw (image s bytes t)))

/-- The comparison includes the first missing word, even if the padded run
eventually stops for a different reason. -/
def Agrees (s : PrimeSchedule) (bytes : List (Fin 256))
    (x : Except SamplerAbort α × SamplerState) (y : Except Failure α × State) : Prop :=
  if 16 * x.2.drawsUsed ≤ bytes.length then Complete s bytes x.1 x.2 y else Short s bytes y

variable {s : PrimeSchedule} {b : List (Fin 256)}

/-- The draw count is monotone independently of how many bytes were supplied. -/
private def Sim (s : PrimeSchedule) (b : List (Fin 256)) (x : SamplerStep α) (y : Step α) : Prop :=
  ∀ w : SamplerState, w.drawsUsed ≤ rawDrawCap →
    w.drawsUsed ≤ (x.run.run w).2.drawsUsed ∧ (x.run.run w).2.drawsUsed ≤ rawDrawCap ∧
    (16 * w.drawsUsed ≤ b.length → Agrees s b (x.run.run w) (y (image s b w)))

private theorem sim_next {x : SamplerStep α} {y : Step α} {f : α → SamplerStep β}
    {g : α → Step β} (first : Sim s b x y) (later : ∀ a, Sim s b (f a) (g a)) :
    Sim s b (x >>= f) (next y g) := by
  intro w hw
  obtain ⟨mono, cap, eq⟩ := first w hw
  rw [Risk.step_bind]
  unfold next
  generalize x.run.run w = z at mono cap eq ⊢
  obtain ⟨r, t⟩ := z
  cases r with
  | error e =>
    refine ⟨mono, cap, fun h => ?_⟩
    specialize eq h
    simp only [Agrees] at eq ⊢
    split at eq <;> rename_i hlen
    · rw [ite_eq_left hlen]
      rcases eq with same | ⟨he, lt, low, same⟩
      · rw [same]
        exact Or.inl rfl
      · rw [same]
        exact Or.inr ⟨by cases he; rfl, lt, low, rfl⟩
    · rw [ite_eq_right hlen]
      obtain ⟨left, same⟩ := eq
      rw [same]
      exact ⟨left, rfl⟩
  | ok a =>
    obtain ⟨more, endCap, cont⟩ := later a t cap
    refine ⟨mono.trans more, endCap, fun h => ?_⟩
    specialize eq h
    simp only [Agrees] at eq
    split at eq <;> rename_i hlen
    · rcases eq with same | ⟨he, _⟩
      · rw [same]
        exact cont hlen
      · cases he
    · have short := fun h => hlen ((Nat.mul_le_mul_left 16 more).trans h)
      obtain ⟨left, same⟩ := eq
      rw [same]
      change Agrees _ _ ((f a).run.run t) _
      unfold Agrees
      rw [ite_eq_right short]
      exact ⟨left, rfl⟩

private theorem sim_done (a : α) : Sim s b (pure a) (done a) := by
  intro w hw
  refine ⟨le_rfl, hw, fun h => ?_⟩
  change Agrees _ _ (.ok a, w) _
  simp only [Agrees, h, ↓reduceIte]
  exact Or.inl rfl

private theorem sim_stop (e : SamplerAbort) : Sim (α := α) s b (throw e) (stop (.abort e)) := by
  intro w hw
  refine ⟨le_rfl, hw, fun h => ?_⟩
  change Agrees _ _ (.error e, w) _
  simp only [Agrees, h, ↓reduceIte]
  exact Or.inl rfl

private theorem sim_pay (cost : ℕ) : Sim s b (debitWork cost) (pay cost) := by
  intro w hw
  by_cases funded : cost ≤ w.workLeft
  · rw [Risk.step_debit _ _ funded]
    refine ⟨le_rfl, hw, fun h => ?_⟩
    simp only [Agrees, h, pay, image, funded, ↓reduceIte]
    exact Or.inl rfl
  · rw [Sampling.debit_error _ _ funded]
    refine ⟨le_rfl, hw, fun h => ?_⟩
    simp only [Agrees, h, pay, image, funded, ↓reduceIte]
    exact Or.inl rfl

/-- A funded draw with enough input advances by one word, including when the
charge exactly equals the balance. -/
theorem raw_paid (bits : ℕ) (w : SamplerState) (live : w.drawsUsed < rawDrawCap)
    (paid : s.samplerWork.rawDraw w.drawsUsed ≤ w.workLeft)
    (full : 16 * (w.drawsUsed + 1) ≤ b.length) :
    raw bits (image s b w) =
      (.ok ((rawDrawsOfStream b ⟨w.drawsUsed, live⟩).val % 2^bits),
        image s b ⟨w.drawsUsed + 1, w.workLeft - s.samplerWork.rawDraw w.drawsUsed⟩) := by
  have nz : rawDrawCap - w.drawsUsed ≠ 0 := by omega
  have len : ¬ b.length - 16 * w.drawsUsed < 16 := by omega
  change 3825 * ((s.preSampling.2.afterRawDraws w.drawsUsed).squeeze 16).1 ≤ w.workLeft at paid
  simp only [raw, image, nz, ↓reduceIte, advance, paid, Bool.not_true, Bool.false_eq_true,
    List.length_drop, len, List.drop_drop, Nat.sub_sub, Nat.mul_add, Nat.mul_one]
  rfl

private theorem read_eq (w : SamplerState) (work : SamplerWork) (tape : RawDraws) (bits : ℕ) :
    (readRawDraw work tape bits).run.run w =
      if live : w.drawsUsed < rawDrawCap then
        if work.rawDraw w.drawsUsed ≤ w.workLeft then
          (.ok ((tape ⟨w.drawsUsed, live⟩).val % 2^bits),
            ⟨w.drawsUsed + 1, w.workLeft - work.rawDraw w.drawsUsed⟩)
        else (.error .work, w)
      else (.error .rawDraws, w) := by
  unfold readRawDraw
  rw [Risk.step_bind]
  change ((if h : w.drawsUsed < rawDrawCap then _ else _ : SamplerStep ℕ).run.run w) = _
  by_cases live : w.drawsUsed < rawDrawCap
  · rw [dite_eq_left live, dite_eq_left live, Risk.step_bind]
    by_cases paid : work.rawDraw w.drawsUsed ≤ w.workLeft
    · rw [Risk.step_debit _ _ paid, ite_eq_left paid]
      rfl
    · rw [Sampling.debit_error _ _ paid, ite_eq_right paid]
  · rw [dite_eq_right live, dite_eq_right live]
    rfl

/-- On a short word the meter has already charged the exact permutation cost.
The missing word and every byte of its partial prefix stay unread. -/
theorem raw_short (bits : ℕ) (st : State) (live : st.remaining ≠ 0)
    (paid : 3825 * (st.meter.cursor.squeeze 16).1 ≤ st.meter.left)
    (short : st.unread.length < 16) :
    raw bits st = (.error .transcript,
      { reserveDraw st with meter.left := st.meter.left - 3825 * (st.meter.cursor.squeeze 16).1 }) := by
  simp only [raw, live, advance, paid, ↓reduceIte, Bool.not_true, Bool.false_eq_true, short]
  rfl

/-- The cap takes priority over a work failure. No word is requested in either case. -/
theorem raw_abort (bits : ℕ) (st : State) :
    (st.remaining = 0 → raw bits st = (.error (.abort .rawDraws), st)) ∧
    (st.remaining ≠ 0 → st.meter.left < 3825 * (st.meter.cursor.squeeze 16).1 →
      raw bits st = (.error (.abort .work), reserveDraw st)) := by
  constructor
  · intro empty
    simp [raw, empty]
  · intro live low
    simp only [raw, live, advance, Nat.not_le.mpr low, ↓reduceIte, Bool.not_false]
    rfl

private theorem sim_raw (bits : ℕ) :
    Sim s b (readRawDraw s.samplerWork (rawDrawsOfStream b) bits) (raw bits) := by
  intro w hw
  rw [read_eq]
  by_cases live : w.drawsUsed < rawDrawCap
  · have nz : rawDrawCap - w.drawsUsed ≠ 0 := by omega
    rw [dite_eq_left live]
    by_cases paid : s.samplerWork.rawDraw w.drawsUsed ≤ w.workLeft
    · rw [ite_eq_left paid]
      let t : SamplerState := ⟨w.drawsUsed + 1, w.workLeft - s.samplerWork.rawDraw w.drawsUsed⟩
      refine ⟨Nat.le_succ _, live, fun h => ?_⟩
      change Agrees _ _ (.ok ((rawDrawsOfStream b ⟨w.drawsUsed, live⟩).val % 2^bits), t) _
      simp only [Agrees, t]
      split
      · exact Or.inl (raw_paid bits w live paid (by assumption))
      · rename_i short
        have atEnd : b.length / 16 = w.drawsUsed := by omega
        have len : (image s b w).unread.length < 16 := by
          simp only [image, List.length_drop]
          omega
        refine ⟨t.workLeft, ?_⟩
        rw [atEnd, raw_short bits (image s b w) nz paid len]
        rfl
    · rw [ite_eq_right paid]
      refine ⟨le_rfl, hw, fun h => ?_⟩
      simp only [Agrees, h, ↓reduceIte]
      refine Or.inr ⟨rfl, live, Nat.lt_of_not_ge paid, ?_⟩
      change ¬ 3825 * ((s.preSampling.2.afterRawDraws w.drawsUsed).squeeze 16).1 ≤ w.workLeft at paid
      simp only [raw, image, nz, advance, paid, ↓reduceIte, Bool.not_false]
      rfl
  · rw [dite_eq_right live]
    refine ⟨le_rfl, hw, fun h => ?_⟩
    simp only [Agrees, h, ↓reduceIte]
    refine Or.inl ?_
    simp only [raw, image, Nat.sub_eq_zero_of_le (Nat.le_of_not_gt live), ↓reduceIte]
    rfl

private theorem sim_below (bound k : ℕ) (pos : 0 < bound) :
    Sim s b (sampleBelowWithin s.samplerWork (rawDrawsOfStream b) bound k) (below bound k) := by
  rw [below, ite_eq_right (Nat.ne_of_gt pos)]
  induction k with
  | zero => exact sim_stop .rangeAttempts
  | succ k ih =>
    rw [sampleBelowWithin, attempts]
    refine sim_next (sim_raw _) fun v => ?_
    split
    · exact sim_done _
    · exact ih

private theorem sim_tests (n : ℕ) (hn : 3 < n) (k : ℕ) :
    Sim s b (testBases s.samplerWork (rawDrawsOfStream b) n k) (tests n k) := by
  have cost : s.samplerWork.strongTest n = 205 * (8 + n.size + (n.size + 3) / 4) := by
    have := Nat.size_pos.mpr (show 0 < n by omega)
    change 205 * (1 + 8 + (n.size - 1) + (n.size + 3) / 4) = _
    omega
  induction k with
  | zero => exact sim_done true
  | succ k ih =>
    rw [testBases, tests, cost]
    refine sim_next (sim_below (n-3) attemptCap (by omega)) fun v => ?_
    refine sim_next (sim_pay _) fun _ => ?_
    split
    · exact ih
    · exact sim_done false

private theorem sim_search (i : SamplingInterval) (k : ℕ) :
    Sim s b (searchCandidates i s.samplerWork (rawDrawsOfStream b) k) (search i k) := by
  induction k with
  | zero => exact sim_stop .candidates
  | succ k ih =>
    rw [searchCandidates, search]
    refine sim_next (sim_below i.oddCount attemptCap (Sampling.offsets i).1) fun v => ?_
    refine sim_next (sim_pay _) fun _ => ?_
    split
    · exact ih
    · have large : 3 < i.low + 2*v + 1 := by
        have := i.low_ge
        omega
      refine sim_next (sim_tests _ large strongTestCount) fun passed => ?_
      cases passed
      · exact ih
      · exact sim_done _

/-- Stop before requesting the first incomplete word. This gives a second
way to compute the balance just before a transcript failure. -/
def cut (st : State) : State :=
  { st with remaining := min st.remaining (st.unread.length / 16) }

private def CutLaw (x : Step α) : Prop :=
  ∀ st,
    (∀ a t, x st = (.ok a, t) → x (cut st) = (.ok a, cut t)) ∧
    (∀ t, x st = (.error .transcript, t) →
      let z := x (cut st)
      z.1 = .error (.abort .rawDraws) ∧ t.unread = z.2.unread ∧
      advance z.2.meter (z.2.meter.cursor.squeeze 16) = (true, t.meter))

private theorem cut_next {x : Step α} {f : α → Step β}
    (first : CutLaw x) (later : ∀ a, CutLaw (f a)) : CutLaw (next x f) := by
  intro st
  unfold next
  cases h : x st with
  | mk r u =>
    cases r with
    | ok a =>
      rw [(first st).1 a u h]
      exact later a u
    | error e =>
      constructor
      · intro a t ht
        cases ht
      · intro t ht
        cases ht
        obtain ⟨err, same, paid⟩ := (first st).2 u h
        generalize x (cut st) = z at err same paid ⊢
        obtain ⟨r, w⟩ := z
        change r = _ at err
        subst r
        exact ⟨rfl, same, paid⟩

private theorem cut_done (a : α) : CutLaw (done a) := by
  intro st
  constructor
  · intro _ _ h
    cases h
    rfl
  · intro _ h
    cases h

private theorem cut_stop (e : SamplerAbort) : CutLaw (α := α) (stop (.abort e)) := by
  intro st
  constructor
  · intro _ _ h; cases h
  · intro _ h; cases h

private theorem cut_pay (c : ℕ) : CutLaw (pay c) := by
  intro st
  by_cases paid : c ≤ st.meter.left <;> simp only [pay, cut, paid, ↓reduceIte]
  · constructor
    · intro _ _ h
      cases h
      rfl
    · intro _ h
      cases h
  · constructor
    · intro _ _ h; cases h
    · intro _ h; cases h

private theorem cut_raw (bits : ℕ) : CutLaw (raw bits) := by
  intro st
  by_cases empty : st.remaining = 0
  · rw [(raw_abort bits st).1 empty]
    constructor
    · intro _ _ h; cases h
    · intro _ h; cases h
  by_cases paid : 3825 * (st.meter.cursor.squeeze 16).1 ≤ st.meter.left
  · by_cases short : st.unread.length < 16
    · rw [raw_short bits st empty paid short, (raw_abort bits (cut st)).1
        (by simp only [cut]; omega)]
      constructor
      · intro _ _ h
        cases h
      · intro _ h
        cases h
        refine ⟨rfl, rfl, ?_⟩
        simp only [cut, advance, paid, ↓reduceIte]
        rfl
    · have live : min st.remaining (st.unread.length / 16) ≠ 0 := by omega
      have count : min st.remaining (st.unread.length / 16) - 1 =
          min (st.remaining - 1) ((st.unread.drop 16).length / 16) := by
        rw [List.length_drop]
        omega
      simp only [raw, cut, live, empty, advance, paid, ↓reduceIte, Bool.not_true,
        Bool.false_eq_true, short, count]
      constructor
      · intro _ _ h
        cases h
        rfl
      · intro _ h
        cases h
  · rw [(raw_abort bits st).2 empty (Nat.lt_of_not_ge paid)]
    constructor
    · intro _ _ h; cases h
    · intro _ h; cases h

private theorem cut_below (bound k : ℕ) : CutLaw (below bound k) := by
  unfold below
  split
  · intro st
    constructor
    · intro _ _ h; cases h
    · intro _ h; cases h
  induction k with
  | zero => exact cut_stop _
  | succ k ih =>
    rw [attempts]
    refine cut_next (cut_raw _) fun v => ?_
    split
    · exact cut_done _
    · exact ih

private theorem cut_tests (n k : ℕ) : CutLaw (tests n k) := by
  induction k with
  | zero => exact cut_done _
  | succ k ih =>
    rw [tests]
    refine cut_next (cut_below _ _) fun _ => cut_next (cut_pay _) fun _ => ?_
    split
    · exact ih
    · exact cut_done _

private theorem cut_search (i : SamplingInterval) (k : ℕ) : CutLaw (search i k) := by
  induction k with
  | zero => exact cut_stop _
  | succ k ih =>
    rw [search]
    refine cut_next (cut_below _ _) fun _ => cut_next (cut_pay _) fun _ => ?_
    split
    · exact ih
    · refine cut_next (cut_tests _ _) fun passed => ?_
      cases passed
      · exact ih
      · exact cut_done _

/-- The 256th rejected word ends a range call without another raw draw.
The statement covers every intermediate attempt count, including zero. -/
theorem below_exact (s : PrimeSchedule) (b : List (Fin 256)) (bound k : ℕ) (pos : 0 < bound)
    (w : SamplerState) (cap : w.drawsUsed ≤ rawDrawCap) (present : 16*w.drawsUsed ≤ b.length) :
    Agrees s b ((sampleBelowWithin s.samplerWork (rawDrawsOfStream b) bound k).run.run w)
      (below bound k (image s b w)) :=
  (sim_below (s := s) (b := b) bound k pos w cap).2.2 present

/-- The first failed test returns false after charging its products. Passing
the last test returns true with no additional draw or debit. -/
theorem tests_exact (s : PrimeSchedule) (b : List (Fin 256)) (n : ℕ) (hn : 3 < n)
    (w : SamplerState) (cap : w.drawsUsed ≤ rawDrawCap) (present : 16*w.drawsUsed ≤ b.length) :
    Agrees s b ((testBases s.samplerWork (rawDrawsOfStream b) n strongTestCount).run.run w)
      (tests n 70 (image s b w)) :=
  (sim_tests (s := s) (b := b) n hn strongTestCount w cap).2.2 present

/-- The native M sampler and the scheduled run agree on every complete prefix.
A short stream ends at the first missing word. The shared cap holds on errors too.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::sample` -/
theorem sample_exact (s : PrimeSchedule) (i : SamplingInterval) (b : List (Fin 256)) :
    let x := runSampler i s.samplerWork (rawDrawsOfStream b)
    x.2.drawsUsed ≤ 19788 ∧ Agrees s b x
      (sample i ⟨s.samplerWork.allowance, s.preSampling.2⟩ b) := by
  have h := sim_search (s := s) (b := b) i candidateCap ⟨0, s.samplerWork.allowance⟩
    (Nat.zero_le _)
  exact ⟨h.2.1, h.2.2 (show 16 * 0 ≤ b.length by simp)⟩

/-- A short transcript stops after the last whole word. Running with just
that many draws gives the exact meter before the final 16-byte precharge. -/
theorem sample_short (s : PrimeSchedule) (i : SamplingInterval) (b : List (Fin 256))
    (short : b.length < 16 * (runSampler i s.samplerWork (rawDrawsOfStream b)).2.drawsUsed) :
    let m : Meter := ⟨s.samplerWork.allowance, s.preSampling.2⟩
    let z := search i 4096 (cut ⟨m, 19788, b⟩)
    let y := sample i m b
    y.1 = .error .transcript ∧ y.2.unread = b.drop (16 * (b.length / 16)) ∧
    z.1 = .error (.abort .rawDraws) ∧ y.2.unread = z.2.unread ∧
    advance z.2.meter (z.2.meter.cursor.squeeze 16) = (true, y.2.meter) := by
  have same := (sample_exact s i b).2
  unfold Agrees at same
  rw [ite_eq_right (Nat.not_le.mpr short)] at same
  obtain ⟨left, eq⟩ := same
  dsimp only
  rw [eq]
  exact ⟨rfl, rfl, (cut_search i 4096 ⟨⟨s.samplerWork.allowance, s.preSampling.2⟩,
    19788, b⟩).2 _ eq⟩

/-- With the requested bytes present, success and all four aborts leave the
same balance and byte suffix as the counter model. -/
theorem sample_suffix (s : PrimeSchedule) (i : SamplingInterval) (b : List (Fin 256))
    (full : 16 * (runSampler i s.samplerWork (rawDrawsOfStream b)).2.drawsUsed ≤ b.length) :
    let x := runSampler i s.samplerWork (rawDrawsOfStream b)
    let y := sample i ⟨s.samplerWork.allowance, s.preSampling.2⟩ b
    y.1 = x.1.mapError Failure.abort ∧ y.2.meter.left = x.2.workLeft ∧
      y.2.unread = b.drop (16 * x.2.drawsUsed) := by
  have same := (sample_exact s i b).2
  unfold Agrees at same
  rw [ite_eq_left full] at same
  dsimp only
  rcases same with h | ⟨err, _, _, h⟩
  · rw [h]
    exact ⟨rfl, rfl, rfl⟩
  · rw [h, err]
    exact ⟨rfl, rfl, rfl⟩

/-- The successful draw count identifies the exact next cursor and suffix.
Returning the modulus costs nothing, including with zero balance.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::bind_prime` -/
theorem drawPrimeWithUse_exact (s : PrimeSchedule) (i : SamplingInterval)
    (b : List (Fin 256)) (q used : ℕ)
    (ok : drawPrimeWithUse i s.samplerWork (rawDrawsOfStream b) = .ok (q, used))
    (full : 16 * used ≤ b.length) :
    sample i ⟨s.samplerWork.allowance, s.preSampling.2⟩ b =
      (.ok q, ⟨⟨(runSampler i s.samplerWork (rawDrawsOfStream b)).2.workLeft,
        s.preSampling.2.afterRawDraws used⟩, 19788 - used, b.drop (16 * used)⟩) := by
  have same := (sample_exact s i b).2
  unfold drawPrimeWithUse at ok
  generalize runSampler i s.samplerWork (rawDrawsOfStream b) = x at ok same ⊢
  obtain ⟨r, w⟩ := x
  cases r with
  | error => cases ok
  | ok n =>
    change Except.ok (n, w.drawsUsed) = _ at ok
    cases ok
    simp only [Agrees, full, ↓reduceIte] at same
    rcases same with h | ⟨h, _⟩
    · exact h
    · cases h

/-- The first subsequent wide draw starts at the untouched suffix. It costs
no sampler work and needs 40 bytes, even at a raw block boundary.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` -/
theorem wide_suffix (b : List (Fin 256)) (used : ℕ) :
    squeezeWideDraw.run (b.drop (16 * used)) =
      if 16 * used + 40 ≤ b.length then
        .ok (Fin.ofNat (2^320) (littleEndian ((b.drop (16 * used)).take 40)),
          b.drop (16 * used + 40))
      else .error .exhausted := by
  simp only [squeezeWideDraw, squeezeBytes, StateT.run_bind, StateT.run_get, pure_bind,
    List.length_drop]
  split_ifs <;> first | omega | rw [← List.drop_drop]; rfl | rfl

/-- A returned offset is in range, also on the last attempt. -/
theorem below_lt {bound k v : ℕ} {st t : State}
    (ok : below bound k st = (.ok v, t)) : v < bound := by
  unfold below at ok
  split at ok
  · cases ok
  induction k generalizing st with
  | zero => cases ok
  | succ k ih =>
    rw [attempts, next] at ok
    cases h : raw (bound-1).size st with
    | mk r u =>
      rw [h] at ok
      cases r with
      | error => cases ok
      | ok a =>
        dsimp only at ok
        split at ok
        · cases ok
          assumption
        · exact ih ok

/-- The integer API cannot reject the modulus or a returned base for being
out of range. Both calls have nonempty ranges, and masking cannot overflow.
`crates/binary-jolt-integer/src/field.rs::Modulus::new`,
`crates/binary-jolt-integer/src/primality.rs::strong_probable_prime`,
`crates/binary-jolt-integer/src/sample.rs::sample_below` -/
theorem valid_ranges {i : SamplingInterval} {st t : State} {v : ℕ}
    (ok : below i.oddCount 256 st = (.ok v, t)) :
    let n := i.low + 2*v + 1
    0 < i.oddCount ∧ i.oddCount < 2^128 ∧ 2^64 < n ∧ n < 2^128 ∧ Odd n ∧
    0 < n-3 ∧ (∀ u z a, below (n-3) 256 u = (.ok a, z) → 2 ≤ 2+a ∧ 2+a ≤ n-2) ∧
    (∀ word bits : ℕ, word % 2^bits < 2^bits) := by
  obtain ⟨large, _, hi, odd⟩ := Sampling.candidate (below_lt ok)
  unfold Risk.cand at large hi odd
  dsimp only
  refine ⟨(Sampling.offsets i).1, (Sampling.offsets i).2, large, hi.trans i.high_lt,
    odd, by omega, ?_, fun _ _ => Nat.mod_lt _ (by positivity)⟩
  intro u z a h
  have := below_lt h
  omega

open Verifier.Stream (WireError Cursor nonceBound usizeBound)
open Verifier.Transcript (readLE)

/-- Difficulty zero represents a site with no nonce. -/
abbrev NonceReader := ℕ → Except WireError (Option ℕ)

/-- Read at the proof offset, separately from the challenge suffix.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::verify_stream`,
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::nonce` -/
def streamReader (c : Cursor) : NonceReader := fun bits =>
  match Verifier.Stream.nonce bits c with
  | .error e => .error e
  | .ok (n, _) => .ok (n.map UInt32.toNat)

/-- Failures before the first work debit, in verifier order.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::projection_bits`,
`crates/binary-jolt-keccak/src/nonce.rs::GrindBits::nonce_bound` -/
def nonceStatus (bits : ℕ) (read : NonceReader) : Option Failure :=
  if 25 < bits then some .projectionGrind
  else match read bits with
    | .error e => some (.wire e)
    | .ok none => if bits = 0 then none else some .missingNonce
    | .ok (some n) => if bits = 0 then some .unexpectedNonce
      else if n < 2^(bits+7) then none else some .nonceOutOfRange

/-- The planned verifier receives a decoded nonce.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::verify_planned` -/
def nonceError (bits : ℕ) (nonce : Option ℕ) : Option Failure :=
  nonceStatus bits (fun _ => .ok nonce)

/-- Classification of every nonce accepted for the work check. -/
theorem nonce_ok (bits : ℕ) (nonce : Option ℕ) :
    nonceError bits nonce = none ↔ (bits = 0 ∧ nonce = none) ∨
      (0 < bits ∧ bits ≤ 25 ∧ ∃ n, nonce = some n ∧ n < 2^(bits+7)) := by
  cases nonce <;> simp [nonceError, nonceStatus] <;> split_ifs <;> simp_all <;> omega

/-- The verifier retains no meter if the reservation itself is invalid. The
unread stream here contains only challenge bytes, as in the integer replay. -/
abbrev Branch := Except Failure ℕ × Option Meter × List (Fin 256)

/-- Drop the private draw counter after binding the modulus. -/
def finish (y : Except Failure ℕ × State) : Branch := (y.1, some y.2.meter, y.2.unread)

/-- Fixed primes must pass the oddness and size checks on a Rust u128.
`crates/binary-jolt-integer/src/field.rs::Modulus::new` -/
abbrev FixedModulus := {q : ℕ // q % 2 = 1 ∧ 2^64 ≤ q ∧ q < 2^128}

/-- Every table entry passes the modulus checks without a primality assumption. -/
theorem fixed_valid (rank : Fin 12) :
    fixedPrimeAt rank % 2 = 1 ∧ 2^64 ≤ fixedPrimeAt rank ∧ fixedPrimeAt rank < 2^128 := by
  revert rank
  decide

/-- The checked modulus on the fixed route. -/
def publishedModulus (rank : Fin 12) : FixedModulus := ⟨fixedPrimeAt rank, fixed_valid rank⟩

/-- Check the submitted nonce before binding a sampled prime. The caller supplies
the result of the transcript check for this nonce.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::replay`,
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::bind_prime` -/
def replay (fixed : Prop) [Decidable fixed] (q : FixedModulus) (bits : ℕ) (m : Meter)
    (read : NonceReader) (check : Bool) (b : List (Fin 256)) (bindPrime : Meter → Branch) : Branch :=
  match nonceStatus (if fixed then 0 else bits) read with
  | some err => (.error err, some m, b)
  | none =>
    if fixed then (.ok q.val, some m, b)
    else
      let p := project bits m
      if !p.1 then (.error (.abort .work), some p.2, b)
      else if bits ≠ 0 ∧ check = false then (.error .grindFailed, some p.2, b)
      else bindPrime p.2

private def start (initial : Option Meter) (fixed : Prop) [Decidable fixed] (q : FixedModulus) (bits : ℕ)
    (read : NonceReader) (check : Bool) (b : List (Fin 256)) (bindPrime : Meter → Branch) : Branch :=
  match initial with
  | none => (.error .reservation, none, b)
  | some m => replay fixed q bits m read check b bindPrime

section
variable {initial : Option Meter} {fixed : Prop} [Decidable fixed] {q : FixedModulus} {bits : ℕ}
  {read : NonceReader} {check : Bool} {bindPrime : Meter → Branch} {m : Meter}

private theorem start_error (hm : initial = some m) {e : Failure}
    (bad : nonceStatus (if fixed then 0 else bits) read = some e) :
    start initial fixed q bits read check b bindPrime = (.error e, some m, b) := by
  simp only [start, hm, replay, bad]

private theorem start_same {other : NonceReader}
    (same : nonceStatus (if fixed then 0 else bits) read =
      nonceStatus (if fixed then 0 else bits) other) :
    start initial fixed q bits read check b bindPrime =
      start initial fixed q bits other check b bindPrime := by
  cases initial <;> simp only [start, replay, same]

private theorem start_fixed (hm : initial = some m) (route : fixed) :
    start initial fixed q bits (fun _ => .ok none) check b bindPrime = (.ok q.val, some m, b) := by
  simp [start, hm, replay, route, nonceStatus]

private theorem start_sampled (hm : initial = some m) (route : ¬fixed)
    (shape : nonceStatus bits read = none) {failed : Bool} {after : Meter}
    (meter : (project bits m).1 = !failed ∧ ((project bits m).1 = true →
      (project bits m).2 = after)) :
    start initial fixed q bits read check b bindPrime =
      if failed then (.error (.abort .work), some (project bits m).2, b)
      else if bits ≠ 0 ∧ check = false then (.error .grindFailed, some after, b)
      else bindPrime after := by
  obtain ⟨ok, paid⟩ := meter
  cases failed <;> simp only [start, hm, replay, route, ↓reduceIte, shape, ok,
    Bool.not_false, Bool.not_true, Bool.false_eq_true]
  rw [paid ok]

end

/-- Check the work reservation before inspecting any nonce. The comparison works
for every admitted interval, in particular the schedule's published interval.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::verify_branch` -/
def verifyWith (s : PrimeSchedule) (i : SamplingInterval) (work sampler : ℕ)
    (read : NonceReader) (check : Bool) (b : List (Fin 256)) : Branch :=
  start (newMeter work sampler s.entryCursor) s.UsesFixedPrime (publishedModulus s.rank)
    s.projectionGrindBits read check b (fun paid => finish (sample i paid b))

/-- The decoded specialization of the fallible branch.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::verify_planned` -/
def verifyBranch (s : PrimeSchedule) (i : SamplingInterval) (work sampler : ℕ)
    (nonce : Option ℕ) (check : Bool) (b : List (Fin 256)) : Branch :=
  verifyWith s i work sampler (fun _ => .ok nonce) check b

/-- Fixed primes disable the projection site. -/
def difficulty (s : PrimeSchedule) : ℕ := if s.UsesFixedPrime then 0 else s.projectionGrindBits

variable (i : SamplingInterval) {work sampler : ℕ} {read : NonceReader} {nonce : Option ℕ} {check : Bool}

/-- An invalid reservation takes priority over difficulty and wire errors. -/
theorem reservation_first (bad : work < sampler ∨ sampler + 262144 < work) :
    verifyWith s i work sampler read check b = (.error .reservation, none, b) := by
  simp only [verifyWith, (reservation_error work sampler s.entryCursor).mpr bad, start]

private theorem branch_error (valid : sampler ≤ work) (fixed : work - sampler = s.reservation)
    {e : Failure} (bad : nonceStatus (difficulty s) read = some e) :
    verifyWith s i work sampler read check b =
      (.error e, some ⟨s.initialWork, s.entryCursor⟩, b) :=
  start_error (fixed := s.UsesFixedPrime) (bits := s.projectionGrindBits) (read := read)
    (q := publishedModulus s.rank) (check := check) (b := b)
    (bindPrime := fun paid => finish (sample i paid b)) (newMeter_schedule s valid fixed) bad

/-- An unsupported difficulty fails before calling the nonce reader. -/
theorem difficulty_first (valid : sampler ≤ work) (fixed : work - sampler = s.reservation)
    (high : 25 < difficulty s) :
    verifyWith s i work sampler read check b =
      (.error .projectionGrind, some ⟨s.initialWork, s.entryCursor⟩, b) :=
  branch_error i valid fixed (by simp only [nonceStatus, high, ↓reduceIte])

/-- A wire failure precedes both grind debits and the check. The reported
wire-error offset, the meter and the unread challenges are preserved; the
model does not track the proof cursor, which Rust advances after reading a
complete nonce word even when the nonce is then rejected.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::verify_branch` -/
theorem read_error (valid : sampler ≤ work) (fixed : work - sampler = s.reservation)
    (cap : difficulty s ≤ 25) {e : WireError} (err : read (difficulty s) = .error e) :
    verifyWith s i work sampler read check b =
      (.error (.wire e), some ⟨s.initialWork, s.entryCursor⟩, b) :=
  branch_error i valid fixed (by simp only [nonceStatus, Nat.not_lt.mpr cap, ↓reduceIte, err])

/-- A successful callback gives the same branch as the decoded verifier. -/
theorem read_ok (ok : read (difficulty s) = .ok nonce) :
    verifyWith s i work sampler read check b = verifyBranch s i work sampler nonce check b := by
  have same : nonceStatus (difficulty s) read = nonceStatus (difficulty s) (fun _ => .ok nonce) := by
    simp only [nonceStatus, ok]
  exact start_same (initial := newMeter work sampler s.entryCursor) (fixed := s.UsesFixedPrime)
    (bits := s.projectionGrindBits) (q := publishedModulus s.rank) (check := check) (b := b)
    (read := read) (other := fun _ => .ok nonce) (bindPrime := fun paid => finish (sample i paid b)) same

private theorem word_read (c : Cursor) :
    Verifier.Stream.word c = match Verifier.Stream.spanFailure c.bytes c.offset 8 false with
      | some e => .error e
      | none => .ok (readLE c.bytes c.offset 8, {c with offset := c.offset + 8}) := by
  change (Verifier.Stream.span 8 false c >>= fun z => Except.ok (readLE z.2.bytes z.1 8, z.2)) = _
  unfold Verifier.Stream.span
  cases Verifier.Stream.spanFailure c.bytes c.offset 8 false <;> rfl

/-- A disabled stream site reads no bytes, even at the end of the proof. -/
theorem stream_zero (c : Cursor) : streamReader c 0 = .ok none := by
  simp [streamReader, Verifier.Stream.nonce]

/-- The native reader checks offset arithmetic, then truncation, then the
word's range. Each failure points to the start of the nonce.
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::span`,
`crates/binary-jolt-verifier/src/proof/stream.rs::checked_nonce` -/
theorem stream_positive (c : Cursor) {bits : ℕ} (pos : 0 < bits) :
    streamReader c bits =
      if usizeBound ≤ c.offset + 8 then .error ⟨c.offset, .length⟩
      else if c.bytes.size < c.offset + 8 then .error ⟨c.offset, .truncated⟩
      else
        let word := readLE c.bytes c.offset 8
        if nonceBound bits ≤ word ∨ 2^32 ≤ word then .error ⟨c.offset, .proofShape⟩
        else .ok (some word.toUInt32.toNat) := by
  simp only [streamReader, Verifier.Stream.nonce, Nat.ne_of_gt pos, ↓reduceIte, word_read]
  by_cases overflow : usizeBound ≤ c.offset + 8
  · simp [Verifier.Stream.spanFailure, overflow, Bind.bind, Except.bind]
  by_cases short : c.bytes.size < c.offset + 8
  · simp [Verifier.Stream.spanFailure, overflow, short, Bind.bind, Except.bind]
  simp [Verifier.Stream.spanFailure, overflow, short, Bind.bind, Except.bind,
    Verifier.Stream.nonceFailure]
  split_ifs <;> simp

/-- A partial proof word fails at its starting offset, even with zero work. -/
theorem truncated_nonce (valid : sampler ≤ work) (fixed : work - sampler = s.reservation)
    (pos : 0 < difficulty s) (cap : difficulty s ≤ 25) (c : Cursor)
    (fits : c.offset + 8 < usizeBound) (short : c.bytes.size < c.offset + 8) :
    verifyWith s i work sampler (streamReader c) check b =
      (.error (.wire ⟨c.offset, .truncated⟩), some ⟨s.initialWork, s.entryCursor⟩, b) := by
  apply read_error i valid fixed cap
  rw [stream_positive c pos, ite_eq_right (Nat.not_le.mpr fits), ite_eq_left short]

/-- A full word at or above the exclusive nonce bound is a wire error. -/
theorem malformed_nonce (valid : sampler ≤ work) (fixed : work - sampler = s.reservation)
    (pos : 0 < difficulty s) (cap : difficulty s ≤ 25) (c : Cursor)
    (fits : c.offset + 8 < usizeBound) (full : c.offset + 8 ≤ c.bytes.size)
    (bad : nonceBound (difficulty s) ≤ readLE c.bytes c.offset 8) :
    verifyWith s i work sampler (streamReader c) check b =
      (.error (.wire ⟨c.offset, .proofShape⟩), some ⟨s.initialWork, s.entryCursor⟩, b) := by
  apply read_error i valid fixed cap
  simp only [stream_positive c pos, Nat.not_le.mpr fits, Nat.not_lt.mpr full, bad,
    true_or, ↓reduceIte]

/-- Reservation failure leaves the whole challenge stream untouched. -/
theorem invalid_reservation (bad : work < sampler ∨ sampler + 262144 < work) :
    verifyBranch s i work sampler nonce check b = (.error .reservation, none, b) := by
  exact reservation_first (read := fun _ => .ok nonce) i bad

/-- An invalid difficulty or nonce stops before any debit or challenge. -/
theorem invalid_nonce (valid : sampler ≤ work) (fixed : work - sampler = s.reservation)
    (e : Failure)
    (bad : nonceError (if s.UsesFixedPrime then 0 else s.projectionGrindBits) nonce = some e) :
    verifyBranch s i work sampler nonce check b =
      (.error e, some ⟨s.initialWork, s.entryCursor⟩, b) := by
  exact branch_error (read := fun _ => .ok nonce) i valid fixed bad

/-- The fixed route skips the projection and sampler, even with no work left. -/
theorem fixed_exact (valid : sampler ≤ work) (fixed : work - sampler = s.reservation)
    (route : s.UsesFixedPrime) :
    verifyBranch s i work sampler none check b =
      (.ok (fixedPrimeAt s.rank), some ⟨s.initialWork, s.entryCursor⟩, b) := by
  exact start_fixed (q := publishedModulus s.rank) (bits := s.projectionGrindBits)
    (check := check) (b := b) (bindPrime := fun paid => finish (sample i paid b))
    (newMeter_schedule s valid fixed) route

/-- For an in-range nonce, work underflow takes precedence over a failed check.
Only a successful check, or zero difficulty, can start the candidate loop. -/
theorem sampled_exact (valid : sampler ≤ work) (fixed : work - sampler = s.reservation)
    (route : ¬s.UsesFixedPrime) (shape : nonceError s.projectionGrindBits nonce = none) :
    verifyBranch s i work sampler nonce check b =
      if s.preSamplingFails then (.error (.abort .work), some (prepare s).2, b)
      else if s.projectionGrindBits ≠ 0 ∧ check = false then
        (.error .grindFailed, some ⟨s.samplerWork.allowance, s.preSampling.2⟩, b)
      else finish (sample i ⟨s.samplerWork.allowance, s.preSampling.2⟩ b) := by
  exact start_sampled (fixed := s.UsesFixedPrime) (bits := s.projectionGrindBits) (read := fun _ => .ok nonce)
    (q := publishedModulus s.rank) (check := check) (b := b)
    (bindPrime := fun paid => finish (sample i paid b)) (failed := s.preSamplingFails)
    (after := ⟨s.samplerWork.allowance, s.preSampling.2⟩)
    (newMeter_schedule s valid fixed) route shape (prepare_exact s route)

end BinaryJoltQed.Piop.Integer.SamplerCursor
