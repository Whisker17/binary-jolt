import BinaryJoltQed.Piop.Composition.Proofs.Interfaces
import BinaryJoltQed.Piop.Openings.Defs.SheetFold
import BinaryJoltQed.Piop.Openings.Proofs.Security
import BinaryJoltQed.Verifier.Commitment.Whir.Bridge

/-!
# Direct openings at the reversed sheet point

The ideal verifier reads every trace column at a Boolean column index. Rust
interpolates the reported columns at one point. Authentication of that request
gives equality at that point. Equality for every point, together with an absent
endpoint claim, recovers the ideal check (`directOpening_iff`).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Openings.SheetFold

open Interactive Interaction Protocol Verifier Verifier.Transcript
open EvalContext (mleAt)
open Reduce.Cycles (TableView BatchShape CyclesOutput familyDeferred columnValuesAt
  committedValuesAt outputLanguage)

open private mleAt_append from BinaryJoltQed.Piop.Router.Cycles.Proofs.Languages
open private direct_checks mle_bits from BinaryJoltQed.Piop.Openings.Proofs.Security

variable {s t n : ℕ}

/-- The program draws exactly these vector lengths and returns. In particular
it never absorbs a message, which replay alone cannot detect. -/
def DrawsOnly : List ℕ → FS Error BitsOpening → Prop
  | [], .pure _ => True
  | m :: ms, .draw k next => k = m ∧ ∀ v, DrawsOnly ms (next v)
  | _, _ => False

private theorem rounds_draws (values : Fin (2 ^ (8 + s)) → F128)
    (k : (Fin s → F128) → (Fin (2 ^ 8) → F128) → FS Error BitsOpening)
    (last : ∀ π v, DrawsOnly [8] (k π v)) :
    DrawsOnly (List.replicate s 1 ++ [8]) (rounds s values k) := by
  induction s with
  | zero => exact last _ _
  | succ s ih =>
    rw [List.replicate_succ, List.cons_append, rounds, DrawsOnly]
    exact ⟨rfl, fun _ => ih _ _ fun _ _ => last _ _⟩

/-- After phase exhaustion Rust draws one scalar per sheet bit, then one
eight-element vector. For one sheet the vector is the first event.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem run_draws (planned : ℕ) (cycle : Fin t → F128) (columns : Array F128)
    (size : columns.size = 2 ^ (8 + s)) :
    DrawsOnly (List.replicate s 1 ++ [8]) (run ⟨false, planned, planned⟩ s cycle columns) := by
  simp only [run, bne_self_eq_false, Bool.or_self, Bool.false_eq_true, ↓reduceIte, size, ↓reduceDIte]
  exact rounds_draws _ _ fun _ _ => ⟨rfl, fun _ => trivial⟩

private theorem rounds_replay (π : Fin s → F128) (values : Fin (2 ^ (8 + s)) → F128)
    (k : (Fin s → F128) → (Fin (2 ^ 8) → F128) → FS Error BitsOpening) (rest : List F128) :
    (rounds s values k).runReplay (List.ofFn π ++ rest) =
      (k π (fold π values)).runReplay rest := by
  induction s with
  | zero =>
    obtain rfl : π = Fin.elim0 := funext fun i => i.elim0
    rfl
  | succ s ih =>
    rw [rounds, List.ofFn_succ, List.cons_append]
    change (rounds s (halve (π 0) values) (fun q => k (Fin.cons (π 0) q))).runReplay
      (List.ofFn (Fin.tail π) ++ rest) = _
    rw [ih, Fin.cons_self_tail, fold]

/-- The replay leaves the suffix for the commitment proof. Only the sheet
coordinates reverse between the draw tape and the request.
`crates/binary-jolt-verifier/src/verifier/sheet_fold.rs::SheetFold::new` -/
theorem run_replay (planned : ℕ) (cycle : Fin t → F128) (values : Fin (2 ^ (8 + s)) → F128)
    (π : Fin s → F128) (ρ : Fin 8 → F128) (rest : List F128) :
    (run ⟨false, planned, planned⟩ s cycle (Array.ofFn values)).runReplay
        (List.ofFn π ++ (List.ofFn ρ ++ rest)) =
      .ok (request cycle (π ∘ Fin.rev) ρ (fold π values), rest) := by
  simp only [run, bne_self_eq_false, Bool.or_self, Bool.false_eq_true, ↓reduceIte,
    Array.size_ofFn, ↓reduceDIte, Array.getElem_ofFn, rounds_replay]
  have take : (List.ofFn ρ ++ rest).take 8 = List.ofFn ρ :=
    List.take_left' (by simp)
  have drop : (List.ofFn ρ ++ rest).drop 8 = rest := List.drop_left' (by simp)
  rw [FS.runReplay, ite_eq_left (by decide)]
  simp only [take, drop, List.length_ofFn, ↓reduceDIte, FS.runReplay]
  congr 3
  funext i
  simp only [Vector.get, List.getElem_toArray, List.getElem_ofFn, Fin.val_cast]

private theorem mle_high (x : F128) (u : Fin n → F128) (v : Fin (2 ^ (n + 1)) → F128) :
    mleAt (Fin.snoc u x) v = mleAt u (halve x v) := by
  rw [Fin.snoc_eq_append, mleAt_append]
  apply congrArg (mleAt u)
  funext i
  rw [mleAt]
  erw [Fin.sum_univ_two]
  simp [Protocol.eq, Protocol.bits, halve, add_right_comm (1 : F128) x,
    CharTwo.add_self_eq_zero]

/-- The scalar value of Rust's folded columns at ρ is the extension of the
original vector at (ρ, reverse π), with column index `i + 256 * sheet`.
`crates/binary-jolt-verifier/src/commitment.rs::BitsOpening::value`,
`crates/binary-jolt-verifier/src/verifier/sheet_fold.rs::SheetFold::new` -/
theorem fold_eval (π : Fin s → F128) (ρ : Fin 8 → F128) (values : Fin (2 ^ (8 + s)) → F128) :
    mleAt ρ (fold π values) = mleAt (Fin.append ρ (π ∘ Fin.rev)) values := by
  induction s with
  | zero => rw [fold, Fin.append_right_nil _ _ rfl]; rfl
  | succ s ih =>
    have rev : π ∘ Fin.rev = Fin.snoc (Fin.tail π ∘ Fin.rev) (π 0) := by
      rw [← Fin.cons_comp_rev, Fin.cons_self_tail]
    rw [fold, ih, rev, Fin.append_snoc, mle_high]

open private swap_mle from BinaryJoltQed.Piop.Composition.Proofs.Interfaces

variable {admitted : Admitted} {O : OracleBundle} {view : TableView admitted O}
  {shape : BatchShape admitted} {access : ColumnAccess view}

/-- Each of the 256 columns at a physical row point. Row number
`cycle + 2^logT * sheet` selects a cycle and a sheet.
`crates/binary-jolt-verifier/src/commitment.rs::BitsOpening` -/
def rowValues (view : TableView admitted O) (data : O.Data)
    (row : Fin (admitted.logT + view.logCommittedSheets) → F128) (i : Fin (2 ^ 8)) : F128 :=
  mleAt row fun j => view.cells data (Tables.slice j.val 0 admitted.logT)
    (committedColumn view (Tables.concat i (Tables.slice j.val admitted.logT view.logCommittedSheets)))

private theorem row_split (data : O.Data) (cycle : Fin admitted.logT → F128)
    (sheet : Fin view.logCommittedSheets → F128) (i : Fin (2 ^ 8)) :
    rowValues view data (Fin.append cycle sheet) i =
      mleAt sheet fun j => committedValuesAt view cycle data
        (committedColumn view (Tables.concat i j)) := by
  rw [rowValues, mleAt_append, swap_mle]
  apply congrArg (mleAt sheet)
  funext j
  apply congrArg (mleAt cycle)
  funext k
  have low : Tables.slice (Tables.concat k j).val 0 admitted.logT = k := by
    apply Fin.ext
    simp only [Tables.slice, Tables.concat, pow_zero, Nat.div_one, Nat.add_mul_mod_self_left,
      Nat.mod_eq_of_lt k.isLt]
  have high : Tables.slice (Tables.concat k j).val admitted.logT view.logCommittedSheets = j := by
    apply Fin.ext
    simp only [Tables.slice, Tables.concat, Nat.add_mul_div_left _ _ (Nat.two_pow_pos _),
      Nat.div_eq_of_lt k.isLt, zero_add, Nat.mod_eq_of_lt j.isLt]
  rw [low, high]

/-- The physical row extension followed by the column extension agrees with
the ideal query, which keeps the cycle point separate from (ρ, reverse π).
`crates/binary-jolt-verifier/src/verifier/sheet_fold.rs::SheetFold::new` -/
theorem row_eval (agree : access.Agrees) (data : O.Data) (cycle : Fin admitted.logT → F128)
    (π : Fin view.logCommittedSheets → F128) (ρ : Fin 8 → F128) :
    let q := access.query (Fin.append ρ (π ∘ Fin.rev)) cycle
    mleAt ρ (rowValues view data (Fin.append cycle (π ∘ Fin.rev))) =
      access.read q (O.answer data q) := by
  dsimp only
  rw [agree data (Fin.append ρ (π ∘ Fin.rev)) cycle, mleAt_append]
  exact congrArg (mleAt ρ) (funext (row_split data cycle _))

/-- The configured witness receives the three coordinate blocks in precisely
this order. Only the sheet block changes direction.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem columnQuery_eq (spec : Spec.Shape) (cycle : Fin spec.logT → F128)
    (π : Fin spec.placement.logSheets → F128) (ρ : Fin 8 → F128) :
    Composition.columnQuery spec (Fin.append ρ (π ∘ Fin.rev)) cycle =
      (ρ, cycle, π ∘ Fin.rev) := by
  refine Prod.ext (funext fun i => ?_) (Prod.ext (funext fun i => ?_) (funext fun i => ?_))
  · simp only [Composition.columnQuery, EvalContext.slice, EvalContext.coord, zero_add,
      dite_eq_left (show i.val < 8 + spec.placement.logSheets by omega)]
    exact Fin.append_left _ _ i
  · simp [Composition.columnQuery, EvalContext.slice, EvalContext.coord, i.isLt]
  · simp only [Composition.columnQuery, EvalContext.slice, EvalContext.coord,
      dite_eq_left (show 8 + i.val < 8 + spec.placement.logSheets by omega)]
    exact Fin.append_right _ _ i

/-- The commitment authenticates all 128 claimed partials at the physical row
and the high column coordinate ρ₇. The predicate `accepts` fixes the commitment
state and its opening verifier. This contract assumes no individual column equality.
`crates/binary-jolt-verifier/src/commitment.rs::BitsOpening::claim`,
`crates/binary-jolt-verifier/src/whir/bridge.rs::slice_claims` -/
def Authenticates (view : TableView admitted O) (data : O.Data)
    (accepts : BitsOpening → Prop) : Prop :=
  ∀ cycle sheet ρ columns, accepts (request (t := admitted.logT) (s := view.logCommittedSheets)
      cycle sheet ρ columns) →
    Whir.partials (Array.ofFn columns) (ρ (Fin.last 7)) =
      Whir.partials (Array.ofFn (rowValues view data (Fin.append cycle sheet))) (ρ (Fin.last 7))

private theorem get_column (v : Fin n → F128) (b : ℕ) (h : b < n) :
    (Array.ofFn v)[b]! = v ⟨b, h⟩ := by
  rw [getElem!_pos (Array.ofFn v) b (by simpa using h), Array.getElem_ofFn]

private theorem partials_halve (v : Fin (2 ^ 8) → F128) (x : F128) :
    Whir.partials (Array.ofFn v) x = Vector.ofFn (halve (n := 7) x v) := by
  rw [Whir.partials_eq _ _ (by simp)]
  ext b hb : 1
  simp only [Whir.partialsSpec, Vector.getElem_ofFn, Transparent.claimedPartial,
    get_column v b (by omega), get_column v (b + 128) (by omega), halve, Tables.concat,
    Fin.val_zero, Fin.val_one, mul_zero, add_zero, mul_one]
  ring

private theorem partials_eval (v w : Fin (2 ^ 8) → F128) (ρ : Fin 8 → F128)
    (h : Whir.partials (Array.ofFn v) (ρ (Fin.last 7)) =
      Whir.partials (Array.ofFn w) (ρ (Fin.last 7))) : mleAt ρ v = mleAt ρ w := by
  rw [partials_halve, partials_halve] at h
  have same : halve (n := 7) (ρ (Fin.last 7)) v = halve (ρ (Fin.last 7)) w := by
    funext i
    simpa only [Vector.getElem_ofFn] using congrArg (fun a : Vector F128 128 => a[i.val]) h
  have eq := mle_high (ρ (Fin.last 7)) (Fin.init ρ) v
  rw [same, ← mle_high, Fin.snoc_init_self] at eq
  exact eq

/-- An authenticated request gives exactly the ideal answer at the sampled
point. The left side uses the original, unfolded claims in flat column order.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem authenticated_eval {accepts : BitsOpening → Prop} {data : O.Data}
    (auth : Authenticates view data accepts) (agree : access.Agrees)
    (cycle : Fin admitted.logT → F128) (values : Fin (2 ^ columnRounds view) → F128)
    (π : Fin view.logCommittedSheets → F128) (ρ : Fin 8 → F128)
    (accepted : accepts (request cycle (π ∘ Fin.rev) ρ (fold π values))) :
    let q := access.query (Fin.append ρ (π ∘ Fin.rev)) cycle
    mleAt (Fin.append ρ (π ∘ Fin.rev)) values = access.read q (O.answer data q) := by
  rw [← fold_eval]
  exact (partials_eval _ _ ρ (auth _ _ _ _ accepted)).trans (row_eval agree data cycle π ρ)

/-- With no growth the trace vector fills the entire column and sheet cube.
`crates/binary-jolt-verifier/src/verifier/sheet_fold.rs::SheetFold::new` -/
def reported (same : view.logTraceSheets = view.logCommittedSheets)
    (claim : CyclesOutput view shape) (z : Fin (2 ^ columnRounds view)) : F128 :=
  claim.columns (Fin.cast (by simp [columnRounds, TableView.traceColumns, same, pow_add]) z)

/-- An accepted replay of the no-growth branch agrees with the ideal query at
the drawn point and leaves exactly the supplied suffix for the main proof.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem authenticated_replay {accepts : BitsOpening → Prop} {data : O.Data}
    (auth : Authenticates view data accepts) (agree : access.Agrees)
    (same : view.logTraceSheets = view.logCommittedSheets) (claim : CyclesOutput view shape)
    (planned : ℕ) (π : Fin view.logCommittedSheets → F128) (ρ : Fin 8 → F128)
    {opening : BitsOpening} {rest unused : List F128}
    (replay : (run ⟨false, planned, planned⟩ view.logCommittedSheets claim.point
      (Array.ofFn (reported same claim))).runReplay (List.ofFn π ++ (List.ofFn ρ ++ rest)) =
        .ok (opening, unused))
    (accepted : accepts opening) :
    let q := access.query (Fin.append ρ (π ∘ Fin.rev)) claim.point
    unused = rest ∧ mleAt ρ (fold π (reported same claim)) = access.read q (O.answer data q) := by
  rw [run_replay, Except.ok.injEq, Prod.mk.injEq] at replay
  obtain ⟨rfl, rfl⟩ := replay
  exact ⟨rfl, (fold_eval π ρ _).trans (authenticated_eval auth agree _ _ π ρ accepted)⟩

private theorem all_points {v w : Fin (2 ^ (8 + s)) → F128}
    (h : ∀ (π : Fin s → F128) (ρ : Fin 8 → F128),
      mleAt (Fin.append ρ (π ∘ Fin.rev)) v = mleAt (Fin.append ρ (π ∘ Fin.rev)) w) :
    v = w := by
  funext z
  let x : Fin (8 + s) → F128 := Protocol.bits z
  have e := h (fun j => x (Fin.natAdd 8 j.rev)) (fun i => x (Fin.castAdd s i))
  simp only [Function.comp_def, Fin.rev_rev, Fin.append_castAdd_natAdd, x, mle_bits] at e
  exact e

/-- The ideal direct check is equivalent to an absent endpoint and agreement
at *every* choice of Rust's sheet and column draws. A single authenticated
request gives one instance of the universal condition via `authenticated_eval`.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem directOpening_iff (same : view.logTraceSheets = view.logCommittedSheets)
    (agree : access.Agrees) (claim : CyclesOutput view shape) (data : O.Data) :
    ((directOpening view shape access claim).eval data ⟨⟩).1.all Choreo.VerifierCheck.holds = true ↔
      claim.endpoint = none ∧
      ∀ (π : Fin view.logCommittedSheets → F128) (ρ : Fin 8 → F128),
        let q := access.query (Fin.append ρ (π ∘ Fin.rev)) claim.point
        mleAt ρ (fold π (reported same claim)) = access.read q (O.answer data q) := by
  have direct : familyDeferred view shape = false := by
    simp [familyDeferred, TableView.grows, same]
  rw [direct_checks agree direct]
  cases endpoint : claim.endpoint with
  | some e => simp [outputLanguage, endpoint, direct]
  | none =>
    simp only [outputLanguage, Set.mem_ofPred_eq, endpoint, direct, Option.isSome_none,
      Option.not_mem_none, false_implies, implies_true, and_true, true_and, fold_eval]
    constructor
    · intro correct π ρ
      rw [agree data (Fin.append ρ (π ∘ Fin.rev)) claim.point]
      apply congrArg (mleAt _)
      funext z
      unfold reported
      rw [correct]
      rfl
    · intro h
      have eq : reported same claim = fun z =>
          committedValuesAt view claim.point data (committedColumn view z) := by
        apply all_points
        intro π ρ
        exact (h π ρ).trans (agree data _ _)
      funext y
      exact congrFun eq (Fin.cast (by simp [columnRounds, TableView.traceColumns, same, pow_add]) y)

end BinaryJoltQed.Piop.Openings.SheetFold
