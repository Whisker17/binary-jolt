import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.ReadPrice
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PrependBudget
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PublicRows
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ResumeCycles
import BinaryJoltQed.Piop.Ledger.Proofs.Epoch1.Prices
import BinaryJoltQed.Piop.Memory.Read.Proofs.Epoch1.Plan

/-!
# Memory rows after the checked cycles

The public reader has no comparison phases. Its output point and three register
coefficients form one product challenge. With crossings the protection draw is
another product, with one shared virtual fold and an address only for a store.
The public image contributes nothing between the read and value windows.

The continuation starts at the first unused row. Its fit and prices, and the
semantic obligations of the two memory batches, are separate.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.MemoryBudget

open scoped ENNReal NNReal
open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Ledger Ledger.Epoch1
open PublicRows (Row rows_append roundRows roundNodes)
open Commitment (reader)
open CrossingRegistration.AdmittedShape (Auxiliary dimension)
open Memory
open Memory.Bytecode.HostComposition (errors)
open BinaryDraws (price)
open PathBudget (Fits atNode)
open private PublicRows.one_part PublicRows.linear PublicRows.native_rounds
  PublicRows.exit_rows PublicRows.round_count from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PublicRows
open private squeeze_rows BinaryDraws.charge from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices
open private Ledger.Epoch1.ReplayShape.output_loss from
  BinaryJoltQed.Piop.Ledger.Proofs.Epoch1.Prices
open private Configured.protect_loss Configured.read_cost from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.ReadPrice
open private nodeError_one from BinaryJoltQed.Piop.Ledger.Proofs.Statements

local notation "rows" => PublicRows.rows
local notation "replay" => CrossingRegistration.AdmittedShape.replay

variable {s : Spec.Epoch1.Shape} (i : Spec.Epoch1.Instance s) (a : Auxiliary)

/-- The same geometry and reader as the two moves in the public continuation. -/
abbrev plan := (readPlan (portGeometry i.frame)).toPortPlan
abbrev ram := (reader i).admitted.logKRam
abbrev time := (reader i).admitted.logT
abbrev readSpec := Read.configuredProtocolSpec (plan i) (ram i) (time i)
abbrev valueSpec := Value.valueEvaluationProtocolSpec (time i) (Read.writerCount (plan i))

def protectRow (active writer : Bool) (k : ℕ) : Row :=
  if active then
    ((if writer then k else 0) + 2, ⟨.draw .ramProtect 0, .binary (if writer then k + 2 else 1)⟩)
  else (1, ⟨.draw .readProtection 0, .binary 1⟩)

def readRows (k t : ℕ) (protection : Row) : List Row :=
  (k + 3, ⟨.draw .output 0, .binary k⟩) :: protection ::
    (3, ⟨.draw (.batching .read) 0, .binary 1⟩) :: roundRows .read (k + t) 3

def valueRows (t : ℕ) : List Row :=
  (2, ⟨.draw (.challenges .value) 0, .binary 1⟩) ::
    (2, ⟨.draw (.batching .value) 0, .binary 1⟩) :: roundRows .value t 4

private theorem rounds (stage : Stage) (n d : ℕ) :
    rows (sumcheck ⟨stage, .binary, n, d, [], [], []⟩) = roundRows stage n d := by
  by_cases h : n = 0
  · subst n
    exact (congrArg rows (rounds_native stage .binary 0 d)).trans (by rfl)
  exact PublicRows.native_rounds stage n d h

private theorem output_rows (k : ℕ) (pos : 1 ≤ k) :
    rows (draw .output (.phase 1) [group (.point k) 0 ++ group (.linear 3) 1]) =
      [(k + 3, ⟨.draw .output 0, .binary k⟩)] := by
  have size : coordinates (group (.point k) 0 ++ group (.linear 3) 1) = k + 3 := by
    rewrite [coords_append, group_coordinates, group_coordinates]
    rfl
  have loss : phaseLoss (group (.point k) 0 ++ group (.linear 3) 1) = k :=
    (Ledger.Epoch1.ReplayShape.output_loss k 0).trans (max_eq_left pos)
  rw [PublicRows.one_part .output (.phase 1) _ rfl,
    squeeze_rows .output (.phase 1) _ rfl size (by omega), loss]

private theorem protection_rows (r : ReplayShape) :
    rows (if r.crossings.isEmpty then plainLinear .readProtection 1
      else draw .ramProtect (.phase 1) [r.protectGroups]) =
      [protectRow (!r.crossings.isEmpty) r.store.isSome r.logKRam] := by
  cases r.crossings.isEmpty with
  | true => exact PublicRows.linear .readProtection 1 Nat.one_pos
  | false =>
    have size : coordinates r.protectGroups = (if r.store.isSome then r.logKRam else 0) + 2 := by
      rw [ReplayShape.protectGroups, ramProtectGroups, coords_append, coords_append,
        group_coordinates, group_coordinates]
      cases r.store.isSome
      · rfl
      · change coordinates (group (.point r.logKRam) 0) + 1 + 1 = r.logKRam + 2
        rewrite [group_coordinates]
        rfl
    have loss : phaseLoss r.protectGroups = if r.store.isSome then r.logKRam + 2 else 1 := by
      rw [ReplayShape.protectGroups, Configured.protect_loss _ _ _ Nat.one_pos]
      cases r.store.isSome <;> rfl
    change rows (draw .ramProtect (.phase 1) [r.protectGroups]) = _
    rewrite [PublicRows.one_part .ramProtect (.phase 1) _ rfl,
      squeeze_rows .ramProtect (.phase 1) _ rfl size (by omega), loss, protectRow]
    rfl

abbrev protection :=
  protectRow (!(replay i a).crossings.isEmpty) (replay i a).store.isSome (ram i)

/-- The output phase pays the RAM exponent, since the three register
coefficients use a disjoint relation and the reader has at least five bits.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream` -/
theorem read_rows :
    rows (replay i a).readEvents = readRows (ram i) (time i) (protection i a) := by
  let r := replay i a
  have hk : r.logKRam = ram i := (reader i).ram
  have ht : r.logT = time i := (reader i).time
  have bound : 5 ≤ ram i := (readConfig (reader i).program).ramBound
  have pos : 1 ≤ r.logKRam := by
    rw [hk]
    exact le_trans (by decide : 1 ≤ 5) bound
  have noPairs : r.pairReads = false := rfl
  have members : r.readMembers = [] := rfl
  change rows r.readEvents = _
  rewrite [ReplayShape.readEvents, rows_append, rows_append, rows_append, rows_append,
    protection_rows, PublicRows.linear (.batching .read) 3 (by decide), members, rounds,
    PublicRows.exit_rows, noPairs, show 3 + 3 * false.toNat = 3 by rfl, output_rows _ pos,
    hk, ht, List.append_nil]
  rfl

theorem image_empty : (replay i a).imageEvents = [] := rfl

/-- Both coefficient pairs precede the quartic rounds. The writer endpoint
vector is sent only after those rounds.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::verify_stream` -/
theorem value_rows : rows (replay i a).valueEvents = valueRows (time i) := by
  have ht : (replay i a).logT = time i := (reader i).time
  rewrite [ReplayShape.valueEvents, rows_append, rows_append, rows_append,
    PublicRows.linear (.challenges .value) 2 (by decide),
    PublicRows.linear (.batching .value) 2 (by decide),
    rounds, PublicRows.exit_rows, List.append_nil, ht]
  rfl

theorem row_counts :
    (rows (replay i a).readEvents).length = 3 + (ram i + time i) ∧
    (rows (replay i a).valueEvents).length = 2 + time i := by
  rw [read_rows, value_rows]
  simp only [readRows, valueRows, List.length_cons, roundRows, List.length_map,
    PublicRows.round_count]
  constructor <;> omega

/-- After the weight draw, coverage has no priced move when M has no
reservation. Public programs skip the whole image window.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
theorem memory_cut (off : s.placement.integer = none) :
    let r := replay i a
    PublicRows.later r = (cycleRows (checkedCycleEvents r)).map Prod.snd ++
      (rows r.readEvents).map Prod.snd ++ (rows r.valueEvents).map Prod.snd ++
      (r.bytecodeEvents ++ r.reductionEvents ++ r.openingEvents).flatMap Event.nodes := by
  intro r
  have noneM : r.reserved = none :=
    (CrossingRegistration.AdmittedShape.unreserved i a
      (i.placed.integer_none_iff.mp off)).2.2.2.2.1
  have products : r.products = [] := rfl
  have image : r.imageEvents = [] := image_empty i a
  have cycles : r.cycleEvents = checkedCycleEvents r ++ [.check .coverage] := by
    rw [ReplayShape.cycleEvents, products, noneM]
    simp only [checkedCycleEvents, cycleBatchEvents, Option.toList_none,
      List.flatMap_nil, List.append_nil]
  simp only [PublicRows.later, image, cycles, PublicRows.rows_nodes, cycleRows_nodes,
    List.flatMap_append, List.flatMap_cons, List.flatMap_nil, Event.nodes, List.nil_append,
    List.append_assoc]

/-- The read products retain their components. A zero-length address in
the load-only product does not remove the scalar or the virtual fold. -/
inductive Sample : Type → ℕ → Prop where
  | binary {X : Type} {n : ℕ} (h : BinarySample X n) : Sample X n
  | output (k : ℕ) : Sample ((Fin k → F128) × (Fin 3 → F128)) (k + 3)
  | protect (b : ℕ) : Sample ((Fin b → F128) × F128 × (Fin 1 → F128)) (b + 2)

theorem Sample.charged {X : Type} {n : ℕ} (h : Sample X n) : ¬ Subsingleton X := by
  cases h with
  | binary b => exact b.charged
  | output k => exact not_subsingleton ((Fin k → F128) × (Fin 3 → F128))
  | protect b => exact not_subsingleton ((Fin b → F128) × F128 × (Fin 1 → F128))

/-- Neither crossing family introduces a comparison. Both read virtually,
so even two reservations contribute a single fold and at most one writer. -/
theorem plan_counts :
    let r := replay i a
    Read.portComparisons (plan i) = [] ∧
    Read.accessorCount (plan i) = r.crossings.length ∧
    Read.writerCount (plan i) = r.store.isSome.toNat ∧
    Read.writerBits (plan i) (ram i) = (if r.store.isSome then ram i else 0) ∧
    Read.foldCount (plan i) = (!r.crossings.isEmpty).toNat := by
  have load : (replay i a).load = dimension i.frame .load := rfl
  have store : (replay i a).store = dimension i.frame .store := rfl
  simp only [plan, readPlan, Reduce.Ports.occupiedFamilies, List.filter_cons, List.filter_nil,
    ReplayShape.crossings, load, store, dimension]
  cases (portGeometry i.frame).occupied .load <;> cases (portGeometry i.frame).occupied .store <;>
    exact ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- The projections used by the verifier recover the actual input point
and register coefficients, for every outcome of the comparison prefix. -/
theorem output_components :
    let cs := Read.portComparisons (plan i)
    ∃ e : Read.OutputDraw (ram i) cs ≃ ((Fin (ram i) → F128) × (Fin 3 → F128)),
      ∀ (x : Read.OutputDraw (ram i) cs) (y : Read.ComparisonOutcome cs),
        Read.outputPoint (addressBits := ram i) cs x = (e x).1 ∧
        Read.registerCoefficients (addressBits := ram i) cs x y = (e x).2 := by
  dsimp only [plan]
  rw [Read.Epoch1.portComparisons_toPortPlan]
  exact ⟨Equiv.refl _, fun _ _ => ⟨rfl, rfl⟩⟩

private theorem mask (g : Reduce.Ports.PortGeometry) (k : ℕ) :
    let p := (readPlan g).toPortPlan
    let row := protectRow (g.occupied .load || g.occupied .store) (g.occupied .store) k
    Sample (Read.ProtectionDraw k p) row.1 ∧
      row.2.price.error = Read.protectionError k p := by
  simp only [readPlan, Reduce.Ports.occupiedFamilies, List.filter_cons, List.filter_nil]
  cases g.occupied .load <;> cases g.occupied .store
  · exact ⟨.binary .scalar, nodeError_one⟩
  · exact ⟨.protect k, rfl⟩
  · exact ⟨.protect 0, rfl⟩
  · exact ⟨.protect k, rfl⟩

/-- No crossing draws just the native scalar. With a load alone the fold
has its own relation. A store puts all address and scalar losses together.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::groups` -/
theorem protection_price :
    Sample (Read.ProtectionDraw (ram i) (plan i)) (protection i a).1 ∧
    (protection i a).2.price.error = Read.protectionError (ram i) (plan i) := by
  have eq : protection i a = protectRow
      ((portGeometry i.frame).occupied .load || (portGeometry i.frame).occupied .store)
      ((portGeometry i.frame).occupied .store) (ram i) := by
    have load : (replay i a).load = dimension i.frame .load := rfl
    have store : (replay i a).store = dimension i.frame .store := rfl
    simp only [protection, ReplayShape.crossings, load, store, dimension]
    cases (portGeometry i.frame).occupied .load <;>
      cases (portGeometry i.frame).occupied .store <;> rfl
  rw [eq]
  exact mask (portGeometry i.frame) (ram i)

/-- The product prefix and the binary remainder share a single row index. -/
inductive Draws : OracleProtocolSpec → List Row → Prop where
  | binary {p xs} (h : BinaryDraws p xs) : Draws p xs
  | cons {X : Type} {p : OracleProtocolSpec} {row : Row} {xs}
      (sample : Sample X row.1) (next : Draws p xs) :
      Draws (OracleProtocolSpec.challenge X p) (row :: xs)

private theorem codec_draws {d : ℕ} (codec : Sumcheck.Codec F128 d)
    (n : ℕ) (ns : List Ledger.Epoch1.Node) (size : ns.length = n) :
    BinaryDraws (codec.sumcheckProtocolSpec n) (ns.map fun node => (1, node)) := by
  induction n generalizing ns with
  | zero =>
    rw [List.length_eq_zero_iff.mp size]
    exact .done
  | succ n ih =>
    cases ns with
    | nil => simp at size
    | cons node ns =>
      have step : BinaryDraws codec.roundProtocolSpec [(1, node)] :=
        .message fun _ => .scalar .done
      exact step.append (ih ns (Nat.succ.inj size))

private theorem messages (n : ℕ) : BinaryDraws (Read.messagesProtocolSpec n) [] := by
  induction n with
  | zero => exact .done
  | succ n ih => exact .message fun _ => ih.append BinaryDraws.done

private theorem read_tail (p : Read.PortPlan) (n : ℕ) :
    BinaryDraws (Read.afterProtectionProtocolSpec p n)
      ((3, ⟨.draw (.batching .read) 0, .binary 1⟩) :: roundRows .read n 3) := by
  have values : BinaryDraws (Read.readValuesProtocolSpec p) [] := by
    iterate 7 refine BinaryDraws.message fun _ => ?_
    exact (messages (Read.endpointCount p)).append BinaryDraws.done
  have body := (codec_draws cubicCodec n _ (PublicRows.round_count .read n 3)).append values
  rw [List.append_nil] at body
  exact .vector (by decide : 0 < 3) body

theorem read_draws : Draws (readSpec i) (rows (replay i a).readEvents) := by
  rw [read_rows]
  have empty : Read.portComparisons (plan i) = [] :=
    Read.Epoch1.portComparisons_toPortPlan (readPlan (portGeometry i.frame))
  rw [readSpec, Read.configuredProtocolSpec, empty, Read.OutputDraw]
  refine Draws.cons (row := (ram i + 3, ⟨.draw .output 0, .binary (ram i)⟩))
    (.output (ram i)) ?_
  refine Draws.cons (row := protection i a) (protection_price i a).1 ?_
  exact .binary (read_tail (plan i) (ram i + time i))

theorem value_draws : BinaryDraws (valueSpec i) (rows (replay i a).valueEvents) := by
  rw [value_rows]
  have values : BinaryDraws (Value.valuesProtocolSpec (Read.writerCount (plan i))) [] := by
    iterate 5 refine BinaryDraws.message fun _ => ?_
    exact .done
  have body := (codec_draws Value.quarticCodec (time i) _
    (PublicRows.round_count .value (time i) 4)).append values
  rw [List.append_nil] at body
  exact .vector (by decide : 0 < 2) (.vector (by decide : 0 < 2) body)

section Prices

private def cost (xs : List Row) (j : ℕ) : ℝ≥0∞ :=
  (xs[j]?.map fun row => row.2.price.error).getD 0

private theorem full_cost {p : OracleProtocolSpec} (xs : List Row)
    (c : ChallengeNode oracleRoles p) : price xs c = cost xs (PhaseMap.localIndex c) := by
  simp only [price, BinaryDraws.prefixPrice, BinaryDraws.charge, List.take_length, cost]

private theorem round_cost (stage : Stage) (n d j : ℕ) (hj : j < n) (later : List Row) :
    cost (roundRows stage n d ++ later) j = nodeError d := by
  have len : j < (roundRows stage n d).length := by
    rw [roundRows, List.length_map, PublicRows.round_count]
    exact hj
  have inside : j < (List.replicate n d).length := by
    rw [List.length_replicate]
    exact hj
  rw [cost, List.getElem?_append_left len]
  simp only [roundRows, roundNodes, List.getElem?_map, List.getElem?_zipIdx,
    List.getElem?_eq_getElem inside, List.getElem_replicate, Option.map_some, Option.getD_some]
  rfl

private theorem read_price_aux (p : Read.PortPlan) (k t : ℕ) (row : Row)
    (empty : Read.portComparisons p = []) (paid : row.2.price.error = Read.protectionError k p)
    (later : List Row) :
    price (s := Read.configuredProtocolSpec p k t) (readRows k t row ++ later) =
      Read.configuredRoundError p k t := by
  funext c
  rw [full_cost]
  symm
  refine Configured.read_cost p k t (cost (readRows k t row ++ later))
    (by simp [empty]) rfl ?_ ?_ 3 (by simp [empty]) paid rfl ?_ c
  · intro j
    have len : (Read.portComparisons p).length = 0 := congrArg List.length empty
    exact (Nat.not_lt_zero _ (j.isLt.trans_eq len)).elim
  · simp [empty]
  · intro j hj
    rw [show 3 + j = j + 1 + 1 + 1 by omega, readRows, cost]
    simp only [List.cons_append, List.getElem?_cons_succ]
    exact round_cost .read (k + t) 3 j hj later

/-- The same local prices hold with any rows still to be used, including
the entire value batch. No comparison or separate register node is skipped. -/
theorem read_price (later : List Row) :
    price (s := readSpec i) (rows (replay i a).readEvents ++ later) =
      Read.configuredRoundError (plan i) (ram i) (time i) := by
  rw [read_rows]
  exact read_price_aux _ _ _ _ (plan_counts i a).1 (protection_price i a).2 later

private theorem value_rounds (writers n : ℕ)
    (c : ChallengeNode oracleRoles (FreeM.append (Value.quarticCodec.sumcheckProtocolSpec n)
      fun _ => Value.valuesProtocolSpec writers)) :
    PhaseMap.localIndex c < n ∧
    errors (q := Value.valuesProtocolSpec writers) (Value.quarticCodec.sumcheckRbrError n)
      (fun _ => 0) c = nodeError 4 := by
  induction n with
  | zero =>
    rcases c with ⟨_ | ⟨_, _ | ⟨_, _ | ⟨_, _ | ⟨_, _ | ⟨_, e⟩⟩⟩⟩⟩, h⟩
    all_goals exact nomatch h
  | succ n ih =>
    rcases c with ⟨_ | ⟨_, _ | ⟨⟨⟩, child⟩⟩, h⟩
    · exact nomatch h
    · refine ⟨Nat.zero_lt_succ _, ?_⟩
      change ((((4 : ℕ) : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) = _
      rw [ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0), ENNReal.coe_natCast,
        ENNReal.coe_natCast]
      rfl
    · obtain ⟨lt, eq⟩ := ih ⟨child,h⟩
      refine ⟨?_, eq⟩
      exact Nat.add_lt_add_left (Nat.add_lt_add_left lt 1) 0 |>.trans_eq
        ((Nat.zero_add _).trans (Nat.one_add n))

private theorem value_price_aux (t writers : ℕ) (later : List Row) :
    price (s := Value.valueEvaluationProtocolSpec t writers) (valueRows t ++ later) =
      Value.valueEvaluationRoundError t writers := by
  funext c
  rw [full_cost]
  rcases c with ⟨_ | ⟨⟨⟩, _ | ⟨⟨⟩, child⟩⟩, h⟩
  · exact nodeError_one
  · exact nodeError_one
  let d : ChallengeNode oracleRoles (FreeM.append (Value.quarticCodec.sumcheckProtocolSpec t)
      fun _ => Value.valuesProtocolSpec writers) := ⟨child, h⟩
  obtain ⟨lt, eq⟩ := value_rounds writers t d
  change cost (valueRows t ++ later) (1 + (1 + PhaseMap.localIndex d)) = _
  simp only [valueRows, cost, Nat.one_add, List.cons_append, List.getElem?_cons_succ]
  exact (round_cost .value t 4 _ lt later).trans eq.symm

theorem value_price (later : List Row) :
    price (s := valueSpec i) (rows (replay i a).valueEvents ++ later) =
      Value.valueEvaluationRoundError (time i) (Read.writerCount (plan i)) := by
  rw [value_rows]
  exact value_price_aux _ _ later

/-- The drops used by the memory continuation remove exactly these two
windows. Both identifications are equalities of functions on challenge nodes. -/
theorem memory_prices (later : List Row) :
    let r := replay i a
    let xs := rows r.readEvents ++ (rows r.valueEvents ++ later)
    let ys := xs.drop (3 + (ram i + time i))
    price (s := readSpec i) xs = Read.configuredRoundError (plan i) (ram i) (time i) ∧
    ys = rows r.valueEvents ++ later ∧
    price (s := valueSpec i) ys =
      Value.valueEvaluationRoundError (time i) (Read.writerCount (plan i)) ∧
    ys.drop (2 + time i) = later := by
  intro r xs ys
  have first : ys = rows r.valueEvents ++ later := by
    change (rows r.readEvents ++ (rows r.valueEvents ++ later)).drop (3 + (ram i + time i)) = _
    exact List.drop_left' (row_counts i a).1
  refine ⟨read_price i a _, first, ?_, ?_⟩
  · rw [first]
    exact value_price i a later
  · rw [first]
    exact List.drop_left' (row_counts i a).2

end Prices

section Paths

open private width from BinaryJoltQed.Piop.Composition.Proofs.Position.Path
open private PathBudget.Cut PathBudget.binary_cut PathBudget.cut_receiver from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PrependBudget

variable {p q : OracleProtocolSpec} {xs : List Row}

/-- Positions count the two product draws exactly as they count a single
vector. Every node has its actual carrier and a successful lookup. -/
theorem Draws.sample_at (draws : Draws p xs) (c : ChallengeNode oracleRoles p) :
    PhaseMap.localIndex c = before c ∧
    ∃ row, xs[before c]? = some row ∧
      Sample ((challengeSpec oracleRoles p).Range c) row.1 := by
  induction draws with
  | binary h =>
    obtain ⟨index, row, found, sample⟩ := h.sample_at c
    exact ⟨index, row, found, .binary sample⟩
  | @cons X rest row ys sample _ ih =>
    rcases c with ⟨⟨⟩ | ⟨⟨⟩, child⟩, h⟩
    · exact ⟨rfl, row, rfl, sample⟩
    · obtain ⟨index, entry⟩ := ih ⟨child, h⟩
      have one : width (.challenge X) = 1 := by simp [width, sample.charged]
      simp only [OracleProtocolSpec.challenge, before, one]
      refine ⟨congrArg (1 + ·) index, ?_⟩
      simp only [Nat.one_add, List.getElem?_cons_succ]
      exact entry

theorem Draws.price_at (draws : Draws p xs) (c : ChallengeNode oracleRoles p) :
    ∃ row, xs[before c]? = some row ∧
      Sample ((challengeSpec oracleRoles p).Range c) row.1 ∧
      price xs c = row.2.price.error := by
  obtain ⟨index, row, found, sample⟩ := draws.sample_at c
  refine ⟨row, found, sample, ?_⟩
  simp only [price, BinaryDraws.prefixPrice, BinaryDraws.charge, List.take_length, index,
    found, Option.map_some, Option.getD_some]

private theorem Draws.cut (draws : Draws p xs) (q : OracleProtocolSpec) :
    PathBudget.Cut p q xs.length := by
  induction draws with
  | binary h => exact PathBudget.binary_cut h q
  | cons sample _ ih => exact PathBudget.cut_receiver sample.charged ih

/-- Sufficient room in the continuation suffices for all paths, including
those through a failing check. The pointwise identity itself needs no fit. -/
theorem Draws.prepend (draws : Draws p xs) (u : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges (p.append fun _ => q)) (ns : List Ledger.Epoch1.Node) :
    (Fits u ns → Fits w (xs.map Prod.snd ++ ns)) ∧
    atNode w (xs.map Prod.snd ++ ns) = errors (p := p) (price xs) (atNode u ns) := by
  constructor
  · intro fit
    refine (PathBudget.fits_iff w _).mpr fun c charged => ?_
    rw [← before_eq w c, List.length_append, List.length_map]
    rcases draws.cut q c with ⟨d, pos, _, _⟩ | ⟨d, pos, carrier, _⟩
    · obtain ⟨row, found, _⟩ := draws.price_at d
      have lt : before d < xs.length := (List.getElem?_eq_some_iff.mp found).choose
      rw [pos]
      exact lt.trans_le (Nat.le_add_right _ _)
    · rw [carrier] at charged
      rw [pos, before_eq u d]
      exact Nat.add_lt_add_left ((PathBudget.fits_iff u ns).mp fit d charged) _
  · funext c
    rcases draws.cut q c with ⟨d, pos, carrier, pay⟩ | ⟨d, pos, carrier, pay⟩
    · obtain ⟨row, found, sample, paid⟩ := draws.price_at d
      have lt : before d < (xs.map Prod.snd).length := by
        rw [List.length_map]
        exact (List.getElem?_eq_some_iff.mp found).choose
      rw [pay (price xs) (atNode u ns), paid]
      have charged : ¬ Subsingleton ((challengeSpec oracleRoles (p.append fun _ => q)).Range c) := by
        rw [carrier]
        exact sample.charged
      simp only [atNode, PathBudget.onDraw, ite_eq_right charged,
        ← before_eq w c, pos, PathBudget.lookup, List.getElem?_append_left lt,
        List.getElem?_map, found, Option.map_some, Option.getD_some]
    · have shift : (xs.map Prod.snd ++ ns)[phasePosition w c]? = ns[phasePosition u d]? := by
        rw [← before_eq w c, pos, before_eq u d,
          List.getElem?_append_right (by rw [List.length_map]; exact Nat.le_add_right _ _),
          List.length_map, Nat.add_sub_cancel_left]
      rw [pay (price xs) (atNode u ns)]
      have same : Subsingleton ((challengeSpec oracleRoles (p.append fun _ => q)).Range c) ↔
          Subsingleton ((challengeSpec oracleRoles q).Range d) := by rw [carrier]
      simp only [atNode, PathBudget.onDraw, PathBudget.lookup, shift]
      by_cases h : Subsingleton ((challengeSpec oracleRoles q).Range d)
      · rw [ite_eq_left (same.mpr h), ite_eq_left h]
      · rw [ite_eq_right (mt same.mp h), ite_eq_right h]

/-- The error function for the two steps of the reader, then the price at
the untouched suffix. The witness for each append can be chosen independently. -/
theorem prepend_memory (u : Choreo.UniformChallenges q)
    (v : Choreo.UniformChallenges ((valueSpec i).append fun _ => q))
    (w : Choreo.UniformChallenges ((readSpec i).append fun _ =>
      (valueSpec i).append fun _ => q)) (ns : List Ledger.Epoch1.Node) :
    let r := replay i a
    let budget := (r.readEvents ++ r.imageEvents ++ r.valueEvents).flatMap Event.nodes ++ ns
    (Fits u ns → Fits w budget) ∧
    atNode w budget = errors (Read.configuredRoundError (plan i) (ram i) (time i))
      (errors (Value.valueEvaluationRoundError (time i) (Read.writerCount (plan i)))
        (atNode u ns)) := by
  intro r budget
  let xs := rows r.readEvents
  let ys := rows r.valueEvents
  have order : budget = xs.map Prod.snd ++ (ys.map Prod.snd ++ ns) := by
    have image : r.imageEvents = [] := image_empty i a
    simp only [budget, xs, ys, image, List.append_nil, List.flatMap_append,
      PublicRows.rows_nodes, List.append_assoc]
  have first := (read_draws i a).prepend v w (ys.map Prod.snd ++ ns)
  have second := (Draws.binary (value_draws i a)).prepend u v ns
  have rd : price (s := readSpec i) xs = Read.configuredRoundError (plan i) (ram i) (time i) := by
    simpa only [List.append_nil] using read_price i a []
  have val : price (s := valueSpec i) ys =
      Value.valueEvaluationRoundError (time i) (Read.writerCount (plan i)) := by
    simpa only [List.append_nil] using value_price i a []
  rw [order]
  refine ⟨fun fit => first.1 (second.1 fit), ?_⟩
  rw [first.2, second.2, rd, val]

end Paths

open CrossingRegistration.ResumeCycles (memoryTail oracles placement)
open private CrossingRegistration.bytecodeMoves CrossingRegistration.finishMoves from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

/-- The unpriced remainder of this cut uses the same reader and original sheets. -/
def afterValue : Moves :=
  (CrossingRegistration.bytecodeMoves (reader i).program i.frame).followedBy
    (CrossingRegistration.finishMoves (oracles := oracles i) (reader i).program (placement i))

/-- On the actual no-reservation reader, the remaining fit obligation begins
at bytecode. The error split holds even before that obligation is discharged. -/
theorem reader_budget (off : s.placement.integer = none) :
    let r := replay i a
    let ns := (r.bytecodeEvents ++ r.reductionEvents ++ r.openingEvents).flatMap Event.nodes
    let budget := (r.readEvents ++ r.imageEvents ++ r.valueEvents).flatMap Event.nodes ++ ns
    PublicRows.later r = (cycleRows (checkedCycleEvents r)).map Prod.snd ++ budget ∧
    (Fits (afterValue i).uniform ns → Fits (memoryTail i).uniform budget) ∧
    atNode (memoryTail i).uniform budget =
      errors (Read.configuredRoundError (plan i) (ram i) (time i))
        (errors (Value.valueEvaluationRoundError (time i) (Read.writerCount (plan i)))
          (atNode (afterValue i).uniform ns)) := by
  intro r ns budget
  constructor
  · simpa only [budget, ns, r, image_empty, List.append_nil, List.flatMap_append,
      PublicRows.rows_nodes, List.append_assoc] using memory_cut i a off
  · let v := (Moves.batch (valueSpec i)).followedBy (afterValue i)
    exact prepend_memory i a (afterValue i).uniform v.uniform (memoryTail i).uniform ns

end BinaryJoltQed.Piop.Composition.Epoch1.MemoryBudget
