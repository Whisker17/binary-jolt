import BinaryJoltQed.Piop.Memory.Read.Proofs.Factors

/-!
# Dependence of the folded port read discrepancy on the verifier draws

Each comparison affects the read shares and its honest target through an interpolation
in the comparison point and a linear combination in the port coefficients. Once the
targets are fixed the discrepancy is linear in the final folds.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open Interactive Matrix BinaryJoltQed.Protocol BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.EvalContext (mleAt)

/-- The discrepancy between the port reads and their target after folding. -/
def foldGap (config : ReadConfig) {oracle : OracleBundle} {plan : PortPlan}
    (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data)
    (p : Fin 6 → F128) (memory : Fin (memoryReads plan) → F128)
    (out : ComparisonOutcome (portComparisons plan)) (d : ProtectionDraw config.logKRam plan) :
    F128 :=
  (∑ k, ∑ j, (∑ i, hooks.readTable (out, d) i data k j) *
    mleAt p (fun bit => portRamVal config hooks bits data k bit j)) -
      portTarget plan (out, d) memory

section Phases

variable {config : ReadConfig} {oracle : OracleBundle} {plan : PortPlan}
  (hooks : PortHooks config oracle plan) (data : oracle.Data) (p : Fin 6 → F128)

/-- Each honest phase interpolates a linear form independently of the register draw. -/
def PhaseForm : ℕ → (shapes : List ComparisonShape) → (PhasesOutcome shapes → F128) → Prop
  | _, [], f => ∀ x y, f x = f y
  | offset, s :: rest, f =>
    (∀ tail, ∃ c : F128, ∃ v : Fin (2 ^ s.pointBits) → Fin s.ports → F128,
      ∀ draw : ComparisonDraw s, f ((draw, hooks.target offset s draw p data), tail) =
        c + mleAt draw.1 (fun i => draw.2 ⬝ᵥ v i)) ∧
    ∀ head, PhaseForm (offset + 1) rest (fun tail => f (head, tail))

/-- The form of the comparison phases when an empty list means no draw at all. -/
def ComparisonForm : (shapes : List ComparisonShape) → (ComparisonOutcome shapes → F128) → Prop
  | [], _ => True
  | s :: rest, f => PhaseForm hooks data p 0 (s :: rest) f

/-- A constant contributes nothing to any phase's linear form. -/
private theorem phase_constant (c : F128) (offset : ℕ) (shapes : List ComparisonShape) :
    PhaseForm hooks data p offset shapes (fun _ => c) := by
  induction shapes generalizing offset with
  | nil => exact fun _ _ => rfl
  | cons s rest ih =>
    refine ⟨fun _ => ⟨c, 0, fun draw => ?_⟩, fun _ => ih _⟩
    simp [mleAt]

/-- Linear combinations preserve the phase form, including on every suffix. -/
private theorem phase_combine (a : F128) (offset : ℕ) (shapes : List ComparisonShape)
    (f g : PhasesOutcome shapes → F128) (hf : PhaseForm hooks data p offset shapes f)
    (hg : PhaseForm hooks data p offset shapes g) :
    PhaseForm hooks data p offset shapes (fun out => a * f out + g out) := by
  induction shapes generalizing offset with
  | nil => exact fun x y => by simp only [hf x y, hg x y]
  | cons s rest ih =>
    refine ⟨fun tail => ?_, fun head => ih _ _ _ (hf.2 head) (hg.2 head)⟩
    obtain ⟨b, v, hv⟩ := hf.1 tail
    obtain ⟨c, w, hw⟩ := hg.1 tail
    refine ⟨a * b + c, fun i => a • v i + w i, fun draw => ?_⟩
    dsimp only
    rw [hv, hw, mul_add, add_add_add_comm]
    simp only [dotProduct_add, dotProduct_smul, smul_eq_mul, mleAt, mul_add,
      Finset.sum_add_distrib, Finset.mul_sum, mul_left_comm]

/-- Each read share uses just the comparison draw at its own position. -/
private theorem phase_read (share : (s : ComparisonShape) → Fin (2 ^ s.pointBits) →
    Fin s.ports → F128) (offset pos : ℕ) (shapes : List ComparisonShape) :
    PhaseForm hooks data p offset shapes (fun out => comparisonRead share shapes out pos) := by
  induction shapes generalizing offset pos with
  | nil => exact fun _ _ => rfl
  | cons s rest ih =>
    cases pos with
    | zero =>
      refine ⟨fun _ => ⟨0, share s, fun _ => (zero_add _).symm⟩, fun head => ?_⟩
      exact phase_constant hooks data p (mleAt head.1.1 (fun i => head.1.2 ⬝ᵥ share s i)) _ _
    | succ pos =>
      refine ⟨fun tail => ⟨comparisonRead share rest tail pos, 0, fun draw => ?_⟩,
        fun _ => ih _ pos⟩
      simp [comparisonRead, mleAt]

/-- One phase target is constant in the other phases and has the specified form in its own. -/
private theorem phase_target (offset pos : ℕ) (shapes : List ComparisonShape) :
    PhaseForm hooks data p offset shapes (fun out => (phasesTargets shapes out).getD pos 0) := by
  induction shapes generalizing offset pos with
  | nil => exact fun _ _ => rfl
  | cons s rest ih =>
    cases pos with
    | zero =>
      refine ⟨fun _ => ⟨0, fun i j => mleAt p (hooks.oldWords offset s data i j),
        fun _ => (zero_add _).symm⟩, fun head => phase_constant hooks data p head.2 _ _⟩
    | succ pos =>
      refine ⟨fun tail => ⟨(phasesTargets rest tail).getD pos 0, 0, fun draw => ?_⟩,
        fun _ => ih _ pos⟩
      simp [phasesTargets, mleAt]

end Phases

section Combinations

variable {X : Type} {P : (X → F128) → Prop}

/-- A property of functions closed under linear combinations. -/
private structure LinearClosure (P : (X → F128) → Prop) : Prop where
  zero : P (fun _ => 0)
  combine : ∀ (a : F128) {f g : X → F128}, P f → P g → P (fun x => a * f x + g x)

/-- A sum of two functions preserves the property. -/
private theorem LinearClosure.add (cl : LinearClosure P) {f g : X → F128} (hf : P f) (hg : P g) :
    P (fun x => f x + g x) := by
  simpa only [one_mul] using cl.combine 1 hf hg

/-- A difference of two functions preserves the property. -/
private theorem LinearClosure.sub (cl : LinearClosure P) {f g : X → F128} (hf : P f) (hg : P g) :
    P (fun x => f x - g x) := by
  simpa only [neg_one_mul, add_comm, sub_eq_add_neg] using cl.combine (-1) hg hf

/-- A fixed scalar multiple preserves the property. -/
private theorem LinearClosure.scale (cl : LinearClosure P) (a : F128) {f : X → F128} (hf : P f) :
    P (fun x => a * f x) := by
  simpa only [add_zero] using cl.combine a hf cl.zero

/-- A fixed factor on the right also preserves the property. -/
private theorem LinearClosure.mul (cl : LinearClosure P) {f : X → F128} (a : F128) (hf : P f) :
    P (fun x => f x * a) := by
  simpa only [mul_comm a] using cl.scale a hf

/-- Finite sums of functions preserve the property. -/
private theorem LinearClosure.sum (cl : LinearClosure P) {ι : Type} [Fintype ι] {f : ι → X → F128}
    (hf : ∀ i, P (f i)) : P (fun x => ∑ i, f i x) := by
  classical
  generalize (Finset.univ : Finset ι) = s
  induction s using Finset.induction_on with
  | empty => simpa using cl.zero
  | @insert i s hi ih =>
    simpa only [Finset.sum_insert hi] using cl.add (hf i) ih

/-- The history pairing and target subtraction preserve both forms of the discrepancy. -/
private theorem gap_closed (cl : LinearClosure P) (config : ReadConfig)
    {oracle : OracleBundle} {plan : PortPlan} (hooks : PortHooks config oracle plan)
    (bits : ReadBits config) (data : oracle.Data) (p : Fin 6 → F128)
    (memory : Fin (memoryReads plan) → F128) (draws : X → PortDraws config.logKRam plan)
    (reads : ∀ i k j, P (fun x => hooks.readTable (draws x) i data k j))
    (targets : P (fun x => portTarget plan (draws x) memory)) :
    P (fun x => foldGap config hooks bits data p memory (draws x).1 (draws x).2) := by
  unfold foldGap
  refine cl.sub ?_ targets
  refine cl.sum (fun k => cl.sum (fun j => cl.mul _ ?_))
  exact cl.sum (fun i => reads i k j)

end Combinations

section Comparison

variable {config : ReadConfig} {oracle : OracleBundle} {plan : PortPlan}
  (hooks : PortHooks config oracle plan) (data : oracle.Data) (p : Fin 6 → F128)

/-- Constants have the comparison form even without comparison draws. -/
private theorem comparison_constant (shapes : List ComparisonShape) (c : F128) :
    ComparisonForm hooks data p shapes (fun _ => c) := by
  cases shapes with
  | nil => trivial
  | cons s rest => exact phase_constant hooks data p c 0 (s :: rest)

/-- The comparison form is closed under linear combinations. -/
private theorem comparison_closure (shapes : List ComparisonShape) :
    LinearClosure (ComparisonForm hooks data p shapes) := by
  refine ⟨comparison_constant hooks data p shapes 0, ?_⟩
  cases shapes with
  | nil => exact fun _ _ _ _ _ => trivial
  | cons s rest => exact fun a f g hf hg => phase_combine hooks data p a 0 (s :: rest) f g hf hg

/-- The target list has one entry per phase independently of the messages. -/
private theorem target_count (shapes : List ComparisonShape) (out : ComparisonOutcome shapes) :
    (comparisonTargets shapes out).length = shapes.length := by
  have count (xs : List ComparisonShape) (result : PhasesOutcome xs) :
      (phasesTargets xs result).length = xs.length := by
    induction xs with
    | nil => rfl
    | cons s rest ih => simp [phasesTargets, ih]
  cases shapes with
  | nil => rfl
  | cons s rest => exact count (s :: rest) out

/-- The folded target is a sum of phase targets and a constant bridge contribution. -/
private theorem target_form (memory : Fin (memoryReads plan) → F128)
    (d : ProtectionDraw config.logKRam plan) :
    ComparisonForm hooks data p (portComparisons plan)
      (fun out => portTarget plan (out, d) memory) := by
  have cl := comparison_closure hooks data p (portComparisons plan)
  simp only [portTarget, target_count]
  refine cl.sum (fun i => cl.scale _ ?_)
  by_cases hi : i.val < (portComparisons plan).length
  · simp only [hi, ite_true]
    generalize portComparisons plan = shapes
    cases shapes with
    | nil => trivial
    | cons s rest => exact phase_target hooks data p 0 i.val (s :: rest)
  · simp only [hi, ite_false]
    exact comparison_constant hooks data p _ _

/-- Fixed folds multiply each comparison read by a scalar, leaving the virtual read constant. -/
private theorem read_form (d : ProtectionDraw config.logKRam plan) (i : Fin (accessorCount plan))
    (k : Fin (2 ^ config.logKRam)) (j : Fin (2 ^ config.logT)) :
    ComparisonForm hooks data p (portComparisons plan)
      (fun out => hooks.readTable (out, d) i data k j) := by
  have cl := comparison_closure hooks data p (portComparisons plan)
  unfold PortHooks.readTable
  dsimp only
  refine cl.add ?_ (comparison_constant hooks data p _ _)
  by_cases hi : ((accessorFamilies plan).get i).comparison.isSome
  · simp only [hi, ite_true]
    refine cl.scale _ ?_
    generalize portComparisons plan = shapes
    cases shapes with
    | nil => trivial
    | cons s rest =>
      exact phase_read hooks data p (fun s x u => hooks.comparedRead i s data x u k j)
        0 (comparisonPosition plan i) (s :: rest)
  · simp only [hi]
    exact cl.zero

end Comparison

/-- The folded discrepancy has the comparison form in every phase. -/
theorem foldGap_form (config : ReadConfig) {oracle : OracleBundle} {plan : PortPlan}
    (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data)
    (p : Fin 6 → F128) (memory : Fin (memoryReads plan) → F128)
    (d : ProtectionDraw config.logKRam plan) :
    ComparisonForm hooks data p (portComparisons plan)
      (fun out => foldGap config hooks bits data p memory out d) :=
  gap_closed (comparison_closure hooks data p _) config hooks bits data p memory
    (fun out => (out, d)) (read_form hooks data p d) (target_form hooks data p memory d)

section Protection

variable {a n : ℕ}

/-- A protection-draw function that only uses the folds, and uses them linearly. -/
private def FoldLinear (f : ((Fin a → F128) × F128 × (Fin n → F128)) → F128) : Prop :=
  ∃ v : Fin n → F128, ∀ q g w, f (q, g, w) = w ⬝ᵥ v

/-- Sums and scalar multiples of dot products remain dot products. -/
private theorem fold_closure : LinearClosure (FoldLinear (a := a) (n := n)) := by
  refine ⟨⟨0, fun q g w => (dotProduct_zero w).symm⟩, ?_⟩
  rintro b f g ⟨v, hv⟩ ⟨u, hu⟩
  exact ⟨b • v + u, fun q c w => by simp only [hv, hu, dotProduct_add, dotProduct_smul, smul_eq_mul]⟩

/-- A single fold coefficient is a dot product, with zero outside the given range. -/
private theorem fold_at (i : ℕ) :
    FoldLinear (a := a) (n := n) (fun d => (List.ofFn d.2.2).getD i 0) := by
  by_cases hi : i < n
  · refine ⟨fun j => if j = ⟨i, hi⟩ then 1 else 0, fun q c w => ?_⟩
    simp [hi, dotProduct, mul_ite]
  · refine ⟨0, fun q c w => ?_⟩
    dsimp only
    rw [List.getD_eq_default _ _ (by simpa using Nat.le_of_not_lt hi), dotProduct_zero]

/-- The discrepancy is linear in the folds and independent of the other protection draws. -/
theorem foldGap_linear (config : ReadConfig) {oracle : OracleBundle}
    {family : PortFamily} {rest : PortPlan} (hooks : PortHooks config oracle (family :: rest))
    (bits : ReadBits config) (data : oracle.Data) (p : Fin 6 → F128)
    (memory : Fin (memoryReads (family :: rest)) → F128)
    (out : ComparisonOutcome (portComparisons (family :: rest))) :
    ∃ v : Fin (foldCount (family :: rest)) → F128,
      ∀ (q : Fin (writerBits (family :: rest) config.logKRam) → F128) (g : F128)
        (w : Fin (foldCount (family :: rest)) → F128),
        foldGap config hooks bits data p memory out (q, g, w) = w ⬝ᵥ v := by
  have cl := fold_closure (a := writerBits (family :: rest) config.logKRam)
    (n := foldCount (family :: rest))
  refine gap_closed cl config hooks bits data p memory (fun d => (out, d)) ?_ ?_
  · intro i k j
    simp only [PortHooks.readTable, protectionFolds]
    refine cl.add ?_ ?_
    · split
      · exact cl.mul _ (fold_at _)
      · exact cl.zero
    · split
      · exact cl.mul _ (fold_at _)
      · exact cl.zero
  · let targets := comparisonTargets (portComparisons (family :: rest)) out
    exact ⟨fun i => if i.val < targets.length then targets.getD i.val 0
      else (List.ofFn memory).getD (i.val - targets.length) 0, fun _ _ _ => rfl⟩

end Protection

end BinaryJoltQed.Piop.Memory.Read
