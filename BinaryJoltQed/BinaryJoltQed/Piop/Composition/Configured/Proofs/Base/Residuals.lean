import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Tail
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Step
import BinaryJoltQed.Piop.Router.Slots.Proofs.Configured

/-!
# Base checks through the shared router draws

The read certificate uses the configured public rows. It keeps the native and port
increments in one equation per word until `baseIdentities_of_residuals` separates them.
The slot and cycle arguments test a single failed equation at fixed oracle data.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.BaseResiduals

open Interactive Interaction Memory Read Reduce.Ports Verifier.Transcript Router
open private checked_value carry_fixed from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Tail
open private port_protection from BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Read
open private projected_read_point from BinaryJoltQed.Piop.Composition.Proofs.Honest.Memory
open private word_bit_slice from BinaryJoltQed.Piop.Composition.Proofs.Honest.ReadInput
open private Read.sound_of_certificates from BinaryJoltQed.Piop.Memory.Read.Proofs.Security

variable {s : Spec.Shape} {B : OracleBundle} {a : Verifier.Admitted}
  {g : PortGeometry} {plan : PortPlan} {v : Reduce.Cycles.TableView a B}

/-- The four checks at the bit and cycle points of `readSource`. The bytecode batch
uses the same six low slots as the read batch. -/
def AtPoint (n : Bytecode.NativeConfiguration a) (h : PortHooks (readConfig n) B plan)
    (b : BitTable a) (d : B.Data) (p : Fin 6 → F128) (y : Fin (readConfig n).logT → F128) : Prop :=
  Bytecode.configuredHaltCheck a n = true ∧ Bytecode.entryResidualAt a b p = 0 ∧
    ConfiguredProtectionVanishesAfter (readConfig n) h b d p y ∧
    ConfiguredOutputsVanishAfter (readConfig n) h b d p

/-- `LastReports` supplies the bytecode input. The configured identity keeps the
entry equation alongside the public halt check.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt` -/
theorem bytecode {n : Bytecode.NativeConfiguration a} {o : Bytecode.Occupancy}
    {x : Bytecode.ConfiguredInput a n o} {b : BitTable a}
    (bc : (x,b) ∈ Bytecode.configuredInputLanguage a n o) :
    Bytecode.configuredHaltCheck a n = true ∧
      Bytecode.entryResidualAt a b (x.base.points.x ∘ Slots.bitSlot) = 0 := by
  have entry := ((Bytecode.configured_identity_iff_openings a n o x b bc.1).mp bc.2.1).2
  rw [word_bit_slice] at entry
  exact ⟨bc.1, entry⟩

/-- `full_read` supplies the full input and `bytecode` supplies the two bytecode checks.
`readSource` fixes the cycle and bit points before either batch starts. -/
theorem of_claims (n : Bytecode.NativeConfiguration a) (h : PortHooks (readConfig n) B plan)
    (b : B.Data → BitTable a) (d : B.Data) (r : RouterClaims a g)
    {target : Fin (memoryReads plan) → F128}
    (input : ConfiguredInputHolds (readConfig n) b h (readSource n r).toInput target d)
    (bc : Bytecode.configuredHaltCheck a n = true ∧
      Bytecode.entryResidualAt a (b d) (r.slot ∘ Slots.bitSlot) = 0) :
    AtPoint n h (b d) d (r.slot ∘ Slots.bitSlot) r.cycle :=
  ⟨bc.1, bc.2, ((configuredInputHolds_iff_carried (readConfig n) B b plan h
    (readSource n r).toInput target d).mp input).2⟩

/-- The read certificate carries a fixed fact from `checked_value` and recovers every
input equation. Base step 3 supplies disjointness for occupied plans, including writers.
`ram_size`, `NativeRows` and `header_ports` supply the dimensions and plan for `read_charge`.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
theorem full_read (c : ReadConfig) (b : B.Data → ReadBits c) (h : PortHooks c B plan)
    (d : B.Data) (r : ReadSources c) (P : Prop)
    (ha : c.logKRam = s.logKRam.toNat) (ht : c.logT = s.logT)
    (hp : plan = memoryPlan (headerPorts s))
    (disjoint : plan ≠ [] → PortReadsDisjoint c h (b d) d)
    (rest : ConfiguredOutput c plan → Batches B)
    (tail : ∀ y, let u := ConfiguredOutput.native plan y
      let z := MemoryClaims.portReport (config := c) plan y
      u.p = r.toInput.p → u.γp = protectionCoefficient plan z.draws.2 →
      (rest y).Proves s d (ProjectedOutput c b h u z d ∧ P)) :
    (Batches.applyBatch (configuredProtocol c B b plan h)
      (projectConfiguredInput plan id (fun _ _ => 0) r)
      (PhaseMap.hosted .memoryRead
        (if (portComparisons plan).isEmpty then 3 else 4 + (portComparisons plan).length))
      rest).Proves s d (ConfiguredInputHolds c b h r.toInput 0 d ∧ P) := by
  let input := projectConfiguredInput plan id (fun _ _ => 0) r
  have cert := fun x data => configured_certificate c B b data (fun _ => P) plan h x
    (carry_fixed P)
  have sound : (Choreo.oracleVerifier (configuredProtocol c B b plan h)).rbrSoundnessUsing
      {x | x ∈ configuredInputLanguage c B b plan h ∧ P}
      {y | y ∈ configuredOutputLanguage c B b plan h ∧ P}
      ⟨Choreo.uniformDraw (configuredProtocolSpec plan c.logKRam c.logT)⟩
      (configuredRoundError plan c.logKRam c.logT) := Read.sound_of_certificates cert
  refine (Batches.proves_apply (x := input) (rest := rest) sound
    (fun i => (congrFun (read_charge s _ _ _ ha ht hp) i).le) ?_).mono (by cases plan <;> exact id)
  intro tr
  let y := ((configuredProtocol c B b plan h input).eval d tr).2
  change (rest y.1).Proves s y.2 ((y.1,y.2) ∈ configuredOutputLanguage c B b plan h ∧ P)
  have same : y.2 = d := (cert input d).stable tr
  rw [same]
  have point := projected_read_point (bundle := B) c b d plan h r tr
  cases plan with
  | nil => exact (tail _ point rfl).mono fun ok => ⟨ok.1.values, ok.2⟩
  | cons f fs =>
    refine (tail _ point (port_protection c b d (f :: fs) h (r.toInput, 0) tr)).mono ?_
    rintro ⟨⟨values, protection, targets, endpoints⟩, extra⟩
    exact ⟨⟨disjoint (by simp), values, protection, targets, endpoints⟩, extra⟩

/-- Apply the two memory batches to the reports from `empty_bytecode_suffix` or
`live_bytecode_suffix`. As in `empty_memory` and `LivePlan.prove_tail`, `native_sheet`
gives the trace, the router gives the advice and cell flags, and `final_geometry`,
`ram_size` and `header_ports` give the sizes. Base step 3 proves disjointness. -/
theorem checked (n : Bytecode.NativeConfiguration a) (p : PortPlacement g v)
    (b : B.Data → BitTable a) (r : RouterClaims a g) (o : Bytecode.Occupancy)
    (d : B.Data) (rest : MemoryClaims n p → Batches B)
    (rows : (fun j => Reduce.Cycles.sheetZero (v.traceRow d j)) = fieldTable (b d))
    (missing : o.advice = false → r.advice = 0) (occupied : r.cells.isSome = o.straddle)
    (ht : a.logT = s.logT) (ha : (readConfig n).logKRam = s.logKRam.toNat)
    (geo : g = headerPorts s)
    (disjoint : memoryPlan g ≠ [] → PortReadsDisjoint (readConfig n) (readHooks n p) (b d) d)
    (tail : ∀ m : MemoryClaims n p, m.router = r →
      (rest m).Proves s d (LastReports o m d (b d))) :
    (memory n p b r rest).Proves s d
      (AtPoint n (readHooks n p) (b d) d (r.slot ∘ Slots.bitSlot) r.cycle) := by
  let P := Bytecode.configuredHaltCheck a n = true ∧
    Bytecode.entryResidualAt a (b d) (r.slot ∘ Slots.bitSlot) = 0
  have keep (m : MemoryClaims n p) (eq : m.router = r) :
      (rest m).Proves s d (LastReports o m d (b d) ∧ P) := by
    subst r
    exact (tail m rfl).mono fun reports =>
      ⟨reports, bytecode (n := n) (o := o) (x := m.bytecode o) (b := b d) reports.1⟩
  refine (full_read (readConfig n) b (readHooks n p) d (readSource n r) P ha ht
    (congrArg memoryPlan geo) disjoint
    (fun y => Batches.applyBatch (Value.recordProtocol _ (valueView n p r))
      (ConfiguredOutput.native (memoryPlan g) y)
      (PhaseMap.hosted .memoryValue 2) fun out => rest ⟨r,y,out.2⟩) ?_).mono
    (fun ok => of_claims n (readHooks n p) b d r (target := 0) ok.1 ok.2)
  intro y u z point protection
  exact (checked_value n p b r o d P rest rows rows missing occupied keep ht y point
    protection).mono fun ok => ⟨ok.1, ok.2.1.2.2⟩

open MvPolynomial Protocol
open private Read.prefix_full Read.scale_mle Read.twoPart_add_scaled from
  BinaryJoltQed.Piop.Memory.Read.Proofs.Meaning
open private Slots.eval_restrictSlots Slots.bitSlot_injective from
  BinaryJoltQed.Piop.Router.Slots.Proofs.Residuals
open private Slots.eval_word_residual from BinaryJoltQed.Piop.Router.Slots.Proofs.Configured
open private Slots.mleAt_eq_eval from BinaryJoltQed.Piop.Router.Slots.Proofs.Relation
open private renamed_degree from BinaryJoltQed.Piop.Reduce.Ports.Proofs.ZicclsmDecode

variable (n : Bytecode.NativeConfiguration a) (h : PortHooks (readConfig n) B plan)
  (b : BitTable a) (d : B.Data)

/-- These are the four residual premises of `baseIdentities_of_residuals` before
the router fixes any coordinates. -/
def Initial : Prop :=
  Bytecode.configuredHaltCheck a n = true ∧
  (∀ i : Fin (2 ^ 6), Bytecode.entryResidualAt a b (Protocol.bits i) = 0) ∧
  ConfiguredProtectionVanishesAfter (readConfig n) h b d
    (Fin.elim0 : Fin 0 → F128) (Fin.elim0 : Fin 0 → F128) ∧
  ConfiguredOutputsVanishAfter (readConfig n) h b d (Fin.elim0 : Fin 0 → F128)

/-- Iterate the one-coordinate implications of the read carry lemmas from the
empty prefix in `Initial` to any prefix within their bound. -/
private theorem extend {m : ℕ} (P : ∀ {k : ℕ}, (Fin k → F128) → Prop)
    (start : P (Fin.elim0 : Fin 0 → F128))
    (step : ∀ k (x : Fin k → F128), k < m → P x → ∀ r, P (Fin.snoc x r))
    {k : ℕ} (x : Fin k → F128) (le : k ≤ m) : P x := by
  induction k with
  | zero => rwa [show x = Fin.elim0 from Subsingleton.elim _ _]
  | succ k ih =>
    have next := step k (Fin.init x) le (ih _ (Nat.le_of_succ_le le)) (x (Fin.last k))
    rwa [Fin.snoc_init_self] at next

/-- The empty prefixes are equivalent to checking every bit and cycle point. The
reverse implication uses all points, including the Boolean completions. -/
theorem initial_iff : Initial n h b d ↔ ∀ p y, AtPoint n h b d p y := by
  constructor
  · rintro ⟨halt, entry, protect, outputs⟩ p y
    refine ⟨halt, ?_, ?_, ?_⟩
    · simp only [Bytecode.entryResidualAt, Protocol.eq_bits, ite_mul, one_mul, zero_mul,
        Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte] at entry
      simp only [Bytecode.entryResidualAt, entry, mul_zero, Finset.sum_const_zero]
    · have bits := extend (m := 6)
        (fun x => ConfiguredProtectionVanishesAfter (readConfig n) h b d x
          (Fin.elim0 : Fin 0 → F128)) protect
        (fun k x lt => (configuredProtection_carries_at_bit _ B plan h b d k 0 x
          Fin.elim0 lt (Nat.zero_le _)).1) p le_rfl
      exact extend (m := a.logT) (fun z =>
        ConfiguredProtectionVanishesAfter (readConfig n) h b d p z) bits
        (fun k z lt => (configuredProtection_carries_at_cycle _ B plan h b d 6 k p z
          le_rfl lt).1) y le_rfl
    · exact extend (m := 6) (fun x => ConfiguredOutputsVanishAfter (readConfig n) h b d x)
        outputs (fun k x lt => (configuredOutputs_carry_at_bit _ B plan h b d k x lt).1)
        p le_rfl
  · intro all
    simp only [AtPoint, ConfiguredProtectionVanishesAfter, ConfiguredOutputsVanishAfter,
      Read.prefix_full, forall_const] at all
    exact ⟨(all 0 0).1, fun i => (all (Protocol.bits i) 0).2.1,
      fun k i j => (all _ _).2.2.1 k, fun k i => (all _ 0).2.2.2 k⟩

/-- Entry and each output are word tables. Their extensions use only the first six
slots and have degree zero in every cycle coordinate, even on a writer plan. -/
theorem bit_polynomial {t : ℕ} (f : Fin (2 ^ 6) → F128) :
    ∃ q : MvPolynomial (Fin 17 ⊕ Fin t) F128,
      (∀ i, q.degreeOf i ≤ Sum.elim (fun _ => 1) (fun _ => 0) i) ∧
      ∀ x y, eval (Sum.elim x y) q = EvalContext.mleAt (x ∘ Slots.bitSlot) f := by
  let ix : Fin 6 → Fin 17 ⊕ Fin t := Sum.inl ∘ Slots.bitSlot
  refine ⟨rename ix (MLE fun i => f (finFunctionFinEquiv i)),
    renamed_degree (Sum.inl_injective.comp Slots.bitSlot_injective) _ _ (MLE_degreeOf _), ?_⟩
  intro x y
  rw [eval_rename, ← Slots.mleAt_eq_eval]
  simp only [Equiv.apply_symm_apply]
  rfl

/-- For each address, the native increment and the masked writer sum form one
multilinear table. Slot restriction leaves exactly its cycle extension.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::port_output` -/
theorem protection_polynomial (k : Fin (2 ^ (readConfig n).logKRam)) :
    ∃ q : MvPolynomial (Fin 17 ⊕ Fin a.logT) F128, (∀ i, q.degreeOf i ≤ 1) ∧
      ∀ x y, eval (Sum.elim x y) q =
        combinedProtectionResidual (readConfig n) h b d (x ∘ Slots.bitSlot) y k := by
  let f : Fin (2 ^ 6) → Fin (2 ^ a.logT) → F128 := fun i j =>
    protectedResidual (readConfig n) b i j +
      Tables.protectedMask (readConfig n).protectedWords k * portWrites (readConfig n) h d k i j
  refine ⟨Slots.tableResidual Slots.bitSlot f, ?_, ?_⟩
  · intro i
    unfold Slots.tableResidual
    apply (degreeOf_sum_le _ _ _).trans
    refine Finset.sup_le fun u _ => (degreeOf_sum_le _ _ _).trans ?_
    refine Finset.sup_le fun w _ => (degreeOf_mul_le _ _ _).trans ?_
    have left := renamed_degree (Sum.inl_injective.comp Slots.bitSlot_injective)
      (eqPolynomial (Protocol.bits u : Fin 6 → F128))
      (Sum.elim (fun _ => 1) (fun _ : Fin a.logT => 0)) (eqPolynomial_degreeOf _) i
    have right := renamed_degree Sum.inr_injective
      (eqPolynomial (Protocol.bits w : Fin a.logT → F128))
      (Sum.elim (fun _ : Fin 17 => 0) (fun _ => 1)) (eqPolynomial_degreeOf _) i
    exact (Nat.add_le_add ((degreeOf_C_mul_le _ _ _).trans left) right).trans
      (by cases i <;> exact le_rfl)
  · intro x y
    rw [← Slots.eval_restrictSlots, Slots.eval_word_residual]
    exact (Read.twoPart_add_scaled _ _ _ _ _).symm

/-- At fixed data, a failed check determines one multilinear polynomial before the
slot draw. Its evaluation vanishes whenever `checked` proves the four sampled checks.
A failed public halt check uses the constant one. -/
theorem test :
    ∃ q : MvPolynomial (Fin 17 ⊕ Fin a.logT) F128, (∀ i, q.degreeOf i ≤ 1) ∧
      (q = 0 ↔ Initial n h b d) ∧
      ∀ x y, AtPoint n h b d (x ∘ Slots.bitSlot) y → eval (Sum.elim x y) q = 0 := by
  by_cases valid : Initial n h b d
  · exact ⟨0, fun _ => by simp, iff_of_true rfl valid, fun _ _ _ => map_zero _⟩
  have bad := mt (initial_iff n h b d).mpr valid
  push Not at bad
  obtain ⟨p, y, bad⟩ := bad
  let x := Function.extend Slots.bitSlot p (fun _ => 0)
  have proj : x ∘ Slots.bitSlot = p :=
    funext (Slots.bitSlot_injective.extend_apply p (fun _ => 0))
  simp only [AtPoint, ConfiguredProtectionVanishesAfter, ConfiguredOutputsVanishAfter,
    Read.prefix_full, forall_const] at bad ⊢
  have word (f : Fin (2 ^ 6) → F128) (ne : EvalContext.mleAt p f ≠ 0) :
      ∃ q : MvPolynomial (Fin 17 ⊕ Fin a.logT) F128, (∀ i, q.degreeOf i ≤ 1) ∧
        (q = 0 ↔ Initial n h b d) ∧
        ∀ u v, eval (Sum.elim u v) q = EvalContext.mleAt (u ∘ Slots.bitSlot) f := by
    obtain ⟨q, deg, value⟩ := bit_polynomial (t := a.logT) f
    refine ⟨q, fun i => (deg i).trans (by cases i <;> simp), iff_of_false ?_ valid, value⟩
    intro zero
    exact ne (by rw [← proj, ← value x y, zero, map_zero])
  rcases not_and_or.mp bad with halt | bad
  · exact ⟨1, fun _ => by simp, iff_of_false one_ne_zero valid,
      fun _ _ ok => (halt ok.1).elim⟩
  rcases not_and_or.mp bad with entry | bad
  · obtain ⟨q, deg, zero, value⟩ := word (fun i =>
      Tables.pc a.widths (fieldTable b) a.pub i ⟨0, Nat.two_pow_pos _⟩ -
        Tables.wordBit a.pub.entry i) entry
    exact ⟨q, deg, zero, fun u v ok => (value u v).trans ok.2.1⟩
  rcases not_and_or.mp bad with protect | outputs
  · obtain ⟨k, ne⟩ := not_forall.mp protect
    obtain ⟨q, deg, value⟩ := protection_polynomial n h b d k
    refine ⟨q, deg, iff_of_false ?_ valid, fun u v ok => (value u v).trans (ok.2.2.1 k)⟩
    intro zero
    exact ne (by rw [← proj, ← value x y, zero, map_zero])
  · obtain ⟨k, ne⟩ := not_forall.mp outputs
    simp only [portOutputResidual, Read.scale_mle] at ne ⊢
    obtain ⟨q, deg, zero, value⟩ := word _ ne
    exact ⟨q, deg, zero, fun u v ok => (value u v).trans (ok.2.2.2 k)⟩

open LinkProof Integer.Bridge
open private LinkProof.attach from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Pipeline

variable (trace : B.Data → BitTable a) (ht : a.logT = s.logT) (hg : g = headerPorts s)

include ht hg in
/-- Fix the slots and test the remaining polynomial through the cycle batch.
`test` gives the degree and evaluation law, and `checked` gives the tail at each
actual opening. The contract comes from `withoutGather_stage` or `gatherHost_stage`.
`NativeRows` and `header_ports` align the prices. The link variables cost zero. -/
theorem cycles (batch : Cycles.NativeConfiguration a ⟨B,trace⟩ Unit (linkPhase g))
    (contract : batch.OutputContract) (x : Fin 17 → F128)
    (q : MvPolynomial (Fin 17 ⊕ Fin a.logT) F128)
    (deg : ∀ j, q.degreeOf (.inr j) ≤ 2)
    (value : ∀ y, AtPoint n h (trace d) d (x ∘ Slots.bitSlot) y →
      eval (Sum.elim x y) q = 0)
    (rest : batch.batch.Out → Batches B)
    (tail : ∀ l y o, (rest (batch.batch.output l y o)).Proves s d
      (AtPoint n h (trace d) d (x ∘ Slots.bitSlot) y)) :
    (cycleRun trace (g := g) batch rest).Proves s d (Slots.restrictSlots q x = 0) := by
  obtain ⟨r, degree, budget, zero, evaluate⟩ := LinkProof.attach
    (n := Cycles.linkDrawCount (linkPhase g)) (Slots.restrictSlots q x)
    (fun j => (Cycles.Residual.degree_restrict q x j).trans (deg j))
  refine (cycle_restrict batch contract ht hg d r degree (budget.trans_le (Nat.zero_le _))
    rest ?_).mono zero
  intro l y o
  refine (tail l y o).mono fun ok => ?_
  rw [evaluate, Slots.eval_restrictSlots]
  exact value y ok

include ht hg in
/-- For native slots, `withoutGather_stage` supplies the contracts, `NativeRows`
and `header_ports` fix the dimensions, and `checked` uses the reports from
`empty_bytecode_suffix` at each output of `withoutGather`. -/
theorem native (routing : Slots.NativeRouting ⟨a.logT⟩ B) (input : Slots.Input ⟨a.logT⟩)
    (batch : Slots.Output ⟨a.logT⟩ →
      Cycles.NativeConfiguration a ⟨B,trace⟩ Unit (linkPhase g))
    (contract : ∀ u, (batch u).OutputContract)
    (rest : ∀ u, (batch u).batch.Out → Batches B)
    (tail : ∀ u, u.input = input → ∀ l y o,
      (rest u ((batch u).batch.output l y o)).Proves s d
        (AtPoint n h (trace d) d (u.claims.slotPoint ∘ Slots.bitSlot) y)) :
    (Batches.applyBatch (Slots.configuredProtocol _ routing [] Hosted.noMembers) input
      (PhaseMap.hosted .routerSlots 2) fun u =>
        cycleRun trace (g := g) (batch u) (rest u)).Proves s d (Initial n h (trace d) d) := by
  obtain ⟨q, deg, zero, value⟩ := test n h (trace d) d
  refine (native_restrict routing input d q (fun j => (deg (.inl j)).trans one_le_two)
    (fun u => cycleRun trace (g := g) (batch u) (rest u)) ?_).mono zero.mp
  intro u eq
  exact cycles n h d trace ht hg (batch u) (contract u) u.claims.slotPoint q
    (fun j => (deg (.inr j)).trans one_le_two) (value _) (rest u) (tail u eq)

include ht hg in
/-- For the gather prefix, `gatherHost_stage` supplies the contracts. The matched
native rows and `LivePlan.geometry_eq` with `header_ports` give the sizes. Base step 2
passes `checked` through record preparation at the point of `SlotRecord.projectInput`. -/
theorem gather (view : BridgeView B) (routing : Slots.NativeRouting ⟨view.logT⟩ B)
    (cov : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount)
    (input : Slots.Input ⟨view.logT⟩)
    (batch : SlotRecord view → Cycles.NativeConfiguration a ⟨B,trace⟩ Unit (linkPhase g))
    (contract : ∀ u, (batch u).OutputContract)
    (rest : ∀ u, (batch u).batch.Out → Batches B)
    (tail : ∀ u, u.input = input → ∀ l y o,
      (rest u ((batch u).batch.output l y o)).Proves s d
        (AtPoint n h (trace d) d (u.result.1 ∘ Slots.bitSlot) y)) :
    (Batches.applyBatch (slotsWithGather view routing cov) input
      (PhaseMap.hosted .routerSlots 2) fun u =>
        cycleRun trace (g := g) (batch u) (rest u)).Proves s d (Initial n h (trace d) d) := by
  obtain ⟨q, deg, zero, value⟩ := test n h (trace d) d
  refine (gather_restrict d view routing cov input q (fun j => (deg (.inl j)).trans one_le_two)
    (fun u => cycleRun trace (g := g) (batch u) (rest u)) ?_).mono zero.mp
  intro u eq
  exact cycles n h d trace ht hg (batch u) (contract u) u.result.1 q
    (fun j => (deg (.inr j)).trans one_le_two) (value _) (rest u) (tail u eq)

end BinaryJoltQed.Piop.Composition.Configured.BaseResiduals
