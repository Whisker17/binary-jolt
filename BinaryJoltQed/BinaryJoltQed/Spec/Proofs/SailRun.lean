import BinaryJoltQed.Spec.Proofs.Execution
import BinaryJoltQed.Spec.Proofs.Relation
import BinaryJoltQed.Spec.Proofs.InitialState
import BinaryJoltQed.Run.Sail.Lift

/-!
# Corresponding prefixes of a Sail run and a machine run

Each public execution gives a machine run, and the machine's fetch and retirement witnesses
recover the public steps.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Spec

open Rv64i Run Protocol Machine.Run

variable {shape : Shape} {inst : Instance shape} {n : ℕ} {states : Fin (n + 1) → SailState}

/-- The successful loop agrees with every observed prefix, including the final state. -/
theorem sailPrefix (start : states 0 = sailInit inst)
    (steps : ∀ j : Fin n, try_step 0 false (states j.castSucc) = .ok false (states j.succ))
    (j : Fin (n + 1)) :
    WholeRun.sailRun j.val (sailInit inst) = .ok () (states j) := by
  induction j using Fin.induction with
  | zero => rw [start]; rfl
  | succ j ih => exact Run.Sail.sailRun_snoc _ _ _ _ _ ih (steps j)

/-- Protected interval membership is equivalent to the machine's word mask. -/
private theorem keepsIff (inst : Instance shape) (s t : SailState) :
    KeepsProtected inst.base s t ↔ SailKeepsWords (ramWindow shape.configuration inst.base)
      (ProtectedWord inst.base.protectedWords) s t := by
  obtain ⟨bound, mask⟩ := protectionFacts inst
  constructor
  · intro h k hk
    obtain ⟨r, hr, lo, hi⟩ := (mask k).mp hk
    exact h r hr _ lo hi
  · intro h r hr k lo hi
    exact h ⟨k, hi.trans_le (bound r hr)⟩ ((mask _).mpr ⟨r, hr, lo, hi⟩)

/-- Every byte the source decoder uses belongs to a protected word. -/
private theorem codeAfterStep {s t : SailState} (intact : CodeIntact inst.source (ramImage inst.base) s)
    (keep : KeepsProtected inst.base s t) : CodeIntact inst.source (ramImage inst.base) t := by
  intro pc i hi b hb v hv
  have old := intact pc i hi b hb v hv
  obtain ⟨k, row, hpc, _, stored⟩ := (sourceCoverage inst).1 pc i hi
  let a := pc.toNat + b
  let low := inst.base.lowestAddress.toNat
  have inside : low ≤ a ∧ (a - low) / 8 < 2 ^ inst.base.logKRam := by
    by_contra outside
    have absent : ramImage inst.base a = none := by
      unfold ramImage
      apply dite_eq_right
      exact outside
    have impossible : none = some v := absent.symm.trans hv
    contradiction
  let word : Fin (2 ^ inst.base.logKRam) := ⟨_, inside.2⟩
  have hw : wordHolds inst.base.lowestAddress.toBitVec word.val ((inst.base.pub.pc k).toNat + b) := by
    rw [hpc]
    change low + 8 * ((a - low) / 8) ≤ a ∧ a < low + 8 * ((a - low) / 8) + 8
    omega
  have mask := publicCodeProtected inst k b word stored.valid hb hw
  have eq := (keepsIff inst s t).mp keep word mask ((a - low) % 8) (by omega)
  have address : low + 8 * word.val + (a - low) % 8 = a := by dsimp [word]; omega
  change t.mem.get? (low + 8 * word.val + _) = s.mem.get? (low + 8 * word.val + _) at eq
  rw [address] at eq
  exact eq.trans old

/-- A represented register read agrees with the totalized public accessor. -/
theorem registerValue {K : ℕ} {σ : State K} {s : SailState} {w : Window K}
    {prog : Program} {image : ℕ → Option (BitVec 8)}
    (rep : Represents prog image w σ s) (r : Reg) : sailRegister s r = σ.read r := by
  by_cases h : r = 0
  · simp [h, sailRegister]
  · simp only [sailRegister, ite_eq_right h, rep.read]

/-- A checked public access can execute and supplies the machine's register-read witness. -/
private theorem checkedAccess {s : SailState} {σ : State (2 ^ inst.base.logKRam)}
    (rep : Represents inst.source (ramImage inst.base) (ramWindow shape.configuration inst.base) σ s)
    (hw : WithinWindow inst s) (i : Instr) (hf : inst.source σ.pc = some i) :
    let w := ramWindow shape.configuration inst.base
    AccessInWindow w s i ∧ ∃ τ, exec w i σ = some τ := by
  have fetch : fetchedInstruction inst.source s = some i := by
    simp only [fetchedInstruction, sailPc, rep.pc, Option.bind_some, hf]
  cases i <;> try exact ⟨trivial, _, rfl⟩
  all_goals
    have access := hw _ _ fetch rfl
    simp only [registerValue rep] at access
    obtain ⟨⟨idx, off⟩, hl⟩ := Option.isSome_iff_exists.mp access
    refine ⟨⟨_, rep.read _, by rw [hl]; rfl⟩, ?_⟩
    simp only [exec, hl, Option.bind_eq_bind, Option.bind_some]
    first | exact ⟨_, rfl⟩ | split <;> exact ⟨_, rfl⟩

/-- Every observed program counter, including the halt, is a listed PC. -/
private theorem listedPc (h : AdmissibleRun inst n states) (j : Fin (n + 1)) :
    ∃ pc i, sailPc (states j) = some pc ∧ inst.source pc = some i := by
  induction j using Fin.lastCases with
  | last =>
    obtain ⟨pc, hp, _, hi⟩ := h.halts
    exact ⟨pc, _, hp, hi⟩
  | cast k =>
    obtain ⟨pc, i, hp, _, hi, _⟩ := (h.fetches k)
    exact ⟨pc, i, hp, hi⟩

/-- Induct along the Sail sequence, checking successor alignment after simulation. -/
theorem machinePrefix (h : AdmissibleRun inst n states) (j : Fin (n + 1)) :
    let w := ramWindow shape.configuration inst.base
    ∃ σ, run inst.source w j.val (initialState inst.base.pub) = some σ ∧
      Represents inst.source (ramImage inst.base) w σ (states j) := by
  induction j using Fin.induction with
  | zero => rw [h.initial]; exact ⟨_, rfl, initialRepresentation inst⟩
  | succ k ih =>
    obtain ⟨σ, prefixRun, rep⟩ := ih
    obtain ⟨pc, i, hp, align, hi, ne, nh, _⟩ := h.fetches k
    have pcEq : σ.pc = pc := Option.some.inj (rep.pc.symm.trans hp)
    subst pc
    obtain ⟨_, τ, he⟩ := checkedAccess rep (h.withinWindow k) i hi
    obtain ⟨_, _, _, _, _, _, _, _, _, hd, _⟩ := rep.code _ _ hi
    have next := observedSuccessor rep i hi ⟨ne, nh⟩ he align (evenOffset_of_sourceDecodes hd)
      (h.retires k).2.2 (codeAfterStep rep.intact (h.keepsProtected k))
    obtain ⟨target, nextInstr, ht, listed⟩ := listedPc h k.succ
    have targetEq : τ.pc = target := Option.some.inj (next.pc.symm.trans ht)
    subst target
    have stepOk := (step_eq_some_iff inst.source (ramWindow shape.configuration inst.base) σ τ).mpr
      ⟨align, i, hi, he, (sourceAligned inst _ _ listed).1, Option.isSome_iff_exists.mpr ⟨_, listed⟩⟩
    refine ⟨τ, ?_, next⟩
    rw [Fin.val_castSucc] at prefixRun
    rw [Fin.val_succ, run_add_cycles, prefixRun, Option.bind_eq_bind, Option.bind_some, run,
      stepOk, Option.bind_eq_bind, Option.bind_some, run]

/-- On a represented state the prelude reads privilege and changes only the counter flag. -/
private theorem retireForward {s t : SailState} (inv : Step.StepInvariant s)
    (h : Retires s t) : SailRetires s t := by
  obtain ⟨active, ⟨prepared, bits, retired, hp, hr⟩, hs⟩ := h
  obtain ⟨inc, hinc⟩ := WholeRun.exists_should_inc s inv
  simp only [prepareRetirement, bind, EStateM.bind, readReg_eq_of_get? _ s _ inv.machine, hinc,
    Step.writeReg_run] at hp
  cases hp
  exact ⟨hs, _, inc, bits, retired, inv.machine, active, hinc, hr⟩

/-- The explicit Sail counter flag and retired instruction witness public retirement. -/
private theorem retireBackward {s t : SailState} (h : SailRetires s t) : Retires s t := by
  obtain ⟨hs, priv, inc, bits, retired, hp, active, hinc, hr⟩ := h
  refine ⟨active, ⟨_, bits, retired, ?_, hr⟩, hs⟩
  simp only [prepareRetirement, bind, EStateM.bind, readReg_eq_of_get? _ s _ hp, hinc, Step.writeReg_run]

/-- A successful register read also fixes the public access, including register zero. -/
private theorem accessBackward {s : SailState} {i : Instr}
    (hf : fetchedInstruction inst.source s = some i)
    (hw : AccessInWindow (ramWindow shape.configuration inst.base) s i) :
    WithinWindow inst s := by
  intro instr a hi ha
  obtain rfl := Option.some.inj (hi.symm.trans hf)
  cases instr <;> simp only [accessOf, reduceCtorEq, Option.some.injEq] at ha
  all_goals
    subst a
    obtain ⟨v, hv, ok⟩ := hw
    have read {r : Reg} (h : rX_bits (.Regidx r) s = .ok v s) : sailRegister s r = v := by
      by_cases hr : r = 0
      · subst r
        rw [rX_bits_regidx_zero] at h
        cases h; rfl
      · simp only [sailRegister, ite_eq_right hr, h]
    simpa only [read hv] using ok

/-- The final PC of the loop is the last observed PC of any successful sequence. -/
theorem loopFinal (start : states 0 = sailInit inst)
    (steps : ∀ j : Fin n, try_step 0 false (states j.castSucc) = .ok false (states j.succ))
    {pc : Word} (hp : sailPc (states (Fin.last n)) = some pc) :
    haltPc inst n = UInt64.ofBitVec pc := by
  have last := sailPrefix start steps (Fin.last n)
  rw [Fin.val_last] at last
  simp only [haltPc, runState, last, Option.bind_some, hp, Option.getD_some]

/-- The public fetch restrictions follow from the checked source lowering. -/
theorem supportedInstruction {pc : Word} {i : Instr} (hi : inst.source pc = some i)
    (hm : i.inM = true) : shape.configuration.m = true := by
  obtain ⟨_, _, _, hl, _⟩ := inst.sourceProgram.lowers pc i hi
  by_contra h
  simp [Rv64i.Configured.lower, hm, h] at hl

/-- Read each machine premise from the corresponding public step or last state. -/
theorem machineOfPublic (h : AdmissibleRun inst n states) (final : haltPc inst n = inst.finalPc) :
    AdmissibleSailRun inst.source (ramImage inst.base) (ramWindow shape.configuration inst.base)
      inst.base.pub inst.statement.panic (ProtectedWord inst.base.protectedWords) n states := by
  refine ⟨h.initial.symm ▸ initialRepresentation inst, ?_, ?_, ?_, ?_, h.outputs⟩
  · intro k
    obtain ⟨_, _, rep⟩ := machinePrefix h k.castSucc
    exact retireForward rep.inv (h.retires k)
  · intro k
    obtain ⟨σ, _, rep⟩ := machinePrefix h k.castSucc
    obtain ⟨pc, i, hp, align, hi, ne, nh, _⟩ := (h.fetches k)
    have eq : σ.pc = pc := Option.some.inj (rep.pc.symm.trans hp)
    subst pc
    exact ⟨_, i, hp, align, hi, ne, nh, (checkedAccess rep (h.withinWindow k) i hi).1⟩
  · exact fun k => (keepsIff inst _ _).mp (h.keepsProtected k)
  · obtain ⟨pc, hp, aligned, hi⟩ := h.halts
    have eq := loopFinal h.initial (fun k => (h.retires k).2.2) hp
    have same : inst.base.pub.final = pc :=
      congrArg UInt64.toBitVec ((baseFields inst).2.1.trans (final.symm.trans eq))
    rw [same]
    exact ⟨hp, aligned, hi⟩

/-- The machine fetch and retirement witnesses supply the public steps and terminal PC. -/
theorem publicOfMachine (start : states 0 = sailInit inst)
    (h : AdmissibleSailRun inst.source (ramImage inst.base) (ramWindow shape.configuration inst.base)
      inst.base.pub inst.statement.panic (ProtectedWord inst.base.protectedWords) n states) :
    AdmissibleRun inst n states ∧ haltPc inst n = inst.finalPc := by
  refine ⟨(admissibleRun_iff inst n states).mpr ⟨start, ?_, ⟨_, h.halts⟩, h.outputs⟩, ?_⟩
  · intro k
    obtain ⟨pc, i, hp, align, hi, ne, nh, hw⟩ := h.fetches k
    have hf : fetchedInstruction inst.source (states k.castSucc) = some i := by
      unfold fetchedInstruction sailPc
      rw [hp, Option.bind_some, hi]
    exact ⟨⟨pc, i, hp, align, hi, ne, nh, supportedInstruction hi⟩,
      retireBackward (h.steps k), accessBackward hf hw, (keepsIff inst _ _).mpr (h.keeps k)⟩
  · exact (loopFinal start (fun k => (h.steps k).1) h.halts.1).trans (baseFields inst).2.1

end BinaryJoltQed.Spec
