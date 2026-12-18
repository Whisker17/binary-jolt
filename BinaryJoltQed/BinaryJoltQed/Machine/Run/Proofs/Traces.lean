import BinaryJoltQed.Machine.Run.Proofs.Retirement
import BinaryJoltQed.Constraints.Run.Proofs.Statements

/-!
# Transporting runs and protection between Sail and the machine

The correspondence between Sail and machine steps extends to traces and preserves code
across stores that span two words.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

namespace BinaryJoltQed.Machine.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Protocol.Tables (PublicRows)
open BinaryJoltQed.Run (initialState TraceRuns haltInstr)
open BinaryJoltQed.Run.Sail
open private keeps_reachable from BinaryJoltQed.Run.Sail.Protected

/-- Eight equal byte slices determine a 64-bit word. -/
private theorem word_of_bytes {x y : BitVec 64}
    (bytes : ∀ b < 8, (x >>> (8 * b)).setWidth 8 = (y >>> (8 * b)).setWidth 8) :
    x = y := by
  apply BitVec.eq_of_getLsbD_eq_iff.mpr
  intro i hi
  have h := congrArg (fun z : BitVec 8 => z.getLsbD (i % 8)) (bytes (i / 8) (by omega))
  simp only [BitVec.getLsbD_setWidth, Nat.mod_lt _ (by decide : 0 < 8), decide_true,
    Bool.true_and, BitVec.getLsbD_ushiftRight] at h
  convert h using 2 <;> omega

variable {a b n : ℕ} {prog : Program} {image : ℕ → Option (BitVec 8)}
  {w : Window (2 ^ a)} {pub : PublicRows a b} {panic : Bool} {keep : Fin (2 ^ a) → Prop}
  {s : Fin (n + 1) → SailState}

/-- The lowered row of every code byte witnesses its inclusion in the protected mask. -/
theorem covers_code {cfg : Bytecode.Configuration} {ws : List (ℕ × ℕ)}
    (rows : Constraints.Run.ProgramRows cfg prog w.lowestAddress pub)
    (code : BinaryJoltQed.Run.CodeProtected w.lowestAddress pub ws) :
    ∀ k, CodeWord prog w k → Protocol.ProtectedWord ws k := by
  rintro k ⟨pc, i, hf, byte, hb, held⟩
  obtain ⟨r, _, rfl, _, stored⟩ := rows pc i hf
  exact code r byte k stored.valid hb held

/-- The next fetch or the terminal halt lists the PC reached by retirement. -/
private theorem listed_pc (h : AdmissibleSailRun prog image w pub panic keep n s)
    (m : Fin (n + 1)) : ∃ pc, SailPcIs (s m) pc ∧ (prog pc).isSome := by
  by_cases lt : m.val < n
  · obtain ⟨pc, i, eq, _, hf, _⟩ := h.fetches ⟨_, lt⟩
    exact ⟨pc, eq, Option.isSome_iff_exists.mpr ⟨i, hf⟩⟩
  · rw [show m = Fin.last n by ext; simp; omega]
    exact ⟨_, h.halts.1, Option.isSome_iff_exists.mpr ⟨_, h.halts.2.2⟩⟩

/-- Recover the machine step, then restore code integrity using the protected Sail bytes. -/
private theorem machine_step (aligned : prog.Aligned) (cover : ∀ k, CodeWord prog w k → keep k)
    (h : AdmissibleSailRun prog image w pub panic keep n s)
    (m : Fin n) {σ : State (2 ^ a)} (rep : Represents prog image w σ (s m.castSucc)) :
    ∃ τ, step prog w σ = some τ ∧ Represents prog image w τ (s m.succ) ∧ KeepsWords keep σ τ := by
  obtain ⟨pc, i, eq, ha, hf, ne, nh, access⟩ := h.fetches m
  obtain rfl := Option.some.inj (rep.pc.symm.trans eq)
  obtain ⟨τ, he, mem⟩ := retired_state rep ha hf ⟨ne, nh⟩ access (h.steps m)
  obtain ⟨next, hn, listed⟩ := listed_pc h m.succ
  obtain rfl := Option.some.inj (mem.pc.symm.trans hn)
  obtain ⟨j, hj⟩ := Option.isSome_iff_exists.mp listed
  have kept : KeepsWords keep σ τ := by
    intro k hk
    apply word_of_bytes
    intro byte hb
    exact Option.some.inj ((mem.ram k byte hb).symm.trans
      ((h.keeps m k hk byte hb).trans (rep.ram k byte hb)))
  obtain ⟨t, ht, rt⟩ := retire_with_code rep rep ha hf ⟨ne, nh⟩ he
    (fun k hk => kept k (cover k hk))
  have same := (eStateM_deterministic ht.1 (h.steps m).1).2
  exact ⟨τ, (step_eq_some_iff ..).mpr ⟨ha, i, hf, he, (aligned _ j hj).1, listed⟩,
    same ▸ rt, kept⟩

/-- Every prefix has a represented endpoint, uniquely determined by machine execution. -/
theorem machine_trace (aligned : prog.Aligned) (cover : ∀ k, CodeWord prog w k → keep k)
    (h : AdmissibleSailRun prog image w pub panic keep n s) :
    ∃ σ, TraceRuns prog w pub panic (T := n) σ ∧ (∀ m, Represents prog image w (σ m) (s m)) ∧
      RunKeeps prog w n (initialState pub) keep := by
  have reached (m : Fin (n + 1)) : ∃ σ, run prog w m.val (initialState pub) = some σ ∧
      Represents prog image w σ (s m) := by
    induction m using Fin.induction with
    | zero => exact ⟨_, rfl, h.initial⟩
    | succ m ih =>
      obtain ⟨σ, before, rep⟩ := ih
      obtain ⟨τ, stepEq, rep', _⟩ := machine_step aligned cover h m rep
      refine ⟨τ, ?_, rep'⟩
      rw [Fin.val_castSucc] at before
      rw [Fin.val_succ, run_add_cycles, before, Option.bind_eq_bind, Option.bind_some, run, stepEq]
      rfl
  choose σ runs reps using reached
  have steps (m : Fin n) := BinaryJoltQed.Run.run_step prog w _ _ _ (runs m.castSucc) (runs m.succ)
  have pc := Option.some.inj ((reps (Fin.last n)).pc.symm.trans h.halts.1)
  refine ⟨σ, ⟨(Option.some.inj (runs 0)).symm, steps, pc.symm ▸ h.halts.2.2, ?_⟩, reps, ?_⟩
  · intro k hk
    apply word_of_bytes
    intro byte hb
    exact Option.some.inj (((reps _).ram k byte hb).symm.trans (h.outputs k hk byte hb))
  · intro m hm u v before hs
    let j : Fin n := ⟨m, hm⟩
    obtain rfl := Option.some.inj ((runs j.castSucc).symm.trans before)
    obtain ⟨τ, he, _, kept⟩ := machine_step aligned cover h j (reps j.castSucc)
    exact Option.some.inj (he.symm.trans hs) ▸ kept

/-- All longer runs repeat the same aligned halt, so protection extends through padding. -/
theorem pad_trace {σ : Fin (n + 1) → State (2 ^ a)} (h : TraceRuns prog w pub panic σ)
    (ha : (σ (Fin.last n)).pc.toNat % 4 = 0)
    (kept : RunKeeps prog w n (initialState pub) keep) {T : ℕ} (bound : n ≤ T) :
    run prog w T (initialState pub) = some (σ (Fin.last n)) ∧
      RunKeeps prog w T (initialState pub) keep := by
  have reached (m : Fin (n + 1)) := run_prefix h m
  simp only [h.initial] at reached
  constructor
  · obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le bound
    have last := reached (Fin.last n)
    rw [Fin.val_last] at last
    rw [run_add_cycles, last, Option.bind_eq_bind, Option.bind_some]
    have loop : step prog w (σ (Fin.last n)) = some (σ (Fin.last n)) := by
      refine (step_eq_some_iff ..).mpr ⟨ha, _, h.halts, ?_, ha, Option.isSome_iff_exists.mpr
        ⟨_, h.halts⟩⟩
      cases panic <;> rfl
    clear bound
    induction d with
    | zero => rfl
    | succ d ih => rw [run, loop]; exact ih
  · intro m _ u v before hs
    rw [← h.initial] at before
    exact keeps_reachable h (fun j => kept j.val j.isLt _ _ (reached j.castSucc) (h.steps j))
      m u v before hs

/-- Every reachable store preserves code, including stores that span two words. -/
theorem stores_refine {σ : Fin (n + 1) → State (2 ^ a)} (h : TraceRuns prog w pub panic σ)
    (cover : ∀ k, CodeWord prog w k → keep k)
    (kept : RunKeeps prog w n (initialState pub) keep) :
    BinaryJoltQed.Run.StoresRefine prog image w (σ 0) := by
  intro m u v i before hf store hs t rep
  apply BinaryJoltQed.Run.stepRefinesStore _ _ _ _ _ _ _ _ rep hf store hs
  apply keeps_reachable h _ m u v before hs
  intro j k hk
  have reached := run_prefix h j.castSucc
  rw [h.initial] at reached
  exact kept j.val j.isLt _ _ reached (h.steps j) k (cover k hk)

/-- Select the deterministic Sail prefixes up to the first halt and expose their retirements. -/
theorem lift_trace {σ : Fin (n + 1) → State (2 ^ a)} (h : TraceRuns prog w pub panic σ)
    (pos : 0 < n) (final : (σ (Fin.last n)).pc = pub.final)
    (cover : ∀ k, CodeWord prog w k → keep k)
    (kept : RunKeeps prog w n (initialState pub) keep)
    {s₀ : SailState} (rep : Represents prog image w (σ 0) s₀) :
    ∃ (d : ℕ) (hd : d ≤ n) (s : Fin (d + 1) → SailState), s 0 = s₀ ∧
      AdmissibleSailRun prog image w pub panic keep d s ∧
      (∀ m, Represents prog image w (σ (Fin.castLE (Nat.succ_le_succ hd) m)) (s m)) ∧
      ∀ m : Fin (d + 1), m.val < d → ¬ Halted prog (σ (Fin.castLE (Nat.succ_le_succ hd) m)) := by
  let d := firstHalt h pos
  have hd : d.val ≤ n := Nat.le_of_lt_succ d.isLt
  let idx := Fin.castLE (Nat.succ_le_succ hd)
  have reached (m : Fin (d.val + 1)) : ∃ t, WholeRun.sailRun m.val s₀ = .ok () t ∧
      Represents prog image w (σ (idx m)) t :=
    sail_prefix h pos (stores_refine h cover kept) rep m.val (Nat.le_of_lt_succ m.isLt)
  choose states runs reps using reached
  have last : σ (idx (Fin.last d.val)) = σ (Fin.last n) := firstHalt_eq_last h pos
  have start : states 0 = s₀ := (eStateM_deterministic (runs 0) (show
    WholeRun.sailRun 0 s₀ = .ok () s₀ from rfl)).2
  have cycle (m : Fin d.val) : SailRetires (states m.castSucc) (states m.succ) ∧
      (∃ pc i, SailPcIs (states m.castSucc) pc ∧ pc.toNat % 4 = 0 ∧ prog pc = some i ∧
        i ≠ .ecall ∧ i.isHalt = false ∧ AccessInWindow w (states m.castSucc) i) ∧
      SailKeepsWords w keep (states m.castSucc) (states m.succ) := by
    let j : Fin n := ⟨m.val, m.isLt.trans_le hd⟩
    have before := run_prefix h j.castSucc
    rw [h.initial] at before
    have hk := kept _ j.isLt _ _ before (h.steps j)
    have r : Represents prog image w (σ j.castSucc) (states m.castSucc) := reps m.castSucc
    have r' : Represents prog image w (σ j.succ) (states m.succ) := reps m.succ
    obtain ⟨pc, i, hf, he, _⟩ := (step_eq_some_iff ..).mp (h.steps j)
    have nh : i.isHalt = false := by
      cases hh : i.isHalt
      · rfl
      · exact (not_halted_of_lt h pos j.castSucc m.isLt ⟨pc, i, hf, hh⟩).elim
    have ne : i ≠ .ecall := by
      rintro rfl
      have seg := run_segment h (n - j.val) j.val (by omega)
      rw [show (⟨j.val + (n - j.val), by omega⟩ : Fin (n + 1)) = Fin.last n by ext; simp] at seg
      exact (run_ecall_not_halted prog w _ _ hf _ seg).2 (halted_last h pos)
    obtain ⟨t, ht, _⟩ := retire_with_code r r pc hf ⟨ne, nh⟩ he (fun k hc => hk k (cover k hc))
    have eq := (eStateM_deterministic (sailRun_snoc _ _ _ _ _ (runs m.castSucc) ht.1)
      (runs m.succ)).2
    refine ⟨eq ▸ ht, ⟨_, i, r.pc, pc, hf, ne, nh, (access_iff_exec r i).mpr ⟨_, he⟩⟩, ?_⟩
    intro k protectedWord byte hb
    rw [r'.ram k byte hb, r.ram k byte hb, hk k protectedWord]
  have endRep := reps (Fin.last d.val)
  rw [last] at endRep
  refine ⟨_, hd, states, start, ⟨by rw [start, ← h.initial]; exact rep, fun m => (cycle m).1,
    fun m => (cycle m).2.1, fun m => (cycle m).2.2, ?_, ?_⟩, reps,
    fun m hm => not_halted_of_lt h pos (idx m) hm⟩
  · rw [← final]
    exact ⟨endRep.pc, (halted_last h pos).1, h.halts⟩
  · intro k hk byte hb
    rw [endRep.ram k byte hb, h.outputs k hk]

end BinaryJoltQed.Machine.Run
