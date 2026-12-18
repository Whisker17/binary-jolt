import BinaryJoltQed.Piop.Composition.Proofs.Interfaces
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Security

/-!
# Honest claims at the outer window

The native sum vanishes pointwise on the Boolean cube. The sparse members use the
prologue claims projected onto the same bundle as the native rows. The host returns
that bundle unchanged for the slot routers and registration.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction OracleComp Hosted Protocol Verifier.Transcript
open Router.Slots Integer.Bridge
open Reduce.Cycles (perfect_of_complete host_data)
open private eval_vertex from BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Host

variable {domain : TraceDomain} {oracles : MachineOracles domain}
  (tables : MachineTables oracles) (load : Bool) (data : oracles.bundle.Data)
  (lanes : ∀ row cycle, Tables.laneResidual Encoding.theta
    (tables.witness load data) row cycle = 0)

include lanes in
/-- At a Boolean vertex the three multilinear factors are the three entries of the same lane. -/
theorem outer_native_sum (tau : Fin (6 + domain.logT) → F128)
    (claim : Fin (outerShape domain.logT).claimCount) :
    cubeSum ((outerNative tables load tau).summand claim data) = 0 := by
  change cubeSum (boundedPolynomial 3 (outerPolynomial tables load tau data)) = 0
  unfold boundedPolynomial
  split
  · unfold cubeSum
    refine Finset.sum_eq_zero fun vertex _ => ?_
    have value (factor : Fin 64 → Fin (2 ^ domain.logT) → F128) :
        MvPolynomial.eval ((![0, 1] : Fin 2 → F128) ∘ vertex)
          (MvPolynomial.MLE' ((Protocol.SpartanOuter.rowCycleCube (logT := domain.logT) factor) ∘
            finFunctionFinEquiv.symm)) =
          Protocol.SpartanOuter.rowCycleCube (logT := domain.logT) factor vertex := by
      exact (eval_vertex vertex
        ((Protocol.SpartanOuter.rowCycleCube (logT := domain.logT) factor) ∘
          finFunctionFinEquiv.symm)).trans (by rw [Function.comp_apply, Equiv.symm_apply_apply])
    simp only [outerPolynomial, map_mul, map_add, value]
    have residual : Protocol.SpartanOuter.rowCycleCube (logT := domain.logT)
        (Tables.laneResidual Encoding.theta (tables.witness load data)) vertex = 0 :=
      lanes _ _
    exact mul_eq_zero_of_right _ residual
  · simp [cubeSum]

/-- Each supported outer transcript returns true reports and the input of the slot batch. -/
def OuterReports {shapes : List MemberShape} (members : HostedMembers oracles.bundle shapes)
    (targets : Fin shapes.length → F128) : Prop :=
  ∀ o ∈ support ((Choreo.challenge (Fin (6 + domain.logT) → F128) fun tau =>
      hostProtocol (outerNative tables load tau) members (Fin.append ![0] targets)).jointRunAux
        () data true),
    o.2.2 = some o.2.1.1 ∧ o.2.1.1.2 = data ∧
    (o.2.1.1.1, data) ∈ hostOutputLanguage (outerNative tables load o.1.1) members ∧
    (slotInput (domain := domain) (shapes := shapes) o.2.1.1.1, data) ∈
      inputLanguage (NativeRouting.configured tables load)

include lanes in
/-- The host checks the zero native target and the member sums at every equality point. -/
theorem outer_honest {shapes : List MemberShape} (members : HostedMembers oracles.bundle shapes)
    (targets : Fin shapes.length → F128)
    (sums : ∀ i, targets i = cubeSum ((members i).summand data))
    (terms : ∀ tau, MemberTermsAgree (outerNative tables load tau) members)
    (deferrals : deferralCount shapes ≤ 1) :
    OuterReports tables load data members targets := by
  intro o ho
  simp only [Choreo.jointRunAux_challenge, mem_support_bind_iff,
    Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at ho
  obtain ⟨tau, _, result, supported, rfl⟩ := ho
  let native := outerNative tables load tau
  let claims := Fin.append (![0] : Fin 1 → F128) targets
  have input : (claims, data) ∈ hostInputLanguage native members := by
    constructor
    · intro i
      refine (Fin.append_left (![0] : Fin 1 → F128) targets i).trans ?_
      rw [Fin.eq_zero i]
      exact (outer_native_sum tables load data lanes tau 0).symm
    · exact fun i => (Fin.append_right (![0] : Fin 1 → F128) targets i).trans (sums i)
  have perfect := perfect_of_complete (host_complete native members
    ⟨outer_terms tables load tau, terms tau⟩ deferrals)
  obtain ⟨accepted, output⟩ := perfect (claims, data) () input result supported
  have kept : result.2.1.1.2 = data := by
    rw [Choreo.jointRunAux_claim_eq_evalClaim (hostProtocol native members claims)
      () data true result supported]
    exact host_data native members claims data result.1
  change (result.2.1.1.1, result.2.1.1.2) ∈ hostOutputLanguage native members at output
  rw [kept] at output
  exact ⟨accepted, kept, output, slots_of_outer tables load tau members _ data output⟩

include lanes in
/-- With no arithmetic members only the native target enters the host. -/
theorem outer_empty_honest : OuterReports tables load data noMembers Fin.elim0 :=
  outer_honest tables load data lanes noMembers Fin.elim0 (fun i => i.elim0)
    (fun _ i => i.elim0) (by decide)

include lanes in
/-- Projecting the prologue's oracle data preserves its member sums, outputs and terminal terms. -/
theorem outer_sparse_honest {extended : OracleBundle} (extend : oracles.bundle.Data → extended.Data)
    (sparse : Integer.Records.SparseShape) (input : Integer.Records.PrologueInput sparse)
    (sources : extended.Data → Integer.Records.SparseSources sparse)
    (draws : Fin sparse.drawCount → F128) (batch : Integer.SparseBatch extended)
    (valid : sparse.WellFormed) (represents : batch.Represents sparse input sources draws)
    (claims : sparse.SparseClaimsHold input (sources (extend data)) draws) :
    OuterReports tables load data (projectMembers (bundle := oracles.bundle) (extended := extended)
      extend batch.members) batch.claims := by
  let projected : Integer.SparseBatch oracles.bundle :=
    ⟨batch.shapes, projectMembers (bundle := oracles.bundle) (extended := extended)
      extend batch.members, batch.claims, batch.register, batch.terminal⟩
  have rep : projected.Represents sparse input (sources ∘ extend) draws :=
    ⟨represents.1, fun d => represents.2 (extend d)⟩
  have terms (tau : Fin (6 + domain.logT) → F128) :=
    Integer.integerMember_terms_agree (outerNative tables load tau) projected.members
      (.outer sparse input (sources ∘ extend) draws projected valid rep)
  refine outer_honest tables load data lanes projected.members projected.claims ?_
    (fun tau => (terms tau).1) ((terms 0).2.le.trans (Nat.zero_le _))
  have native (i : Fin (outerShape domain.logT).claimCount) :
      (![0] : Fin 1 → F128) i = cubeSum ((outerNative tables load 0).summand i data) := by
    rw [Fin.eq_zero i]
    exact (outer_native_sum tables load data lanes 0 0).symm
  have inputs := (Integer.sparseInput_of_prologue (outerNative tables load 0) sparse input
    (sources ∘ extend) draws projected data ![0] rep claims native).1
  intro i
  exact (Fin.append_right (![0] : Fin 1 → F128) projected.claims i).symm.trans (inputs.2 i)

end BinaryJoltQed.Piop.Composition
