import BinaryJoltQed.Spec.Proofs.PublicRows
import BinaryJoltQed.Spec.Statements

/-!
# Reusing statement checks across headers

Rechecking a listed final program counter preserves the other data established by the base
checks.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

namespace BinaryJoltQed.Spec

open Bytecode Rv64i Run Verifier

variable {reg : Registration} {t : ℕ} {s : ConfiguredStatement reg.configuration}
  {h : Header reg.configuration t} {p : Placement} {b : Option BitzPlan} {a : Admitted reg t}

/-- The checks performed before the selected plan and placement, together with their inputs. -/
theorem admissionFacts (ok : admitHeader reg s h p b = .ok a) :
    admitBase s t h.logKRam.toNat h.finalPc = .ok a.base ∧
    dimensionsAdmitted reg a.base.statement h = true ∧
    statementCapsAdmitted reg a.base.statement = true ∧
    recordsAdmitted reg t h.records = true ∧ a.header = h :=
  (admitHeader_checks ok).2

/-- Successful checks reconstruct the result of the admission program. -/
theorem acceptedOfChecks {base : BaseAdmitted reg.configuration}
    (valid : reg.ValidPublic) (checked : admitBase s t h.logKRam.toNat h.finalPc = .ok base)
    (trace : base.traceExponent = t) (dims : dimensionsAdmitted reg base.statement h = true)
    (caps : statementCapsAdmitted reg base.statement = true)
    (records : recordsAdmitted reg t h.records = true)
    (plan : bitzPlanAdmitted h.integerCapacity b = true)
    (placement : PlacementAdmitted reg h base.logKBytecode p)
    (geometry : GeometryAdmitted reg h base.logKBytecode p) :
    ∃ result, admitHeader reg s h p b = .ok result ∧ result.base = base := by
  refine ⟨⟨valid, base, h, p, b, trace, records, plan, placement, geometry⟩, ?_, rfl⟩
  have traceMask : reg.sizes.traceBits t = true := by
    simp only [dimensionsAdmitted, Bool.and_eq_true] at dims
    exact dims.1.1.1.1.1
  have ram : Decode.RamExponentAdmitted h.logKRam.toNat := by
    rw [← (admitBase_checks checked).1.2.2.1]
    exact base.layout.1.ram
  simp [admitHeader, traceMask, ram, valid.1, valid.2.1, valid, checked, trace, dims, caps, records,
    plan, placement, geometry, Except.mapError, bind, Except.bind, pure, Except.pure]

variable {cfg : Configuration} {statement : ConfiguredStatement cfg} {ram : ℕ}
  {pc : UInt64} {base : BaseAdmitted cfg}

/-- The statement is retained unchanged by the base checks. -/
theorem checkedStatement (ok : admitBase statement t ram pc = .ok base) :
    base.statement = statement :=
  (admitBase_checks ok).1.1

/-- Rechecking a listed PC changes only the final PC and its range proof. -/
theorem recheckPc (ok : admitBase statement t ram pc = .ok base) {next : UInt64}
    (listed : FinalPcChecked base.statement.program.pcBase base.logKBytecode next) :
    admitBase statement t ram next = .ok {base with finalPc := next, finalChecked := listed} := by
  have range := listed
  unfold BaseAdmitted.logKBytecode at range
  rw [checkedStatement ok] at range
  have checked : checkFinalPc statement.program.pcBase statement.program.logKBytecode next =
      .ok ⟨range⟩ := by
    simp [checkFinalPc, range.1, Nat.not_lt.mpr range.2.1, Nat.not_le.mpr range.2.2]
  unfold admitBase checkFinish at ok ⊢
  simp only [bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at ok ⊢
  repeat' first | contradiction | split at ok
  injection ok with he
  subst base
  simp_all only [↓reduceIte]

-- CHECK: crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent supplies a
-- separate input to the layout checks, so the two headers must agree on it.
/-- Equal inputs to the base checks fix every data field except the checked final PC. -/
theorem baseAgreement {cfg' : Configuration} {statement' : ConfiguredStatement cfg'}
    {other : BaseAdmitted cfg'} {pc' : UInt64}
    (ok : admitBase statement t ram pc = .ok base)
    (ok' : admitBase statement' t ram pc' = .ok other)
    (config : cfg = cfg') (same : HEq statement statement') :
    HEq base.statement other.statement ∧ base.widths = other.widths ∧
      base.io = other.io ∧ base.protectedWords = other.protectedWords := by
  subst cfg'
  cases eq_of_heq same
  have range := other.finalChecked
  rw [checkedStatement ok', ← checkedStatement ok] at range
  have check := recheckPc ok range
  have final := (admitBase_checks ok').1.2.1
  rw [← final, check] at ok'
  rw [← Except.ok.inj ok']
  exact ⟨HEq.rfl, rfl, rfl, rfl⟩

end BinaryJoltQed.Spec
