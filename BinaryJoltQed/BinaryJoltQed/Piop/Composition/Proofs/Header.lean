import BinaryJoltQed.Piop.Composition.Proofs.Windows

/-!
# Dimensions fixed at admission

The program and the final PC vary between instances. The placement, the RAM and
program exponents and the two straddle sizes are fields of the common shape.

## Main definitions

* `headerWidths` reads the chunks of the placement.

## Main results

* `header_positive` supplies the two positive round counts for an inhabited shape.
* `table_windows_eq` identifies the reader dimensions of either integer branch.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Integer.Bridge Reduce.Ports Reduce.Cycles Protocol

variable {shape : Spec.Shape}

-- CHECK: crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header
/-- Admission checks the placement against the program table of this size. -/
theorem header_widths (inst : Spec.Instance shape) :
    inst.admitted.widths = headerWidths shape := by
  have bytecode : inst.admitted.base.logKBytecode = shape.logKBytecode :=
    (congrArg (fun statement => statement.program.logKBytecode)
      (Spec.baseFields inst).1).trans inst.bytecodeExponent
  unfold Spec.Admitted.widths
  rw [(Spec.acceptedFields inst).1, (Spec.acceptedFields inst).2.1, bytecode]
  rfl

-- CHECK: crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records
/-- An admitted instance witnesses that the cycle and address windows have rounds.
Without such an instance the protocol ends at the commitment. -/
theorem header_positive (possible : Nonempty (Spec.Instance shape)) :
    0 < shape.logT ∧ 0 < Tables.logKBytecode (headerWidths shape) := by
  obtain ⟨inst⟩ := possible
  rw [← (native_rows inst).1, ← header_widths inst]
  exact ⟨(nativeContext inst).dims.trace.1, (nativeContext inst).dims.bytecode.1⟩

-- CHECK: crates/binary-jolt-verifier/src/hosting.rs::Hosting::with_port_schedule
/-- Neither exponent byte depends on the final PC or the public rows. -/
theorem header_ports (inst : Spec.Instance shape) :
    PortGeometry.ofAdmitted inst.admitted = headerPorts shape := by
  unfold PortGeometry.ofAdmitted
  rw [(Spec.acceptedFields inst).1]
  rfl

-- CHECK: crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records
/-- The same dimensions apply to the native table and the trace projection of the
integer bridge. Both readers use just sheet zero for the trace. -/
theorem table_windows_eq {inst : Spec.Instance shape} {admitted : Verifier.Admitted}
    {bundle : OracleBundle} {native : Memory.Bytecode.NativeConfiguration admitted}
    (rows : NativeRows inst native) (view : TableView admitted bundle)
    (trace : view.logTraceSheets = 0) (sheets : view.logCommittedSheets = shape.placement.logSheets)
    {geometry : PortGeometry} (ports : geometry = PortGeometry.ofAdmitted inst.admitted)
    (possible : Nonempty (Spec.Instance shape)) :
    tableWindows native view geometry =
      ⟨shape.logT, (header_positive possible).1, headerWidths shape, (header_positive possible).2,
        shape.configuration.adv, headerPorts shape, 0, shape.placement.logSheets⟩ := by
  unfold tableWindows
  congr 1
  · exact rows.1
  · exact rows.2.1.trans (header_widths inst)
  · rw [rows.2.2.1]
  · exact ports.trans (header_ports inst)

end BinaryJoltQed.Piop.Composition
