import BinaryJoltQed.Piop.VirtualOperands.Exit
import Mathlib.Data.List.Nodup

/-!
# Laws of the slot exit

The prefix reads exactly the port fields of the admitted shape, in absorb order. The trace input
of the cycle join is the gather residual plus the port fields. When the memory and increment
targets are the routed sums of the gather parts, the trace input is the trace part exactly when
the gather residual is the whole gather value. This holds in characteristic two, where adding a
part twice removes it.

## Main results

* `ExitShape.slots_eq_append`, `ExitShape.slots_valid`: the slot exit is the provider exit plus
  a memory target for crossings.
* `PortExit.read_fields`, `PortExit.fields_length`, `PortExit.ofFields_fields`: exit order.
* `PortExit.trace_eq`, `PortExit.trace_deltas_append`: partition of the trace input.
* `honestExit_trace`, `trace_iff_of_honest`: the routed parts cancel in characteristic two.
-/

namespace BinaryJoltQed.Piop.VirtualOperands

variable {F : Type}

/-- The slot exit is the provider exit together with a memory-only exit for crossings. -/
theorem ExitShape.slots_eq_append (providers : ℕ) (crossing : Bool) :
    ExitShape.slots providers crossing =
      (ExitShape.ofProviders providers).append ⟨crossing, 0⟩ :=
  rfl

/-- The slot exit sends increments only with memory. -/
theorem ExitShape.slots_valid (providers : ℕ) (crossing : Bool) :
    (ExitShape.slots providers crossing).Valid := by
  intro h
  cases providers with
  | zero => rfl
  | succ n => simp [ExitShape.slots] at h

/-- The provider exit reads one memory field and the increments, as Rust's `field_count`. -/
theorem ExitShape.ofProviders_fieldCount (providers : ℕ) :
    (ExitShape.ofProviders providers).fieldCount =
      (if providers = 0 then 0 else 1) + providers := by
  cases providers <;> simp [ExitShape.ofProviders, ExitShape.fieldCount]

/-- A RAM-only exit, as for crossings without post-state providers, reads one field. -/
theorem ExitShape.slots_crossing_fieldCount :
    (ExitShape.slots 0 true).fieldCount = 1 :=
  rfl

/-- The empty exit reads no field. -/
theorem ExitShape.none_fieldCount : ExitShape.none.fieldCount = 0 :=
  rfl

private theorem PortExit.cases_of_fits {e : PortExit F} {s : ExitShape} (fits : e.Fits s) :
    (e = empty ∧ s = ExitShape.none) ∨
      ∃ m ds, e = ⟨some m, ds⟩ ∧ s = ⟨true, ds.length⟩ := by
  obtain ⟨memory, deltas⟩ := e
  obtain ⟨present, count⟩ := s
  simp only [Fits] at fits
  obtain ⟨rfl, rfl, valid⟩ := fits
  cases memory with
  | none =>
    have h : deltas.length = 0 := valid rfl
    obtain rfl := List.length_eq_zero_iff.mp h
    exact .inl ⟨rfl, rfl⟩
  | some m => exact .inr ⟨m, deltas, rfl, rfl⟩

/-- A port exit of the admitted shape has exactly the shape's number of fields. -/
theorem PortExit.fields_length {e : PortExit F} {s : ExitShape} (fits : e.Fits s) :
    e.fields.length = s.fieldCount := by
  rcases cases_of_fits fits with ⟨rfl, rfl⟩ | ⟨m, ds, rfl, rfl⟩
  · rfl
  · simp [fields, ExitShape.fieldCount, Nat.add_comm]

/-- The prefix reads back a port exit of the admitted shape from its fields, in absorb order:
the memory target first, then the increments, and leaves the rest of the proof unread. -/
theorem PortExit.read_fields {e : PortExit F} {s : ExitShape} (fits : e.Fits s)
    (rest : List F) : PortExit.read s (e.fields ++ rest) = some (e, rest) := by
  rcases cases_of_fits fits with ⟨rfl, rfl⟩ | ⟨m, ds, rfl, rfl⟩
  · rfl
  · simp [read, fields]

/-- Every successful read returns a port exit of the shape, if the shape is valid, and consumes
exactly its fields. -/
theorem PortExit.read_eq_some {s : ExitShape} (valid : s.Valid) {stream rest : List F}
    {e : PortExit F} (read : PortExit.read s stream = some (e, rest)) :
    e.Fits s ∧ stream = e.fields ++ rest := by
  cases h : s.memory with
  | false =>
    simp [PortExit.read, h] at read
    obtain ⟨rfl, rfl⟩ := read
    simp [Fits, empty, fields, h, valid h, valid]
  | true =>
    cases stream with
    | nil => simp [PortExit.read, h] at read
    | cons memory tail =>
      by_cases enough : s.increments ≤ tail.length
      · simp [PortExit.read, h, enough] at read
        obtain ⟨rfl, rfl⟩ := read
        exact ⟨⟨h.symm, List.length_take_of_le enough, valid⟩, by simp [fields]⟩
      · simp [PortExit.read, h, enough] at read

/-- The fields of a port exit of the admitted shape determine it. -/
theorem PortExit.ofFields_fields {e : PortExit F} {s : ExitShape} (fits : e.Fits s) :
    PortExit.ofFields s e.fields = e := by
  rcases cases_of_fits fits with ⟨rfl, rfl⟩ | ⟨m, ds, rfl, rfl⟩ <;> rfl

/-- The empty exit leaves the gather residual unchanged. -/
theorem PortExit.trace_empty [Add F] (gather : F) : PortExit.empty.trace gather = gather :=
  rfl

/-- A RAM-only exit adds the memory target to the gather residual. -/
theorem PortExit.trace_memory [Add F] (gather memory : F) :
    (⟨some memory, []⟩ : PortExit F).trace gather = gather + memory :=
  rfl

/-- The trace input is the gather residual plus the sum of the port fields. -/
theorem PortExit.trace_eq [AddCommMonoid F] (e : PortExit F) (gather : F) :
    e.trace gather = gather + e.fields.sum := by
  unfold trace
  rw [← List.sum_cons, List.sum_eq_foldl, List.foldl_cons, zero_add]

/-- The trace input splits over the memory target and two consecutive groups of increments. -/
theorem PortExit.trace_deltas_append [AddCommMonoid F] (memory : Option F) (d₁ d₂ : List F)
    (gather : F) :
    (⟨memory, d₁ ++ d₂⟩ : PortExit F).trace gather =
      (⟨memory, d₁⟩ : PortExit F).trace gather + d₂.sum := by
  simp only [trace_eq, fields, List.sum_append, add_assoc]

/-- **The RAM-only exit**: with crossings and no post-state provider, the honest exit has the
memory target alone, the sum of the memory parts. -/
theorem honestExit_ramOnly [AddCommMonoid F] (parts : List (Route × F)) :
    honestExit (ExitShape.slots 0 true) parts = ⟨some (routedSum parts .memory), []⟩ := by
  rfl

/-- The honest exit of a valid shape has that shape. -/
theorem honestExit_fits [AddCommMonoid F] {s : ExitShape} (valid : s.Valid)
    (parts : List (Route × F)) : (honestExit s parts).Fits s := by
  cases h : s.memory with
  | false => simp [honestExit, h, PortExit.Fits, PortExit.empty, valid, valid h]
  | true => simp [honestExit, h, PortExit.Fits, valid]

private theorem sum_routes [AddCommMonoid F] (routes : List Route) (unique : routes.Nodup)
    (parts : List (Route × F)) (cover : ∀ part ∈ parts, part.1 ∈ routes) :
    (routes.map (routedSum parts)).sum = (parts.map (·.2)).sum := by
  induction parts with
  | nil =>
    refine List.sum_eq_zero fun x hx => ?_
    obtain ⟨route, _, rfl⟩ := List.mem_map.mp hx
    rfl
  | cons part parts ih =>
    have mem := cover part List.mem_cons_self
    have step : routedSum (part :: parts) = fun route =>
        (if part.1 = route then part.2 else 0) + routedSum parts route := by
      funext route
      by_cases h : part.1 = route <;> simp [routedSum, h]
    rw [step, List.sum_map_add, ih (fun p hp => cover p (List.mem_cons_of_mem _ hp)),
      List.sum_map_eq_nsmul_single part.1 (fun r => if part.1 = r then part.2 else 0)
        (fun r ne _ => by simp [Ne.symm ne]),
      List.count_eq_one_of_mem unique mem, one_nsmul]
    simp

/-- **The routed parts cancel.** When every part's route has a field in the exit, the trace
input from the whole gather value under the honest exit is the trace part. -/
theorem honestExit_trace [CommRing F] (two : ∀ x : F, x + x = 0) {s : ExitShape}
    {parts : List (Route × F)} (fits : ∀ part ∈ parts, part.1.Fits s) :
    (honestExit s parts).trace (parts.map (·.2)).sum = routedSum parts .trace := by
  let routes := if s.memory then
    Route.trace :: Route.memory :: (List.range s.increments).map Route.increment
    else [Route.trace]
  have unique : routes.Nodup := by
    have inc : ((List.range s.increments).map Route.increment).Nodup :=
      List.nodup_range.map (fun _ _ h => Route.increment.inj h)
    cases h : s.memory <;> simp [routes, h, inc]
  have cover : ∀ part ∈ parts, part.1 ∈ routes := by
    rintro ⟨r, x⟩ hx
    have hr := fits (r, x) hx
    cases r <;> cases h : s.memory <;> simp [routes, Route.Fits, h] at hr ⊢
    exact hr
  have total : (parts.map (·.2)).sum =
      routedSum parts .trace + (honestExit s parts).fields.sum := by
    rw [← sum_routes routes unique parts cover]
    cases h : s.memory <;>
      simp [routes, honestExit, h, PortExit.fields, PortExit.empty, Function.comp_def]
  rw [PortExit.trace_eq, total, add_assoc, two, add_zero]

/-- **The trace input is true exactly when the gather residual is.** Under the honest port
targets, the cycle join's input is the trace part exactly when the gather residual is the whole
gather value. The read and increment checks prove the port targets separately. -/
theorem trace_iff_of_honest [CommRing F] (two : ∀ x : F, x + x = 0) {s : ExitShape}
    {parts : List (Route × F)} (fits : ∀ part ∈ parts, part.1.Fits s) (gather : F) :
    (honestExit s parts).trace gather = routedSum parts .trace ↔
      gather = (parts.map (·.2)).sum := by
  rw [← honestExit_trace two fits, PortExit.trace_eq, PortExit.trace_eq, add_right_cancel_iff]

end BinaryJoltQed.Piop.VirtualOperands
