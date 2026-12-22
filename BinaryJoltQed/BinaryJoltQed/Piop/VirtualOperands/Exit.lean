import Mathlib.Algebra.BigOperators.Group.List.Basic
import Mathlib.Algebra.Ring.Defs

/-!
# The exit of the slot prefix

After the six word-bit rounds of `router.slots` the prover sends the native exit value
$c_{\mathrm{native}}$ and then the port exit: the joint virtual RAM target $c_{\mathrm{mem}}$
when a virtual reader exists, followed by one increment target $c_\Delta$ per post-state
provider. The verifier absorbs these fields in that order before the seventh round. The
eleven remaining rounds continue on $c_{\mathrm{native}}$ alone.

The gather residual $c_{\mathrm{gather}}$ is the last prefix claim minus $c_{\mathrm{native}}$.
The cycle join receives $c_{\mathrm{trace}} = c_{\mathrm{gather}} + c_{\mathrm{mem}} +
\sum c_\Delta$. In characteristic two this removes the memory and increment parts from the
gather residual and leaves its trace part. A gather may be a sum of several products, and each
product goes to one route (`Route`): the trace, the memory target or one increment target. A
post-state RAM weight has two products, so it reaches both the memory target and its provider's
increment target.
-/

namespace BinaryJoltQed.Piop.VirtualOperands

variable {F : Type}

/-- Which port fields follow $c_{\mathrm{native}}$: the memory target when `memory` holds and
then `increments` increment targets.
`crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs::ExitShape` -/
structure ExitShape where
  /-- Whether the prover sends $c_{\mathrm{mem}}$. -/
  memory : Bool
  /-- The number of increment targets: ported Xbigint classes, then present Keccak partitions. -/
  increments : ℕ
  deriving DecidableEq, Repr

/-- The exit of `providers` post-state providers: memory exactly when one exists.
`crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs::ExitShape` -/
def ExitShape.ofProviders (providers : ℕ) : ExitShape :=
  ⟨decide (providers ≠ 0), providers⟩

/-- The exit of the slot batch: memory when a post-state provider exists or a crossing family
is occupied, and one increment per provider. A crossing adds no increment target.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def ExitShape.slots (providers : ℕ) (crossing : Bool) : ExitShape :=
  ⟨decide (providers ≠ 0) || crossing, providers⟩

/-- The empty exit: no port field. -/
def ExitShape.none : ExitShape :=
  ⟨false, 0⟩

/-- The exit of two provider groups together: one shared memory target and their increments
in order. -/
def ExitShape.append (s t : ExitShape) : ExitShape :=
  ⟨s.memory || t.memory, s.increments + t.increments⟩

/-- A shape that Rust accepts: increments only with memory.
`crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs::PortExit::check_shape` -/
def ExitShape.Valid (s : ExitShape) : Prop :=
  s.memory = false → s.increments = 0

/-- The number of port fields that the prefix reads: none without memory, else the memory
target and the increments. `crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_prefix` -/
def ExitShape.fieldCount (s : ExitShape) : ℕ :=
  if s.memory then 1 + s.increments else 0

variable (F) in
/-- The port fields after $c_{\mathrm{native}}$.
`crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs::PortExit` -/
structure PortExit where
  /-- The joint virtual RAM target $c_{\mathrm{mem}}$, when present. -/
  memory : Option F
  /-- The increment targets, in provider order. -/
  deltas : List F

/-- The empty port exit. `crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs::PortExit` -/
def PortExit.empty : PortExit F :=
  ⟨none, []⟩

/-- The port fields in absorb order: the memory target, then the increments.
`crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs::PortExit::port_exit_fields` -/
def PortExit.fields (e : PortExit F) : List F :=
  e.memory.toList ++ e.deltas

/-- The port exit has the given shape.
`crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs::PortExit::check_shape` -/
def PortExit.Fits (e : PortExit F) (s : ExitShape) : Prop :=
  e.memory.isSome = s.memory ∧ e.deltas.length = s.increments ∧ s.Valid

/-- The port exit of a shape from the fields that the prefix reads: the first field is the
memory target and the rest are increments. Without memory the prefix reads no field.
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_prefix` -/
def PortExit.ofFields (s : ExitShape) (fields : List F) : PortExit F :=
  if s.memory then ⟨fields.head?, fields.tail⟩ else PortExit.empty

/-- The prefix's read of the port exit from the remaining proof fields: with memory, one field
and then `increments` fields, failing on truncation; without memory, nothing.
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_prefix` -/
def PortExit.read (s : ExitShape) (stream : List F) : Option (PortExit F × List F) :=
  if s.memory then
    match stream with
    | memory :: rest =>
      if s.increments ≤ rest.length then
        some (⟨some memory, rest.take s.increments⟩, rest.drop s.increments)
      else none
    | [] => none
  else some (PortExit.empty, stream)

/-- The fields that the verifier absorbs after the sixth round, in order: $c_{\mathrm{native}}$,
then the port fields.
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_prefix` -/
def exitFields (native : F) (e : PortExit F) : List F :=
  native :: e.fields

/-- The input of the cycle join: $c_{\mathrm{gather}}$ plus every port field.
`crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs::PortExit::trace` -/
def PortExit.trace [Add F] (e : PortExit F) (gather : F) : F :=
  e.fields.foldl (· + ·) gather

/-- Where the value of one product of a gather at the word-bit point goes after the prefix.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortView::includes` -/
inductive Route
  /-- The cycle join, through $c_{\mathrm{trace}}$. -/
  | trace
  /-- The joint virtual RAM target $c_{\mathrm{mem}}$ of the read check. -/
  | memory
  /-- The increment target of post-state provider `k`. -/
  | increment (k : ℕ)
  deriving DecidableEq, Repr

/-- The route has a field in the exit shape. -/
def Route.Fits (s : ExitShape) : Route → Prop
  | .trace => True
  | .memory => s.memory = true
  | .increment k => s.memory = true ∧ k < s.increments

/-- The sum of the parts on one route. -/
def routedSum [AddCommMonoid F] (parts : List (Route × F)) (route : Route) : F :=
  ((parts.filter (·.1 == route)).map (·.2)).sum

/-- The honest port exit of a shape for the parts at the word-bit point: each target is the sum
of the parts on its route. -/
def honestExit [AddCommMonoid F] (s : ExitShape) (parts : List (Route × F)) : PortExit F :=
  if s.memory then
    ⟨some (routedSum parts .memory), (List.range s.increments).map fun k =>
      routedSum parts (.increment k)⟩
  else PortExit.empty

end BinaryJoltQed.Piop.VirtualOperands
