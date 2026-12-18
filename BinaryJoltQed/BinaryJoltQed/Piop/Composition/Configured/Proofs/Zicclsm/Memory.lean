import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.ReadPrice
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Value
import BinaryJoltQed.Piop.Memory.Read.Proofs.Correction
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Placement.Memory

/-!
# Memory reports at the router boundary

The memory verifier checks the folded native and port reads against the two history
tables. It also carries the restrictions of upstream checks at the shared address.
-/

noncomputable section
namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction Protocol Reduce.Ports Reduce.Cycles Memory Verifier.Transcript
open Memory.Bytecode.HostComposition

variable {s : Spec.Shape} {B : OracleBundle} {a : Verifier.Admitted}
  {v : TableView a B} {g : PortGeometry} {placement : PortPlacement g v}
  {native : Bytecode.NativeConfiguration a} {occ : Bytecode.Occupancy}
  {trace : B.Data → BitTable a} {d : B.Data}

def Decodes (p : PortPlacement g v) (d : B.Data) : Prop :=
  ∀ f ∈ occupiedFamilies g, ∃ x, TableDecodes (pointerReads g f) (p.tables d f) x

def Required (n : Bytecode.NativeConfiguration a) (p : PortPlacement g v)
    (bits : BitTable a) (d : B.Data) :=
  (memoryPlan g).any Read.PortFamily.writes = true ∨
    Read.PortReadsDisjoint (readConfig n) (readHooks n p) bits d

/-- The authenticated data of a single router output. -/
structure MemoryFacts (n : Bytecode.NativeConfiguration a) (p : PortPlacement g v)
    (bits : BitTable a) (records : List Rv64i.StraddleRecord)
    (d : B.Data) (router : RouterClaims a g) : Prop where
  param : ∃ claims : MemoryClaims n p, claims.router = router ∧
    claims.reads.p = (fun i => router.slot (Fin.castLE (by decide) i)) ∧
    (claims.ports, d) ∈ parameterInputLanguage g (pointerReads g) (O := B) p.tables
  compared : Required n p bits d →
    Read.FoldedReadsHold (readConfig n) (readHooks n p) bits d
      (fun i => router.slot (Fin.castLE (by decide) i)) 0
  base : Decodes p d → Required n p bits d → router.values =
    nativeValues n records router.slot router.cycle bits
  corrected : Decodes p d → router.values =
    { nativeValues n records router.slot router.cycle bits with
      ramRead := Router.Cycles.tableAt a
        (Constraints.Run.ramRead a.widths (fieldTable bits) records n.pub)
        (EvalContext.slice router.slot 0 6) router.cycle -
        Read.correction (readConfig n) (readHooks n p) bits d (EvalContext.slice router.slot 0 6) *
        Router.Cycles.tableAt a (Read.protectedResidual (readConfig n) bits)
          (EvalContext.slice router.slot 0 6) router.cycle }
  advice : n.configuration.adv = true → router.advice =
    EvalContext.mleAt router.cycle (Tables.fetch a.widths (fieldTable bits) (Bytecode.adviceRowTable n))
  increment : g.occupied .load = true → router.increment =
    Router.Cycles.tableAt a (Tables.incTable (fieldTable bits))
      (EvalContext.slice router.slot 0 6) router.cycle
  shared : ChunksOneHot a.widths (fieldTable bits) → ∀ cells, router.cells = some cells →
    cells.code = EvalContext.mleAt router.cycle (Tables.fetch a.widths (fieldTable bits)
      (Bytecode.straddleRowTable n)) ∧
    cells.address = EvalContext.mleAt router.cycle (fun j =>
      addressValue a.widths (EvalContext.slice router.slot 0 6) (bits j))

end BinaryJoltQed.Piop.Composition.Configured
