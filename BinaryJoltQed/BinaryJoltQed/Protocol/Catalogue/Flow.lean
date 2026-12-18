import BinaryJoltQed.Protocol.Catalogue.Batches

/-!
# Claim flow

The flow of openings between the base-path members, computed from the batch lists of
`Protocol/Catalogue/Batches.lean`. A member produces the openings that its output expression
mentions and consumes the openings that its input expression mentions. `producer` finds the member
that produces an opening and `edges` lists every (producer, consumer, opening) triple.

The openings at the ends of the flow fall into five classes, each a function of the batch list:
openings that members consume but no member produces (class 1), produced openings that a member
lists as the aliased side of one of its `aliases` (class 2), and the other produced openings that
no member consumes (classes 3 to 5). On an arbitrary batch list class 2 is filtered only for
production. `aliasesWellFormed` adds that no member consumes an aliased output and that some member
produces the canonical side of every alias, and `Tests/Protocol/Flow.lean` checks it at the sample
layouts.

1. `externalInputs`: consumed but produced by no member. On the base path this is
   `⟨.virtual .ramInitialImage, .imageInitEval⟩`, which the verifier computes from the public image
   because `memory.image` runs only in committed mode.
2. `aliasedOutputs`: produced openings that a member lists as the aliased side of its `aliases`;
   the verifier checks them equal to their canonical opening instead of passing them on.
3. `staticOpenings`: outputs of static polynomials, which the verifier evaluates from public
   data (the `StaticPolynomial.bytecodeColumn` openings of `bytecodeReadAddress`).
4. `projectedOpenings`: outputs of virtual polynomials that no member consumes (the chunk and
   mirror openings of `bytecodeReadCycle`, `ramRaProduct` and `chunkMirror`), which the verifier
   checks as affine projections of the committed row.
5. `committedOpenings`: outputs of committed polynomials that no member consumes, the openings
   that reach the commitment (the `CommittedPolynomial.column` openings of `bitsReduction`).

Classes 3 to 5 split the unconsumed, unaliased outputs by the class of the opened polynomial.
Every function here takes the batch list: applied to `batches logT widths`, each is a function of
the trace exponent and the chunk widths. `Tests/Protocol/Flow.lean` compares them with Rust at the
sample layouts.
-/

namespace BinaryJoltQed.Protocol.Flow

/-- The members of `bs` in wire order, each with the index of its batch. -/
def indexedMembers (bs : List Batch) : List (Nat × Member) :=
  bs.zipIdx.flatMap fun (b, i) => b.members.map fun m => (i, m)

/-- The openings that member `m` produces: those its output expression mentions, in first-use
order. -/
def Member.produces (m : Member) : List OpeningId := m.output.openings

/-- The openings that member `m` consumes: those its input expression mentions, in first-use
order. -/
def Member.consumes (m : Member) : List OpeningId := m.input.openings

/-- Each opening mention of an output expression of `bs`, in wire order, with the batch index
and relation of the member it belongs to. `producer` reads it; the functions below build it once
and look openings up in it with `lookupProducer`. -/
def producerTable (bs : List Batch) : List (OpeningId × (Nat × RelationId)) :=
  (indexedMembers bs).flatMap fun im =>
    (im.2.output.terms.flatMap fun t => t.factors.filterMap Source.opening?).map
      fun o => (o, (im.1, im.2.relation))

/-- The first entry of a `producerTable` for the opening `o`. -/
def lookupProducer (table : List (OpeningId × (Nat × RelationId))) (o : OpeningId) :
    Option (Nat × RelationId) :=
  (table.find? fun entry => entry.1 == o).map Prod.snd

/-- The batch index and relation of the first member, in wire order, whose output expression
mentions `o`, or `none` if no member of `bs` produces `o`. -/
def producer (bs : List Batch) (o : OpeningId) : Option (Nat × RelationId) :=
  lookupProducer (producerTable bs) o

/-- One edge of the claim flow: the member that produces `opening` and a member that consumes
it, each given by its batch index and relation. -/
structure Edge where
  /-- The batch index and relation of the producing member. -/
  producer : Nat × RelationId
  /-- The batch index and relation of the consuming member. -/
  consumer : Nat × RelationId
  /-- The opening passed from the producer to the consumer. -/
  opening : OpeningId
  deriving DecidableEq, Repr

/-- The (producer, consumer, opening) triples of `bs`: for each member in wire order and each
opening it consumes that some member produces, one edge. -/
def edges (bs : List Batch) : List Edge :=
  let table := producerTable bs
  (indexedMembers bs).flatMap fun im =>
    (Member.consumes im.2).filterMap fun o =>
      (lookupProducer table o).map fun p => ⟨p, (im.1, im.2.relation), o⟩

/-- Every opening that some member of `bs` consumes, without repeats, in wire order. -/
def consumedOpenings (bs : List Batch) : List OpeningId :=
  ((indexedMembers bs).flatMap fun im => Member.consumes im.2).eraseDups

/-- Every opening that some member of `bs` produces, without repeats, in wire order. -/
def producedOpenings (bs : List Batch) : List OpeningId :=
  ((indexedMembers bs).flatMap fun im => Member.produces im.2).eraseDups

/-- Class 1: the openings that some member consumes and no member produces. -/
def externalInputs (bs : List Batch) : List OpeningId :=
  let table := producerTable bs
  (consumedOpenings bs).filter fun o => (lookupProducer table o).isNone

/-- Class 2: the produced openings that some member lists as the aliased side of one of its
`aliases`, without repeats. An alias whose aliased side no
member produces is left out. -/
def aliasedOutputs (bs : List Batch) : List OpeningId :=
  let table := producerTable bs
  (((indexedMembers bs).flatMap fun im => im.2.aliases.map Prod.fst).eraseDups).filter
    fun o => (lookupProducer table o).isSome

/-- The produced openings that no member consumes and that are not aliased outputs: the
openings that classes 3 to 5 split by polynomial class. -/
def danglingOutputs (bs : List Batch) : List OpeningId :=
  let consumed := consumedOpenings bs
  let aliased := aliasedOutputs bs
  (producedOpenings bs).filter fun o => !consumed.contains o && !aliased.contains o

/-- Whether `p` is a static polynomial. -/
def PolynomialId.isStatic : PolynomialId → Bool
  | .committed _ => false
  | .virtual _ => false
  | .static _ => true

/-- Whether `p` is a virtual polynomial. -/
def PolynomialId.isVirtual : PolynomialId → Bool
  | .committed _ => false
  | .virtual _ => true
  | .static _ => false

/-- Whether `p` is a committed polynomial. -/
def PolynomialId.isCommitted : PolynomialId → Bool
  | .committed _ => true
  | .virtual _ => false
  | .static _ => false

/-- Class 3: the unconsumed, unaliased outputs of static polynomials, which the verifier
evaluates from public data. -/
def staticOpenings (bs : List Batch) : List OpeningId :=
  (danglingOutputs bs).filter fun o => PolynomialId.isStatic o.polynomial

/-- Class 4: the unconsumed, unaliased outputs of virtual polynomials, which the verifier checks
as affine projections of the committed row. -/
def projectedOpenings (bs : List Batch) : List OpeningId :=
  (danglingOutputs bs).filter fun o => PolynomialId.isVirtual o.polynomial

/-- Class 5: the unconsumed, unaliased outputs of committed polynomials, the openings that reach
the commitment. -/
def committedOpenings (bs : List Batch) : List OpeningId :=
  (danglingOutputs bs).filter fun o => PolynomialId.isCommitted o.polynomial

/-! ## Checks on a batch list -/

/-- Every opening that a member consumes is either an external input or produced by a member of
an earlier batch. -/
def consumedFromEarlierBatches (bs : List Batch) : Bool :=
  let table := producerTable bs
  let external := externalInputs bs
  (indexedMembers bs).all fun im =>
    (Member.consumes im.2).all fun o =>
      external.contains o ||
        match lookupProducer table o with
        | some (i, _) => decide (i < im.1)
        | none => false

/-- No member consumes an opening that its own output expression mentions. -/
def noSelfConsumption (bs : List Batch) : Bool :=
  (indexedMembers bs).all fun im =>
    (Member.consumes im.2).all fun o => !(Member.produces im.2).contains o

/-- Every produced opening names its producer: the relation field of the opening is the relation
of the member that `producer` finds. -/
def producerMatchesRelation (bs : List Batch) : Bool :=
  let table := producerTable bs
  (producedOpenings bs).all fun o => (lookupProducer table o).map Prod.snd == some o.relation

/-- No aliased output is consumed, and every alias's canonical side is produced by some member. -/
def aliasesWellFormed (bs : List Batch) : Bool :=
  let table := producerTable bs
  let consumed := consumedOpenings bs
  (aliasedOutputs bs).all (fun o => !consumed.contains o) &&
    (indexedMembers bs).all fun im =>
      im.2.aliases.all fun a => (lookupProducer table a.2).isSome

/-- The three polynomial classes cover every unconsumed, unaliased output. -/
def danglingClassified (bs : List Batch) : Bool :=
  (danglingOutputs bs).length ==
    (staticOpenings bs).length + (projectedOpenings bs).length + (committedOpenings bs).length

/-- The `CommittedPolynomial.column i` openings of `bitsReduction` for `i < columns`, in column
order. -/
def bitsReductionColumns (columns : Nat) : List OpeningId :=
  (List.range columns).map fun i => ⟨.committed (.column i), .bitsReduction⟩

end BinaryJoltQed.Protocol.Flow
