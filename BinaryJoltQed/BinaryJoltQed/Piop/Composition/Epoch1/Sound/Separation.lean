import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ProjectedRead
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ResumedStore

/-!
# Read separation on the selected store branch

A passing memory batch need not imply read separation (`MemoryCarry.Separated`). The selected
store branch does not need it. Separation instead follows from three conjuncts of the sheet
relation: the key links, the one-hot chunks and the lane rows. Other batches test each of them.
This module explains why and states the selected store continuation without separation.

## Result

A passing memory read does not imply read separation. The verifier cannot charge that
failure to the protection draw either. The selected store branch does not need separation,
however. Every selected store plan has a port writer. With a writer, the verifier uses the
protection draw to test the overlap of virtual reads with native increments as one folded sum.
That folded test suffices for every later step of the branch.

## What the protection draw tests

The RAM read member opens the protected state
$Z(k, j) = M_j(k) + \gamma\, C(k)\, \mathrm{Store}_j\, \mathrm{Inc}_j$, where $C$ is the
protected-word mask. A virtual reader at word $k$ and cycle $j$ reads $Z$, not $M$. Its read
therefore carries the extra term $\gamma\, C(k)\, \mathrm{Store}_j\, \mathrm{Inc}_j$. Over all
readers, with the fold $f$ and the bridge weights, the extra terms add up to $\gamma f E$, where
$E = \sum_{k, j} R(k, j)\, C(k)\, \mathrm{Store}_j\, \widetilde{\mathrm{Inc}}_j(p)$.
Here $R(k, j)$ is the weighted read share of the records at word $k$ and cycle $j$. The bit point
$p$ was drawn earlier.

With a writer, the verifier draws $(q, \gamma, f)$ after the bridge target is fixed. The read
identity then has the form $A + f D + \gamma\,(W(q) + f E) = 0$. Here $A$ is the error of the RAM
read claim, $D$ the error of the virtual target, and $W$ the writer residual. If $E \neq 0$, the
identity holds with probability at most $2/|F|$. `ProjectedRead.checked_writer` proves this
within `Memory.Read.protectionError`. If $E = 0$ for every draw (`ProjectedRead.ZeroOverlap`),
the RAM claim and the folded port reads hold (`ProjectedRead.Reads`).

## Why the test does not give separation

`MemoryCarry.Separated` asks $R(k, j)\, \mathrm{Store}_j\, \mathrm{Inc}_j(b) = 0$ at every word,
cycle and bit $b$. The test sees one scalar per fold, weighted by $C(k)$ and folded at $p$. The
following transcript passes the memory batch with overlap:

1. An occupied store crossing record has cycle pointer $j$ and base word $k$.
   The words $k$ and $k + 1$ lie outside the protected words.
2. The native row at cycle $j$ is an aligned `sd` with a nonzero increment.
3. The prover computes every memory read and value message honestly from these sheets.

Then $R(k, j) \neq 0$ and $\mathrm{Store}_j\, \mathrm{Inc}_j \neq 0$.
Separation therefore fails. Since $C(k) = C(k + 1) = 0$, $E = 0$ for every draw. The RAM
history with both writes is well defined. Every check of the read and value batches therefore
holds with probability one. At a protected word, $E$ can still vanish by cancellation between
records. Only the earlier bridge weights and
$p$ bound that event, not the protection draw.

## Where separation comes from

Separation is a pointwise property of the sheets. `CrossingRegistration.portReadsDisjoint_of_keys`
derives it from one-hot chunks, the lane rows and the key links. `MemoryCarry.support_of_keys`
restates this at the original sheets. All three premises are conjuncts of
`SheetExtraction.identitiesRelation`, and other batches test them. These are the outer lane
relation, the straddle key link of the cycle router and the one-hot test. The transcript above
fails the key link, since an aligned `sd` does not straddle. For a straddling store, the lane
relation forces a zero native increment. No Rust check is missing.

## Why the store branch does not need separation

`ProjectedRead.checked_at_sheets` has the conclusion of `MemoryCarry.checked_at_sheets` without
its separation premise. `MemoryCarry.cost` prices both. Hence `ResumedStore.checked_grouped`
holds with `ChunkInputs` in place of `ResumedStore.LiveInputs`. Its proof changes one call in the
private memory step of `ResumedStore`.

## Plans without a writer

For a plan with load records and no writer, the verifier prices the protection draw at
$1/|F|$. With overlap, its read identity is bilinear in $(\gamma, f)$. If a native store also
changes a protected word, the identity can hold with probability near $2/|F|$.
`ProjectedRead.checked_reservations` then concludes only the corrected RAM opening of
`Memory.Read.correctionAt`. The uncorrected claim at that price needs `ProjectedRead.ZeroOverlap`,
which separation implies. That proof must take separation from the identities above, each tested
by a separate batch. No statement here covers that branch.

## Main definitions

* `ChunkInputs`: the one-hot trace chunks of a selected store plan.

## Main results

* `checked_grouped_without_separation`: the grouped store closing, checked without read separation.

## References

* `crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw`
* `crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::groups`
* `crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members`
* `crates/binary-jolt-arith/src/decode.rs::store_form_for`
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.Separation

open Interactive Interaction OracleComp PFunctor FreeM Verifier Verifier.Transcript
open Hosted Sumcheck Router.Cycles Ledger Ledger.Epoch1
open Spec.Epoch1 (Shape Instance)
open Straddle (Family ValueFields)
open Commitment (Bundle reader)
open CrossingRegistration
open CrossingRegistration.AdmittedShape (Auxiliary)
open CrossingRegistration.FinalGather (History)
open CrossingRegistration.ActualGather
open CrossingRegistration.ResumeCycles (placement localTail)
open Router.Slots (Checked)
open Memory.Bytecode.HostComposition (errors)
open ResumedStore (reply callback rate)

variable {s : Shape} (off : s.placement.integer = none) (i : Instance s)

/-- **The trace chunks of a selected store plan are one-hot.** This is the first conjunct of
`ResumedStore.LiveInputs`, without its read separation conjunct.

In Lean, `xs` is the selection that the closing triple produces, and `D` holds the original
sheets in `D.2`. The plan is the resumed cycle plan at the sheet-dependent route. Valid cycle
indicators and good base pointers are premises, as in `ResumedStore.LiveInputs`. On the other
cycles the failure trees of `ResumedStore.invalid` and `GuardBases.checked_bases` apply.

Only the scan argument that recovers the port vector reads these chunks.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::read_memory` -/
def ChunkInputs (D : (Bundle s).Data) (xs : Selections i.frame) : Prop :=
  let d := D.2
  let p := placement i
  let plan := ResumeCycles.plan off i (RunSlots.routeAt i d) xs
  BadCycle.Valid p d → (∀ address, BasePoint i.frame (p.bit d) address) →
    Protocol.ChunksOneHot (reader i).admitted.widths (Memory.Read.readFieldTable (plan.trace d))

variable (aux : Auxiliary) (D : (Bundle s).Data) (tr : OracleTranscript (IndexedOuter.spec s))
    (h : History i.frame .store) (x : Point i.frame .store) (msg : Message .store)
    (sent : ValueFields F128) (ok : decode .store msg = some sent)

open CrossingRegistration.ResumeCycles (memoryTail)
open BinaryDraws (price)
open OpeningRows (memoryRows)
open private CrossingRegistration.ActualGather.NoM.bind_draw from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.GatherApplication

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1200000 in
private theorem memory (z : Five) (v : Result (placement i)) :
    let d := D.2
    let route := RunSlots.routeAt i d
    let u := reply off i D tr h x msg sent ok
    let xs := u.selections (triple z)
    let base := ResumeCycles.plan off i route xs
    BadCycle.Valid (placement i) d → ChunkInputs off i D xs →
      NoM.LiveSuffix base (memoryRows i aux) (NoM.occupied h) route
        (Original.access i.frame (reader i).admitted) xs v d x sent := by
  intro d route u xs base valid need
  let _ : Choreo.HasUniformChallenges (memoryTail i).spec := ⟨(memoryTail i).uniform⟩
  have paid : price (s := (memoryTail i).spec) (memoryRows i aux) = MemoryCarry.cost base :=
    TailBudget.memory_price i aux off route xs
  change NoM.AtLiveMemory base (NoM.occupied h) v d (StoreOpening (placement i) d x sent)
    (withoutInteger base.source base.absent (Original.access i.frame (reader i).admitted))
    (q := (memoryTail i).spec) (MemoryCarry.follows base) (price (memoryRows i aux))
  unfold NoM.AtLiveMemory
  intro stmt ports body r y passed _kept _linked _split _coverage _alpha _ram
  rw [paid]
  by_cases good : ∀ address, BasePoint i.frame ((placement i).bit d) address
  · have cert := ProjectedRead.checked_at_sheets off i xs h d (IndexedOuter.readerTranscript i tr)
      x msg sent ok (triple z) valid good (need valid good) v body passed
    exact cert (MemoryCarry.follows base y)
  · have cert := GuardBases.checked_bases base.source y base.absent d
    exact Router.Slots.Checked.weaken cert (fun all => (good all).elim) (fun _ _ yes => yes)

set_option maxHeartbeats 1200000 in
private theorem selected_checked (z : Five) (v : Result (placement i)) :
    let u := reply off i D tr h x msg sent ok
    let xs := u.selections (triple z)
    ChunkInputs off i D xs →
      @Checked (Original.bundle i.frame) .empty Unit (localTail i).spec ⟨(localTail i).uniform⟩
        (callback off i D tr h xs v) D.2
        ((v, D.2) ∈ Router.Slots.Virtual.outputLanguage u.routing
          (u.gathers (u.sample (triple z))) (exitOf (placement i)) ∧
          StoreOpening (placement i) D.2 x sent)
        (fun _ _ => True) (rate i aux) := by
  intro u xs need
  let _ : Choreo.HasUniformChallenges (localTail i).spec := ⟨(localTail i).uniform⟩
  let route := RunSlots.routeAt i D.2
  let base := ResumeCycles.plan off i route xs
  by_cases valid : BadCycle.Valid (placement i) D.2
  · rw [ResumedStore.resume_eq off i aux D tr h xs v, ResumedStore.rate_eq i aux base]
    exact NoM.checked_live_cycles base (memoryRows i aux) (NoM.occupied h) route
      (Original.access i.frame (reader i).admitted) xs v D.2 x sent
      (memory off i aux D tr h x msg sent ok z v valid need)
  · exact Router.Slots.Checked.weaken (p := (localTail i).spec)
      (ResumedStore.invalid off i aux D tr h xs v valid)
      False.elim (fun _ _ yes => yes)

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1600000 in
/-- **The selected store closing is sound without read separation.** On the grouped closing of a
selected store, the retained continuation protects four facts. They are the slot input with zero
earlier residuals, the zero store discrepancy, the store opening and the zero store residual.
The premise asks only for one-hot trace chunks, and only on passing slot returns.

In Lean, `Checked script d P (fun _ _ => True) err` gives a round-by-round soundness tree. It
starts from `P`, ends at acceptance, and bounds each challenge node by `err`. The conclusion and
the error are those of `ResumedStore.checked_grouped`: the grouped charges, then
`ResumedStore.rate`. The premise replaces `ResumedStore.LiveInputs` by the weaker `ChunkInputs`.

The chunk premise serves the scan argument that recovers the port vector. Read separation is no
premise. Every selected store plan has a port writer. The verifier therefore uses the protection
draw to test the overlap of virtual reads with native increments. `rate` already prices a
nonzero overlap. The theorem discharges the separation part of `ResumedStore.LiveInputs` by
removing it.
Pointwise separation itself does not follow from a passing memory batch. The module documentation
gives a passing transcript with overlap.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw`,
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::groups` -/
theorem checked_grouped_without_separation :
    let u := reply off i D tr h x msg sent ok
    let d := D.2
    let p := placement i
    let pre := h.earlier u.first (Placed.fixed p u.prog u.route)
    let truth := Straddle.trueFields (reader i).admitted.logT (shape i.frame .store)
      (Placed.witness p u.prog d .store) (records x) (theta x)
    let prior := (pre.map fun g => g.residual (reader i).admitted.logT d).sum
    letI : Choreo.HasUniformChallenges (localTail i).spec := ⟨(localTail i).uniform⟩
    (∀ (z : Five) (t : OracleTranscript (Unread (exitOf p))),
      let slot := (u.slots (u.sample (triple z))).eval d ⟨lanes z, t⟩
      (∀ chk ∈ slot.1, chk.holds = true) →
      ChunkInputs off i D (u.selections (triple z))) →
    Checked (u.retained (callback off i D tr h)) d
      (((u.input, d) ∈ Router.Slots.inputLanguage u.routing ∧ prior = 0) ∧
        sent.discrepancy truth = 0 ∧ StoreOpening p d x sent ∧ storeResidual p u.prog d x = 0)
      (fun _ _ => True) (errors (FinalGather.charges .store (exitOf p)) (rate i aux)) := by
  intro u d p pre truth prior
  let _ : Choreo.HasUniformChallenges (localTail i).spec := ⟨(localTail i).uniform⟩
  -- Only routing is taken from this plan. Its two laws precede the closing draw.
  let src := (ResumeCycles.plan off i (RunSlots.routeAt i d) (u.selections 0)).source
  have first := checked_store_closing p d i aux rfl u (Native.placed_initial src)
    (Native.placed_terminal src) (fun _ _ => rfl) (Original.binary i.frame (reader i).admitted d)
  intro chunks
  let need := fun (z : Five) (_ : Result p) => ChunkInputs off i D (u.selections (triple z))
  let data : (Original.bundle i.frame).Data := d
  unfold Decoded.retained
  let mid := fun (y : Five × Result p) (b : (Original.bundle i.frame).Data) =>
    (y.2, b) ∈ Router.Slots.Virtual.outputLanguage u.routing
      (u.gathers (u.sample (triple y.1))) (exitOf p) ∧ StoreOpening p data x sent
  with_reducible
    refine CrossingRegistration.ActualGather.NoM.bind_draw (B := Original.bundle i.frame) (V := Result p)
      (e := exitOf p) (q := (localTail i).spec)
      (fun z => u.slots (u.sample (triple z))) u.grouped
      (fun y => callback off i D tr h (u.selections (triple y.1)) y.2) data
      _ mid (FinalGather.charges .store (exitOf p)) (rate i aux)
      (fun z v => v.claims.laneCoefficients = lanes z ∧
        v.count = (u.gathers (u.sample (triple z))).length)
      need (u.slot_eval data) ?_ ?_ ?_
  · exact first
  · with_reducible exact fun z t passed _ => chunks z t passed
  exact selected_checked off i aux D tr h x msg sent ok

end BinaryJoltQed.Piop.Composition.Epoch1.Separation
