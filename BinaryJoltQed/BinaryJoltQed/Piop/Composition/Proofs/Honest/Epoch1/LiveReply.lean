import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.Commitment
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ForwardResponses
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ActualGather

/-!
# Crossing replies from the current oracle data

One prover reads the cycle pointers at the send, after the point draw. The
verifier follows the supplied message even on rejection. A preceding load
receives a separate triple. The final family hands its checked fields to the
grouped slot batch, keeping the incoming check flag and the entire outcome.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.Commitment

open Interactive Interaction OracleComp Verifier Verifier.Transcript
open Spec.Epoch1 (Instance Shape PlacedHeader)
open Straddle (Family ValueFields)
open CrossingRegistration
open CrossingRegistration.FinalGather (History)
open VirtualOperands (ExitShape)
open private CrossingRegistration.draw_child CrossingRegistration.send_child from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.ForwardResponses

variable {B out : OracleBundle} {a : Admitted} {v : Reduce.Cycles.TableView a B}
    {Y : Type} {tail : OracleProtocolSpec} {d : B.Data} {rs : List Rv64i.StraddleRecord}

/-- One encoding supplies the reader on the sent pair and on every extension
whose projection is that pair. -/
theorem Committed.liveReads {s : Shape} {i : Instance s} {sent : (Bundle s).Data}
    (h : Committed i sent) :
    let r := reader i
    ∃ records : List Rv64i.StraddleRecord,
      LiveReads (r.placement (B := Bundle s) (original s).f) r.program sent records ∧
      ∀ (ext : OracleBundle) (get : OracleMap ext (Bundle s)) (x : ext.Data), get.f x = sent →
        LiveReads (r.placement (B := ext) ((original s).f ∘ get.f)) r.program x records := by
  obtain ⟨_, xs, _, _, _, _, _, _, initial, extensions⟩ := h.encoding
  exact ⟨xs, initial.2, fun ext get x eq => (extensions ext get x eq).2⟩

variable (p : Placement v) (n : Memory.Bytecode.NativeConfiguration a)

/-- The same datum supplies the pointers, both old words, the source and the
committed store bits.
`crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::fold_tiles` -/
def liveMessage (f : Family) (x : Point p.frame f) (data : B.Data) : Message f :=
  honest p (Placed.sources p n data) f x data

/-- The values before serialization, including the store's fourth field. -/
def replyFields (f : Family) (x : Point p.frame f) (data : B.Data) : ValueFields F128 :=
  Straddle.trueFields a.logT (shape p.frame f) (Placed.witness p n data f)
    (records x) (theta x)

section Send

variable (f : Family) (q : Message f → OracleProtocolSpec)
    (k : Point p.frame f → (m : Message f) → Script B out Y (q m))

/-- The continuation type is determined by the vector actually sent.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
def reply : Script B out Y (OracleProtocolSpec.challenge (Point p.frame f)
    (OracleProtocolSpec.message (Message f) q)) :=
  Choreo.challenge (Point p.frame f) fun x =>
    Choreo.send (P' := fun _ => Unit) (Message f)
      (fun w data => pure ⟨liveMessage p n f x data, w⟩) (k x)

/-- Expose the sampled point and the exact child of every supported run.
The check flag may already be false, and the child may itself reject. -/
theorem reply_forward (hr : LiveReads p n d rs) (ok : Bool) :
    ∀ obs ∈ support ((reply p n f q k).jointRunAux () d ok),
      ∃ x, ∃ child ∈ support ((k x (liveMessage p n f x d)).jointRunAux () d ok),
        obs = ⟨⟨x, liveMessage p n f x d, child.1⟩, child.2⟩ ∧
        decode f (liveMessage p n f x d) = some (replyFields p n f x d) := by
  intro obs run
  let sendAt : Point p.frame f → Script B out Y (OracleProtocolSpec.message (Message f) q) :=
    fun x => Choreo.send (P' := fun _ => Unit) (Message f)
      (fun w data => pure ⟨liveMessage p n f x data, w⟩) (k x)
  obtain ⟨x, afterPoint, sent, rfl⟩ := CrossingRegistration.draw_child sendAt d ok obs run
  obtain ⟨child, supported, rfl⟩ := CrossingRegistration.send_child (spec := q)
    (liveMessage p n f x) (k x) d ok afterPoint sent
  exact ⟨x, child, supported, rfl, (hr.response f x).1⟩

/-- For every transcript the public evaluation agrees with a fixed-source
sender, including all checks, the result and output oracle data. -/
theorem reply_eval (src : Sources B) (data : B.Data)
    (tr : OracleTranscript (OracleProtocolSpec.challenge (Point p.frame f)
      (OracleProtocolSpec.message (Message f) q))) :
    let fixed : Script B out Y (OracleProtocolSpec.challenge (Point p.frame f)
        (OracleProtocolSpec.message (Message f) q)) :=
      Choreo.challenge (Point p.frame f) fun x =>
        Choreo.send (P' := fun _ => Unit) (Message f)
          (fun w bits => pure ⟨honest p src f x bits, w⟩) (k x)
    (reply p n f q k).eval data tr = fixed.eval data tr := by
  intro fixed
  obtain ⟨x, m, t⟩ := tr
  calc
    _ = (k x m).eval data t := rfl
    _ = fixed.eval data ⟨x, m, t⟩ := rfl

end Send

/-- Reindex only the unread child transcript by the decoder equality. -/
def branchTranscript (q : Option (ValueFields F128) → OracleProtocolSpec)
    {actual answer : Option (ValueFields F128)} (eq : actual = answer)
    (t : OracleTranscript (q answer)) : OracleTranscript (q actual) := by
  cases eq
  exact t

section Checked

variable (f : Family) (q : Option (ValueFields F128) → OracleProtocolSpec)
    (k : Point p.frame f → (m : Message f) → (answer : Option (ValueFields F128)) →
      decode f m = answer → Script B out Y (q answer))

private theorem branch_support {actual answer : Option (ValueFields F128)}
    (child : (y : Option (ValueFields F128)) → actual = y → Script B out Y (q y))
    (eq : actual = answer) (data : B.Data) (ok : Bool) :
    ∀ obs ∈ support ((child actual rfl).jointRunAux () data ok),
      ∃ rest ∈ support ((child answer eq).jointRunAux () data ok),
        obs = ⟨branchTranscript q eq rest.1, rest.2⟩ := by
  cases eq
  exact fun obs run => ⟨obs, run, rfl⟩

/-- Select the successful child using the value identity on the current
commitment. Only the type of its transcript changes. -/
private theorem checked_forward (hr : LiveReads p n d rs) (ok : Bool) :
    ∀ obs ∈ support ((reply p n f (fun m => q (decode f m))
      (fun x m => k x m (decode f m) rfl)).jointRunAux () d ok),
      ∃ x, ∃ good : decode f (liveMessage p n f x d) = some (replyFields p n f x d),
        ∃ child ∈ support
            ((k x (liveMessage p n f x d) (some (replyFields p n f x d)) good).jointRunAux () d ok),
          obs = ⟨⟨x, liveMessage p n f x d, branchTranscript q good child.1⟩, child.2⟩ := by
  intro obs run
  obtain ⟨x, afterSend, sent, rfl, good⟩ := reply_forward p n f (fun m => q (decode f m))
    (fun x m => k x m (decode f m) rfl) hr ok obs run
  obtain ⟨child, supported, rfl⟩ :=
    branch_support q (k x (liveMessage p n f x d)) good d ok afterSend sent
  exact ⟨x, good, child, supported, rfl⟩

private theorem checked_eval (x : Point p.frame f) (m : Message f)
    (answer : Option (ValueFields F128)) (eq : decode f m = answer)
    (data : B.Data) (tr : OracleTranscript (q answer)) :
    (reply p n f (fun msg => q (decode f msg)) (fun pt msg => k pt msg (decode f msg) rfl)).eval
      data ⟨x, m, branchTranscript q eq tr⟩ = (k x m answer eq).eval data tr := by
  subst answer
  rfl

end Checked

section Triple

variable (f : Family) (stop : Script B out Y OracleProtocolSpec.done)
    (next : Sample p.frame f → Script B out Y tail)

/-- A nonclosing family draws its own trace, low and high coefficients. -/
def tripleReply : Script B out Y (oneSpec p.frame f tail) :=
  reply p n f (fun m => afterSpec tail (decode f m))
    (fun x m => afterMessage stop next x m (decode f m) rfl)

/-- The verifier is exactly the existing single-family verifier, for every
public wiring and including messages which fail decoding. -/
theorem tripleReply_eval (src : Sources B) (data : B.Data)
    (tr : OracleTranscript (oneSpec p.frame f tail)) :
    (tripleReply p n f stop next).eval data tr = (one p src f stop next).eval data tr :=
  reply_eval p n f (fun m => afterSpec tail (decode f m))
    (fun x m => afterMessage stop next x m (decode f m) rfl) src data tr

/-- The sample passed to the next family retains the actual point, values
and independently drawn triple. The suffix supports the original outcome. -/
theorem tripleReply_forward (hr : LiveReads p n d rs) (ok : Bool) :
    ∀ obs ∈ support ((tripleReply p n f stop next).jointRunAux () d ok),
      ∃ x, ∃ good : decode f (liveMessage p n f x d) = some (replyFields p n f x d),
        ∃ c : ActualGather.Triple,
          ∃ child ∈ support
            ((next ⟨x, liveMessage p n f x d, replyFields p n f x d, good, c⟩).jointRunAux () d ok),
          obs = ⟨⟨x, liveMessage p n f x d,
            branchTranscript (afterSpec tail) good ⟨c, child.1⟩⟩, child.2⟩ := by
  intro obs run
  obtain ⟨x, good, afterSend, sent, rfl⟩ :=
    checked_forward p n f (afterSpec tail) (afterMessage stop next) hr ok obs run
  let resume := fun c : ActualGather.Triple =>
    next ⟨x, liveMessage p n f x d, replyFields p n f x d, good, c⟩
  obtain ⟨c, child, supported, rfl⟩ :=
    CrossingRegistration.draw_child resume d ok afterSend sent
  exact ⟨x, good, c, child, supported, rfl⟩

end Triple

/-- Public inputs to the closing slot batch. The fixed route is used by
registration only. It does not select the response of the live prover. -/
structure Closing (p : Placement v) where
  first : Earlier p.frame B a.logT
  route : Family → ℕ → ℕ
  routing : Router.Slots.NativeRouting ⟨a.logT⟩ B
  input : Router.Slots.Input ⟨a.logT⟩

/-- A failed vector ends the exchange. On success the last triple and lane
pair share the five-field draw, followed by the separate slot mix.
`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::straddle_gather` -/
def closingChild (e : ExitShape) (tail : OracleProtocolSpec) :
    Option (ValueFields F128) → OracleProtocolSpec
  | none => OracleProtocolSpec.done
  | some _ => ActualGather.together e tail

def closingSpec (frame : PlacedHeader) (f : Family) (tail : OracleProtocolSpec) :
    OracleProtocolSpec :=
  OracleProtocolSpec.challenge (Point frame f)
    (OracleProtocolSpec.message (Message f) fun m =>
      closingChild (families frame).exitShape tail (decode f m))

@[reducible] def closingUniform (e : ExitShape) (tail : OracleProtocolSpec)
    [u : Choreo.HasUniformChallenges tail] :
    (answer : Option (ValueFields F128)) → Choreo.HasUniformChallenges (closingChild e tail answer)
  | none => Choreo.HasUniformChallenges.done
  | some _ =>
    @Choreo.HasUniformChallenges.append (FinalGather.groupedSpec e) (fun _ => tail)
      (@Choreo.HasUniformChallenges.challenge ActualGather.Five inferInstance _
        (@Choreo.HasUniformChallenges.append (Router.Slots.Virtual.prefixProtocolSpec e)
          (fun _ => OracleProtocolSpec.done) inferInstance (fun _ => Choreo.HasUniformChallenges.done)))
      (fun _ => u)

@[reducible] instance closingSpecUniform (frame : PlacedHeader) (f : Family)
    (tail : OracleProtocolSpec) [Choreo.HasUniformChallenges tail] :
    Choreo.HasUniformChallenges (closingSpec frame f tail) :=
  @Choreo.HasUniformChallenges.challenge (Point frame f) inferInstance _ <|
    @Choreo.HasUniformChallenges.message (Message f)
      (fun m => closingChild (families frame).exitShape tail (decode f m))
      (fun m => closingUniform (families frame).exitShape tail (decode f m))

variable (ctx : Closing p) {f : Family} (history : History p.frame f)

/-- Construct the last registration from the received vector before drawing
any of its coefficients. The history may already contain a checked load. -/
def decodedReply (x : Point p.frame f) (m : Message f) (sent : ValueFields F128)
    (checked : decode f m = some sent) : ActualGather.Decoded p f :=
  ⟨n, ctx.first, ctx.route, history, ctx.routing, ctx.input, x, m, sent, checked⟩

variable (stop : Script B out Y OracleProtocolSpec.done)
    (next : Selections p.frame → ActualGather.Result p → Script B out Y tail)

/-- Check before drawing. Only a successful message enters the real slot batch.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
def afterClosing (x : Point p.frame f) (m : Message f) :
    (answer : Option (ValueFields F128)) → decode f m = answer →
      Script B out Y (closingChild (ActualGather.exitOf p) tail answer)
  | none, _ => Choreo.check "misaligned value identity" false stop
  | some sent, checked =>
    (decodedReply p n ctx history x m sent checked).retained next

/-- The last family can be a load, a lone store or a store following a load.
Reservation, including idle capacity, is encoded by the history. -/
def closingReply : Script B out Y (closingSpec p.frame f tail) :=
  reply p n f (fun m => closingChild (ActualGather.exitOf p) tail (decode f m))
    (fun x m => afterClosing p n ctx history stop next x m (decode f m) rfl)

/-- Every supported closing reply reaches the retained continuation on these
same data. This is a support statement before the slot checks. -/
theorem closingReply_forward (hr : LiveReads p n d rs) (ok : Bool) :
    ∀ obs ∈ support ((closingReply p n ctx history stop next).jointRunAux () d ok),
      ∃ x, ∃ good : decode f (liveMessage p n f x d) = some (replyFields p n f x d),
        let u := decodedReply p n ctx history x (liveMessage p n f x d) (replyFields p n f x d) good
        ∃ child ∈ support ((u.retained next).jointRunAux () d ok),
          obs = ⟨⟨x, liveMessage p n f x d,
            branchTranscript (closingChild (ActualGather.exitOf p) tail) good child.1⟩, child.2⟩ :=
  checked_forward p n f (closingChild (ActualGather.exitOf p) tail)
    (afterClosing p n ctx history stop next) hr ok

/-- Rejection has no triple, lane pair or suffix. Keep the stop result and
output oracles and prepend the failing check. -/
theorem closingReply_reject (x : Point p.frame f) (m : Message f) (bad : decode f m = none)
    (data : B.Data) :
    let tr := branchTranscript (closingChild (ActualGather.exitOf p) tail) bad ⟨⟩
    let run := (closingReply p n ctx history stop next).eval data ⟨x, m, tr⟩
    run = (Choreo.check "misaligned value identity" false stop).eval data ⟨⟩ ∧
      run.1.all Choreo.VerifierCheck.holds = false := by
  intro tr run
  have eq : run = (Choreo.check "misaligned value identity" false stop).eval data ⟨⟩ :=
    checked_eval p n f (closingChild (ActualGather.exitOf p) tail)
      (afterClosing p n ctx history stop next) x m none bad data ⟨⟩
  exact ⟨eq, by rewrite [eq]; rfl⟩

/-- Expand the five fields in order. Even when a later check fails, the split
and grouped scripts produce identical checks, result and oracle data. -/
theorem closingReply_eval (x : Point p.frame f) (m : Message f) (sent : ValueFields F128)
    (checked : decode f m = some sent) (data : B.Data)
    (tr : OracleTranscript (ActualGather.together (ActualGather.exitOf p) tail)) :
    let u := decodedReply p n ctx history x m sent checked
    (closingReply p n ctx history stop next).eval data
        ⟨x, m, branchTranscript (closingChild (ActualGather.exitOf p) tail) checked tr⟩ =
      (u.original stop next).eval data (ActualGather.expand (ActualGather.exitOf p) tail tr) := by
  intro u
  exact (checked_eval p n f (closingChild (ActualGather.exitOf p) tail)
    (afterClosing p n ctx history stop next) x m (some sent) checked data tr).trans
      (u.evaluation stop next data tr).symm

open private CrossingRegistration.live_increment from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.HonestSelections

/-- An idle store still sends four fields when reserved. Its increment is zero
because the entire allocated prefix is padding. -/
theorem idle_store (hr : LiveReads p n d rs) (idle : (p.frame.census .store).live = 0)
    (x : Point p.frame .store) :
    liveMessage p n .store x d ⟨3, by decide⟩ = 0 := by
  have sum := CrossingRegistration.live_increment p n d x
    (fun g high _ bit _ => hr.equations.2.2.2 g high bit)
  rw [idle, Finset.range_zero, Finset.sum_empty] at sum
  exact sum

/-- A lone store goes directly to the grouped close. No load point or
standalone coefficient draw precedes it, even for an idle store. -/
theorem storeOnly_forward (load : p.frame.ranks .load = 0) (store : p.frame.ranks .store ≠ 0)
    (hr : LiveReads p n d rs) (ok : Bool) :
    ∀ obs ∈ support ((closingReply p n ctx (.storeOnly load store) stop next).jointRunAux () d ok),
      ∃ x, ∃ good : decode .store (liveMessage p n .store x d) = some (replyFields p n .store x d),
        let u := decodedReply p n ctx (.storeOnly load store) x (liveMessage p n .store x d)
          (replyFields p n .store x d) good
        ((p.frame.census .store).live = 0 → u.msg ⟨3, by decide⟩ = 0) ∧
        ∃ child ∈ support ((u.retained next).jointRunAux () d ok),
          obs = ⟨⟨x, u.msg, branchTranscript (closingChild (ActualGather.exitOf p) tail)
            good child.1⟩, child.2⟩ := by
  intro obs run
  obtain ⟨x, good, child, supported, eq⟩ :=
    closingReply_forward p n ctx (.storeOnly load store) stop next hr ok obs run
  exact ⟨x, good, fun idle => idle_store p n hr idle x, child, supported, eq⟩

/-- Both reservations use the same reader. The load's checked sample becomes
the store's prior history, with only the store closing the slot batch.
`crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::Run::queue` -/
def bothReplies (load : p.frame.ranks .load ≠ 0) (store : p.frame.ranks .store ≠ 0) :
    Script B out Y (oneSpec p.frame .load (closingSpec p.frame .store tail)) :=
  tripleReply p n .load stop fun prior =>
    closingReply p n ctx (.both load store prior) stop next

/-- Read the two messages and the intervening triple from one supported
transcript. The residual play is that of the grouped store continuation. -/
theorem bothReplies_forward (load : p.frame.ranks .load ≠ 0) (store : p.frame.ranks .store ≠ 0)
    (hr : LiveReads p n d rs) (ok : Bool) :
    ∀ obs ∈ support ((bothReplies p n ctx stop next load store).jointRunAux () d ok),
      ∃ x, ∃ hl : decode .load (liveMessage p n .load x d) = some (replyFields p n .load x d),
      ∃ c : ActualGather.Triple,
        let prior : Sample p.frame .load :=
          ⟨x, liveMessage p n .load x d, replyFields p n .load x d, hl, c⟩
        ∃ y, ∃ hs : decode .store (liveMessage p n .store y d) = some (replyFields p n .store y d),
          let u := decodedReply p n ctx (.both load store prior) y (liveMessage p n .store y d)
            (replyFields p n .store y d) hs
          ∃ child ∈ support ((u.retained next).jointRunAux () d ok),
            obs = ⟨⟨x, prior.message,
              branchTranscript (afterSpec (closingSpec p.frame .store tail)) hl
                ⟨c, y, u.msg, branchTranscript (closingChild (ActualGather.exitOf p) tail)
                  hs child.1⟩⟩, child.2⟩ := by
  intro obs run
  let resume := fun prior : Sample p.frame .load =>
    closingReply p n ctx (.both load store prior) stop next
  obtain ⟨x, hl, c, middle, storeRun, rfl⟩ :=
    tripleReply_forward p n .load stop resume hr ok obs run
  let prior : Sample p.frame .load :=
    ⟨x, liveMessage p n .load x d, replyFields p n .load x d, hl, c⟩
  obtain ⟨y, hs, child, supported, rfl⟩ :=
    closingReply_forward p n ctx (.both load store prior) stop next hr ok middle storeRun
  exact ⟨x, hl, c, y, hs, child, supported, rfl⟩

end BinaryJoltQed.Piop.Composition.Epoch1.Commitment
