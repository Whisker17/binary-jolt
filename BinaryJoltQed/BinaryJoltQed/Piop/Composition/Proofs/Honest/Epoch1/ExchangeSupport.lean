import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.GroupedSupport
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RunSlots

/-!
# Supported crossing exchanges on the original sheets

The transcript fixes the samples and the slot return passed to cycles. With two
reservations the load triple precedes the store point. Only the closing sample
shares its coefficients with the lane draw. Support retains the cumulative
verdict through the bind, including when it is already false.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.ExchangeSupport

open Interactive Interaction OracleComp PFunctor Verifier Verifier.Transcript
open Spec.Epoch1 (Shape Instance PlacedHeader)
open Straddle (Family)
open Commitment (Closing LiveReads reader liveMessage replyFields decodedReply
  closingSpec closingChild branchTranscript)
open FinalGather (History groupedSpec)
open ActualGather (Five Triple Unread triple lanes exitOf)
open Router.Slots.Virtual (batchProtocolSpec configuredProtocolSpec)
open GroupedSlots (Gs slots resume pull absentSelections)

variable {a : Admitted} {B D : OracleBundle} {v : Reduce.Cycles.TableView a B}
    {q : OracleProtocolSpec} {Y : Type}

/-- The original transcript down to the closing five-field draw. Each decoder
cast uses the checked vector of the selected sample at that very point. -/
inductive Registration (frame : PlacedHeader) (tail : OracleProtocolSpec)
    (tr : OracleTranscript (GroupedSlots.wire frame tail))
    (child : OracleTranscript (ActualGather.together (families frame).exitShape tail)) :
    (f : Family) → History frame f → Sample frame f → Prop where
  | load (l : frame.ranks .load ≠ 0) (s : frame.ranks .store = 0) (last : Sample frame .load)
      (path : pull (GroupedSlots.wire_load frame tail l s) tr =
        ⟨last.point, last.message, branchTranscript (closingChild (families frame).exitShape tail)
          last.checked child⟩) :
      Registration frame tail tr child .load (.loadOnly l s) last
  | store (l : frame.ranks .load = 0) (s : frame.ranks .store ≠ 0) (last : Sample frame .store)
      (path : pull (GroupedSlots.wire_store frame tail l s) tr =
        ⟨last.point, last.message, branchTranscript (closingChild (families frame).exitShape tail)
          last.checked child⟩) :
      Registration frame tail tr child .store (.storeOnly l s) last
  | both (l : frame.ranks .load ≠ 0) (s : frame.ranks .store ≠ 0)
      (prior : Sample frame .load) (last : Sample frame .store)
      (path : pull (GroupedSlots.wire_both frame tail l s) tr =
        ⟨prior.point, prior.message, branchTranscript (afterSpec (closingSpec frame .store tail))
          prior.checked ⟨prior.coefficients, last.point, last.message,
            branchTranscript (closingChild (families frame).exitShape tail) last.checked child⟩⟩) :
      Registration frame tail tr child .store (.both l s prior) last

variable (p : Placement v) (n : Memory.Bytecode.NativeConfiguration a)

/-- Both the sent vector and its decoded fields come from the same sheets. -/
def Answers (d : B.Data) (f : Family) (sample : Option (Sample p.frame f)) : Prop :=
  ∀ x ∈ sample.toList,
    x.message = liveMessage p n f x.point d ∧ x.sent = replyFields p n f x.point d

/-- An idle reserved store still sends a fourth field. -/
def Replies (d : B.Data) (xs : Selections p.frame) : Prop :=
  Answers p n d .load xs.load.sample ∧ Answers p n d .store xs.store.sample ∧
    ∀ x ∈ xs.store.sample.toList, (p.frame.census .store).live = 0 → x.message ⟨3, by decide⟩ = 0

private theorem absent (d : B.Data) (f : Family) : Answers p n d f none := by
  simp [Answers]

private theorem present (d : B.Data) (f : Family) (x : Point p.frame f)
    (good : decode f (liveMessage p n f x d) = some (replyFields p n f x d)) (coeff : Triple) :
    Answers p n d f (some ⟨x, liveMessage p n f x d, replyFields p n f x d, good, coeff⟩) := by
  intro y hy
  let sample : Sample p.frame f :=
    ⟨x, liveMessage p n f x d, replyFields p n f x d, good, coeff⟩
  change y ∈ [sample] at hy
  rewrite [List.mem_singleton.mp hy]
  exact ⟨rfl, rfl⟩

private theorem no_store :
    ∀ x ∈ ([] : List (Sample p.frame .store)),
      (p.frame.census .store).live = 0 → x.message ⟨3, by decide⟩ = 0 := by
  simp

private theorem idle_field (sample : Sample p.frame .store)
    (idle : (p.frame.census .store).live = 0 → sample.message ⟨3, by decide⟩ = 0) :
    ∀ x ∈ (some sample).toList,
      (p.frame.census .store).live = 0 → x.message ⟨3, by decide⟩ = 0 := by
  intro x hx
  change x ∈ [sample] at hx
  rewrite [List.mem_singleton.mp hx]
  exact idle

variable (c : Closing p)

abbrev slotSpec (xs : Selections p.frame) :=
  configuredProtocolSpec (exitOf p) (Gs p n c xs)

/-- Without crossings the slot and tail transcripts append directly. Otherwise
the same unread transcript follows the five-vector in the exchange and the lane
pair in the slot projection. The virtual return and its verdict travel together. -/
def Branch (d : B.Data) (ok : Bool) (tr : OracleTranscript (GroupedSlots.wire p.frame q))
    (rest : OracleTranscript q) (xs : Selections p.frame)
    (slot : OracleTranscript (slotSpec p n c xs))
    (value : SlotResult a p.frame (Gs p n c xs)) (passed : Bool) : Prop :=
  (∃ (l : p.frame.ranks .load = 0) (s : p.frame.ranks .store = 0)
      (wire : GroupedSlots.wire p.frame q = FreeM.append (slotSpec p n c xs) (fun _ => q)),
    xs = absentSelections p.frame l s ∧
    pull wire tr = Generic.Transcript.append (slotSpec p n c xs) (fun _ => q) slot rest) ∨
  ∃ (f : Family) (h : History p.frame f) (last : Sample p.frame f)
      (z : Five) (t : OracleTranscript (Unread (exitOf p)))
      (occ : p.frame.ranks .load ≠ 0 ∨ p.frame.ranks .store ≠ 0)
      (wire : batchProtocolSpec (exitOf p) = slotSpec p n c xs),
    let u := decodedReply p n c h last.point last.message last.sent last.checked
    ∃ raw ∈ support ((u.slots last).jointRunAux () d ok),
      xs = h.extend last ∧ last.coefficients = triple z ∧
      Registration p.frame q tr
        (Generic.Transcript.append (groupedSpec (exitOf p)) (fun _ => q) ⟨z, t⟩ rest) f h last ∧
      raw.1 = ⟨lanes z, t⟩ ∧ slot = pull wire raw.1 ∧
      value = cast (GroupedSlots.result_eq p n c occ xs) raw.2.1.1.1 ∧
      raw.2.1.1.2 = d ∧ passed = raw.2.2.isSome ∧
      raw.2.1.1.1.claims.laneCoefficients = lanes z ∧ raw.2.1.1.1.count = (Gs p n c xs).length

variable (k : ∀ xs : Selections p.frame, SlotResult a p.frame (Gs p n c xs) → Script B D Y q)

/-- The continuation consumes the supported slot claim on the returned datum
with the slot verdict. Its complete prover and verifier outcome is retained. -/
def Decomposition (d : B.Data) (ok : Bool) (tr : OracleTranscript (GroupedSlots.wire p.frame q))
    (out : ((Y × D.Data) × Unit) × Option (Y × D.Data)) : Prop :=
  ∃ xs : Selections p.frame, Replies p n d xs ∧
    ∃ m ∈ support ((slots p n c xs).jointRunAux () d ok),
      ∃ tail ∈ support ((k xs m.2.1.1.1).jointRunAux () m.2.1.1.2 m.2.2.isSome),
        out = tail.2 ∧ m.2.1.1.2 = d ∧
        Branch p n c d ok tr tail.1 xs m.1 m.2.1.1.1 m.2.2.isSome

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1000000 in
private theorem closing {f : Family} (h : History p.frame f)
    (occ : p.frame.ranks .load ≠ 0 ∨ p.frame.ranks .store ≠ 0)
    (d : B.Data) (ok : Bool) (tr : OracleTranscript (GroupedSlots.wire p.frame q))
    (x : Point p.frame f)
    (good : decode f (liveMessage p n f x d) = some (replyFields p n f x d)) :
    let u := decodedReply p n c h x (liveMessage p n f x d) (replyFields p n f x d) good
    ∀ child ∈ support ((u.retained (resume p n c occ k)).jointRunAux () d ok),
      (∀ coeff : Triple, Replies p n d (u.selections coeff) ∧
        Registration p.frame q tr child.1 f h (u.sample coeff)) →
      Decomposition p n c k d ok tr child.2 := by
  intro u child run origin
  obtain ⟨z, t, wire, raw, hr, m, hm, tail, ht, rawTr, slot, value, data, kept, flag,
    coeff, count, rfl⟩ :=
    GroupedSupport.configured_forward p n c h x (liveMessage p n f x d)
      (replyFields p n f x d) good occ k d ok child run
  obtain ⟨replies, path⟩ := origin (triple z)
  exact ⟨u.selections (triple z), replies, m, hm, tail, ht, rfl, data.trans kept,
    Or.inr ⟨f, h, u.sample (triple z), z, t, occ, wire, raw, hr, rfl, rfl,
      path, rawTr, slot, value, kept, flag, coeff, count⟩⟩

-- Split the native bind before applying the wire cast to the exchange observation.
private theorem split_plain {s : OracleProtocolSpec} {X : Type}
    (head : Script B B X s) (next : X → Script B D Y q) (d : B.Data) (ok : Bool)
    (counted : X → Prop)
    (facts : ∀ tr,
      let r := head.eval d tr
      r.2.2 = d ∧ counted r.2.1) :
    ∀ obs ∈ support ((head.bind next).jointRunAux () d ok),
      ∃ m ∈ support (head.jointRunAux () d ok),
        ∃ tail ∈ support ((next m.2.1.1.1).jointRunAux () m.2.1.1.2 m.2.2.isSome),
          obs.2 = tail.2 ∧ m.2.1.1.2 = d ∧
          obs.1 = Generic.Transcript.append s (fun _ => q) m.1 tail.1 := by
  intro obs run
  obtain ⟨m, hm, tail, ht, rfl⟩ := (Choreo.mem_support_jointRunAux_bindPath_iff
    (p₂ := fun _ => q) head (fun _ => next) () d ok obs).mp run
  have unit : m.2.1.2 = () := Subsingleton.elim _ _
  rw [unit] at ht
  refine ⟨m, hm, tail, ht, rfl, ?_, rfl⟩
  have claim : m.2.1.1 = (head.eval d m.1).2 :=
    Choreo.jointRunAux_claim_eq_evalClaim head () d ok m hm
  rewrite [claim]
  exact (facts m.1).1

variable (active : ∀ u ∈ c.first.provider, u.gathers ≠ [])
    (stop : Script B D Y OracleProtocolSpec.done)
    {d : B.Data} {rs : List Rv64i.StraddleRecord}

set_option maxRecDepth 16384 in
set_option maxHeartbeats 800000 in
private theorem neither (l : p.frame.ranks .load = 0) (s : p.frame.ranks .store = 0)
    (data : B.Data) (ok : Bool) :
    ∀ obs ∈ support ((GroupedSlots.run p n c active stop k).jointRunAux () data ok),
      Decomposition p n c k data ok obs.1 obs.2 := by
  intro obs supported
  let xs := absentSelections p.frame l s
  have wire := GroupedSlots.wire_configured (q := q) p n c active l s
  have run := GroupedSlots.neither_forward p n c active stop k l s data ok obs supported
  obtain ⟨m, hm, tail, ht, out, kept, path⟩ :=
    split_plain (slots p n c xs) (k xs) data ok
      (Native.Counted (domain := ⟨a.logT⟩) (exit := exitOf p) (Gs p n c xs))
      (GroupedSlots.slots_eval p n c xs data) ⟨pull wire obs.1, obs.2⟩ run
  exact ⟨xs, ⟨absent p n data .load, absent p n data .store, no_store p⟩,
    m, hm, tail, ht, out, kept, Or.inl ⟨l, s, wire, rfl, path⟩⟩

set_option maxRecDepth 16384 in
set_option maxHeartbeats 800000 in
private theorem load_only (l : p.frame.ranks .load ≠ 0) (s : p.frame.ranks .store = 0)
    (hr : LiveReads p n d rs) (ok : Bool) :
    ∀ obs ∈ support ((GroupedSlots.run p n c active stop k).jointRunAux () d ok),
      Decomposition p n c k d ok obs.1 obs.2 := by
  intro obs supported
  obtain ⟨x, good, child, run, tr, out⟩ :=
    GroupedSlots.load_forward p n c active stop k l s hr ok obs supported
  rewrite [out]
  refine closing p n c k (.loadOnly l s) (.inl l) d ok obs.1 x good child run ?_
  intro coeff
  let last : Sample p.frame .load :=
    ⟨x, liveMessage p n .load x d, replyFields p n .load x d, good, coeff⟩
  exact ⟨⟨present p n d .load x good coeff, absent p n d .store, no_store p⟩,
    .load l s last tr⟩

set_option maxRecDepth 16384 in
set_option maxHeartbeats 800000 in
private theorem store_only (l : p.frame.ranks .load = 0) (s : p.frame.ranks .store ≠ 0)
    (hr : LiveReads p n d rs) (ok : Bool) :
    ∀ obs ∈ support ((GroupedSlots.run p n c active stop k).jointRunAux () d ok),
      Decomposition p n c k d ok obs.1 obs.2 := by
  intro obs supported
  obtain ⟨x, good, idle, child, run, tr, out⟩ :=
    GroupedSlots.store_forward p n c active stop k l s hr ok obs supported
  rewrite [out]
  refine closing p n c k (.storeOnly l s) (.inr s) d ok obs.1 x good child run ?_
  intro coeff
  let last : Sample p.frame .store :=
    ⟨x, liveMessage p n .store x d, replyFields p n .store x d, good, coeff⟩
  exact ⟨⟨absent p n d .load, present p n d .store x good coeff, idle_field p last idle⟩,
    .store l s last tr⟩

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1000000 in
private theorem both_reserved (l : p.frame.ranks .load ≠ 0) (s : p.frame.ranks .store ≠ 0)
    (hr : LiveReads p n d rs) (ok : Bool) :
    ∀ obs ∈ support ((GroupedSlots.run p n c active stop k).jointRunAux () d ok),
      Decomposition p n c k d ok obs.1 obs.2 := by
  intro obs supported
  obtain ⟨x, hl, first, y, hs, idle, child, run, tr, out⟩ :=
    GroupedSlots.both_forward p n c active stop k l s hr ok obs supported
  let prior : Sample p.frame .load :=
    ⟨x, liveMessage p n .load x d, replyFields p n .load x d, hl, first⟩
  rewrite [out]
  refine closing p n c k (.both l s prior) (.inl l) d ok obs.1 y hs child run ?_
  intro coeff
  let last : Sample p.frame .store :=
    ⟨y, liveMessage p n .store y d, replyFields p n .store y d, hs, coeff⟩
  exact ⟨⟨present p n d .load x hl first, present p n d .store y hs coeff, idle_field p last idle⟩,
    .both l s prior last tr⟩

private theorem by_capacity (hr : LiveReads p n d rs) (ok : Bool) :
    ∀ obs ∈ support ((GroupedSlots.run p n c active stop k).jointRunAux () d ok),
      Decomposition p n c k d ok obs.1 obs.2 := by
  by_cases l : p.frame.ranks .load = 0
  · by_cases s : p.frame.ranks .store = 0
    · exact neither p n c k active stop l s d ok
    · exact store_only p n c k active stop l s hr ok
  · by_cases s : p.frame.ranks .store = 0
    · exact load_only p n c k active stop l s hr ok
    · exact both_reserved p n c k active stop l s hr ok

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1000000 in
/-- Decompose one supported exchange through the original opening. Reservations
select the branch even at zero live count. The fixed registration route is
arbitrary and the honest replies read the original sheets at their own points.
`crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::Run::queue`,
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::straddle_gather` -/
theorem exchange_forward {s : Shape} (off : s.placement.integer = none) (i : Instance s)
    (route : Family → ℕ → ℕ) (input : RunSlots.Input i) {w : i.frame.Sheets}
    {records : List Rv64i.StraddleRecord}
    (hr : LiveReads (ResumeCycles.placement i) (reader i).program w records) (ok : Bool) :
    let placed := ResumeCycles.placement i
    let program := (reader i).program
    let ctx := RunSlots.closing off i route input
    ∀ obs ∈ support ((RunSlots.exchange off i route input).jointRunAux () w ok),
      ∃ xs : Selections i.frame, Replies placed program w xs ∧
        ∃ m ∈ support ((slots placed program ctx xs).jointRunAux () w ok),
          ∃ tail ∈ support ((ResumeCycles.run off i route xs m.2.1.1.1).jointRunAux
              () m.2.1.1.2 m.2.2.isSome),
            obs.2 = tail.2 ∧ m.2.1.1.2 = w ∧
            Branch placed program ctx w ok obs.1 tail.1 xs m.1 m.2.1.1.1 m.2.2.isSome := by
  intro placed program ctx
  exact by_capacity placed program ctx (ResumeCycles.run off i route)
    (GroupedSlots.active_of_absent placed ctx (congrArg Option.isSome off))
    (ResumeCycles.stop i) hr ok

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.ExchangeSupport
