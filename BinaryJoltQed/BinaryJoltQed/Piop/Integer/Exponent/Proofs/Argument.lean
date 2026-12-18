import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Prefix
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Layer.Loop

/-!
# The column and slot challenges before the layer loop

The column and slot draws reduce the product identities to the initial layer claim with the
round errors in the ledger.
-/

namespace BinaryJoltQed.Piop.Integer.ExponentModel

open BF128Ghash (ConcreteBF128Ghash)
local notation "F" => ConcreteBF128Ghash

open Interactive Interaction OracleComp Choreo
open scoped ENNReal

variable (s : LeafSources) (a : ExponentSchedule s.system.logBits)
  (mode : Option (AdvicePlacement s))
local notation "D" => OracleBundle.Data (exponentOracles s a)
local notation "V" => Fin (2 ^ a.columnLog a.terminal) → Word

open PFunctor
local notation "B" => exponentOracles s a
local notation "X" => Fin a.maxColumnLog → F
local notation "U" => Fin a.nonterminalCount → F
local notation "Y" => Fin a.slotLog → F
local notation "R" => ExponentClaims s a

variable (z : BitQuery s.system) (v : Fin (2 ^ a.columnLog a.terminal) → Word)
  (x : Fin a.maxColumnLog → F) (u : Fin a.nonterminalCount → F)

/-- The layer claim obtained from the two random points and the root message. -/
def start (y : Y) : LayerState a 0 := ⟨a.rootPoint x y, a.rootClaim x y u v⟩

/-- The column equations after the first draw, with the original parities still pending. -/
def AtColumn (d : D) : Prop :=
  ColumnHolds a z.point (entries s a mode d) v x ∧ Parities a z.point (entries s a mode d) v

/-- The input invariant of the loop at the slot challenge. -/
def AtSlot (y : Y) (d : D) : Prop :=
  (start s a v x u y, d) ∈ LayerProof.correct s a z.point (entries s a mode) 0 ∧
    Parities a z.point (entries s a mode d) v

/-- Interpolate the asserted roots and reduce the resulting claim through the layers. -/
noncomputable def fromSlots : OracleScript U B R B
    (FreeM.append (slotPointProtocolSpec a) fun _ =>
      repeatProtocolSpec (layerProtocolSpec a) a.layerCount (leafProtocolSpec a s)) :=
  fun roots => (drawPoint U B a.slotLog roots).bind fun y =>
    LayerProof.loop s a z.point v (start s a v x roots y)

/-- The honest nonterminal root vector at the column point. -/
noncomputable def rootVector (d : D) : U :=
  fun l => a.honestRoot z.point (frontTables s a d) x l

/-- Send the nonterminal roots only after seeing the column point. -/
noncomputable def fromColumns : OracleScript X B R B
    (FreeM.append (assertedRootsProtocolSpec a) fun _ =>
      FreeM.append (slotPointProtocolSpec a) fun _ =>
        repeatProtocolSpec (layerProtocolSpec a) a.layerCount (leafProtocolSpec a s)) :=
  fun point => (sendFieldValues X B a.nonterminalCount (rootVector s a z point) point).bind
    (fromSlots s a z v point)

/-- The forest reduction after disclosure, starting with the column draw. -/
noncomputable def fromWords : OracleScript V B R B
    (FreeM.append (columnPointProtocolSpec a) fun _ =>
      FreeM.append (assertedRootsProtocolSpec a) fun _ =>
        FreeM.append (slotPointProtocolSpec a) fun _ =>
          repeatProtocolSpec (layerProtocolSpec a) a.layerCount (leafProtocolSpec a s)) :=
  fun words => (drawPoint V B a.maxColumnLog words).bind (fromColumns s a z words)

/-- The column challenge must hide a fixed false product identity unless parity already fails. -/
theorem column_step (d : D) (h : ¬ ForestHolds s a mode z v d) :
    Pr{let r ← $ᵗ (Fin a.maxColumnLog → F)}[AtColumn s a mode z v r d] ≤
      (a.maxColumnLog : ℝ≥0∞) * fieldAtom := by
  by_cases hp : Parities a z.point (entries s a mode d) v
  · exact (prEvent_mono _ _ _ fun _ ht => ht.1).trans
      (column_bad a z.point _ v (fun hr => h ⟨hr, hp⟩))
  · exact (prEvent_eq_zero_of_forall_not _ _ fun _ ht => hp ht.2).trans_le bot_le

/-- The fresh slot draw tests the whole vector of roots, for any prover message. -/
theorem slot_step (d : D) (h : ¬ AtColumn s a mode z v x d) :
    Pr{let r ← $ᵗ (Fin a.slotLog → F)}[AtSlot s a mode z v x u r d] ≤
      (a.slotLog : ℝ≥0∞) * fieldAtom := by
  by_cases hp : Parities a z.point (entries s a mode d) v
  · exact (prEvent_mono _ _ _ fun _ ht => ht.1).trans
      (slot_bad a z.point _ v x u (fun hr => h ⟨hr, hp⟩))
  · exact (prEvent_eq_zero_of_forall_not _ _ fun _ ht => hp ht.2).trans_le bot_le

/-- Slot testing followed by the layer and leaf reductions. -/
theorem slots_sound :
    (oracleVerifier (fromSlots s a z v x)).rbrSoundnessUsing
      {i | AtColumn s a mode z v x i.2} (outputLanguage s a mode) ⟨uniformDraw _⟩
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (slotPointProtocolSpec a)
        (fun _ => repeatProtocolSpec (layerProtocolSpec a) a.layerCount (leafProtocolSpec a s))
        (fun _ => (a.slotLog : ℝ≥0∞) * fieldAtom) fun _ =>
          repeatNodes (M := fun _ => ℝ≥0∞) (roles := oracleRoles) (p := layerProtocolSpec a)
            a.layerCount (leafProtocolSpec a s) (fun i => layerRoundError a i) (leafRoundError a s)) := by
  refine local_sound _ _ _ _ fun roots d hn => ?_
  have hd := draw_sound («B» := B) («X» := U) a.slotLog (AtColumn s a mode z v x)
    (AtSlot s a mode z v x roots) (slot_step s a mode z v x roots)
  have ht := specialize_sound (L := {i | AtSlot s a mode z v x roots i.1 i.2})
    (fun _ => LayerProof.loop s a z.point v) (start s a v x roots)
    (fun _ => {i | i ∈ LayerProof.correct s a z.point (entries s a mode) 0 ∧
      Parities a z.point (entries s a mode i.2) v})
    (fun _ _ h => h) (fun _ => LayerProof.loop_sound s a z.point v mode)
  refine ⟨_,_,_,_,_,_,_,roots,d,hn,uniform_bind hd ht,?_⟩
  intro tr ha
  rw [oracleVerifier_validAcceptance_iff] at ha ⊢
  exact ha

/-- Round-by-round soundness from either input language with the ledger's exact costs. -/
theorem front_sound :
    (oracleVerifier (exponentFront s a)).rbrSoundnessUsing (inputLanguage s a mode)
      (outputLanguage s a mode) ⟨uniformDraw (exponentFrontProtocolSpec a s)⟩
      (exponentFrontRoundError a s) := by
  have hroots := fun (query : BitQuery s.system) (words : V) =>
    specialize_sound (L := {i | AtColumn s a mode query words i.1 i.2})
      (fun point => fun r : X =>
        (sendFieldValues X B a.nonterminalCount (rootVector s a query point) r).bind
          (fromSlots s a query words point))
      (fun point : X => point) (fun point => {i | AtColumn s a mode query words point i.2})
      (fun _ _ h => h) (fun point => uniform_bind
        (send_sound a.nonterminalCount (rootVector s a query point)
          (AtColumn s a mode query words point)) (slots_sound s a mode query words point))
  have hwords := fun (query : BitQuery s.system) =>
    specialize_sound (L := {i | ForestHolds s a mode query i.1 i.2})
      (fun words => fun r : V =>
        (drawPoint V B a.maxColumnLog r).bind (fromColumns s a query words))
      (fun words : V => words) (fun words => {i | ForestHolds s a mode query words i.2})
      (fun _ _ h => h) (fun words => uniform_bind
        (draw_sound a.maxColumnLog (ForestHolds s a mode query words)
          (AtColumn s a mode query words) (column_step s a mode query words))
        (hroots query words))
  have harg := specialize_sound (L := extended s a mode a.hasAuxiliary)
    (fun query => fun _ : Unit => (terminalCheck s a query).bind (fromWords s a query))
    (fun _ => ()) (fun query => {i | (query,i.2) ∈ extended s a mode a.hasAuxiliary})
    (fun _ _ h => h) (fun query => uniform_bind (terminal_sound s a mode query) (hwords query))
  exact uniform_bind (payload_sound s a mode a.hasAuxiliary) harg

/-- Honest roots and the true terminal powers give the loop invariant for every slot point. -/
theorem honest_start (d : D) (he : ExactWords s a z v d) (hu : u = rootVector s a z x d)
    (y : Y) : AtSlot s a none z v x u y d := by
  let b := frontTables s a d
  have hc := true_column a z.point b v x he
  refine ⟨initial_claim a z.point _ v x u y hc ?_, true_parities a z.point b v he⟩
  intro l
  rw [hu]
  exact (true_left a z.point b x l l.isLt.le).symm

/-- A family of complete scripts may depend on the statement before a bind. -/
theorem specialize_complete {A C E : Type} {I O : OracleBundle} {p : OracleProtocolSpec}
    {L : Set ((A × I.Data) × Unit)} {M : Set ((E × O.Data) × Unit)}
    (T : A → OracleScript C I E O p) (f : A → C)
    (K : A → Set ((C × I.Data) × Unit))
    (hk : ∀ x d w, ((x,d),w) ∈ L → ((f x,d),w) ∈ K x)
    (ht : ∀ x, PerfectlyComplete (T x) (K x) M) :
    PerfectlyComplete (fun x => T x (f x)) L M :=
  fun i w h => ht i.1 (f i.1, i.2) w (hk i.1 i.2 w h)

/-- Honest root messages suffice for every column and slot challenge. -/
theorem slots_complete :
    PerfectlyComplete (fromSlots s a z v x)
      {i | ExactWords s a z v i.1.2 ∧ i.1.1 = rootVector s a z x i.1.2}
      {o | o.1 ∈ exponentClaimsLanguage s a} := by
  refine specialize_complete
    (fun roots => fun r : U => (drawPoint U B a.slotLog r).bind fun y =>
      LayerProof.loop s a z.point v (start s a v x roots y)) (fun r : U => r)
    (fun roots => {j | ExactWords s a z v j.1.2 ∧ roots = rootVector s a z x j.1.2})
    (fun _ _ _ h => h) fun roots => ?_
  have hd := draw_complete («B» := B) («X» := U) a.slotLog
    (fun d => ExactWords s a z v d ∧ roots = rootVector s a z x d)
    (AtSlot s a none z v x roots) (fun d h => honest_start s a z v x roots d h.1 h.2)
  have ht : PerfectlyComplete (fun y : Y => LayerProof.loop s a z.point v (start s a v x roots y))
      {i | AtSlot s a none z v x roots i.1.1 i.1.2}
      {o | o.1 ∈ exponentClaimsLanguage s a} := by
    exact specialize_complete (fun _ => LayerProof.loop s a z.point v) (start s a v x roots)
      (fun _ => {i | i.1 ∈ LayerProof.correct s a z.point (entries s a none) 0 ∧
        Parities a z.point (entries s a none i.1.2) v})
      (fun _ _ _ h => h) (fun _ => LayerProof.loop_complete s a z.point v)
  exact PerfectlyComplete.bind hd ht

/-- The honest vector agrees with the table even when the message is empty. -/
theorem columns_complete :
    PerfectlyComplete (fromColumns s a z v)
      {i | ExactWords s a z v i.1.2} {o | o.1 ∈ exponentClaimsLanguage s a} := by
  refine specialize_complete (fun point => fun r : X =>
    (sendFieldValues X B a.nonterminalCount (rootVector s a z point) r).bind (fromSlots s a z v point))
    (fun r : X => r) (fun _ => {j | ExactWords s a z v j.1.2})
    (fun _ _ _ h => h) fun point => ?_
  have hs := send_complete («B» := B) («X» := X) a.nonterminalCount
    (rootVector s a z point) (ExactWords s a z v)
  exact PerfectlyComplete.bind hs (slots_complete s a z v point)

/-- Exact disclosed and committed words suffice for every column challenge. -/
theorem words_complete :
    PerfectlyComplete (fromWords s a z)
      {i | ExactWords s a z i.1.1 i.1.2} {o | o.1 ∈ exponentClaimsLanguage s a} := by
  refine specialize_complete (fun words => fun r : V =>
    (drawPoint V B a.maxColumnLog r).bind (fromColumns s a z words))
    (fun r : V => r) (fun words => {j | ExactWords s a z words j.1.2})
    (fun _ _ _ h => h) fun words => ?_
  have hd := draw_complete («B» := B) («X» := V) a.maxColumnLog
    (ExactWords s a z words) (fun _ => ExactWords s a z words) (fun _ h _ => h)
  exact PerfectlyComplete.bind hd (columns_complete s a z words)

/-- The optional honest payload and the terminal disclosure establish the forest invariant. -/
theorem front_complete : ExponentFrontPerfectlyComplete := by
  intro s a
  have harg : PerfectlyComplete (exponentArgument s a)
      {i | HonestInput s a i.1.1 i.1.2}
      {o | o.1 ∈ exponentClaimsLanguage s a} := by
    refine specialize_complete (fun query => fun _ : Unit =>
      (terminalCheck s a query).bind (fromWords s a query)) (fun _ => ())
      (fun query => {j | HonestInput s a query j.1.2}) (fun _ _ _ h => h) fun query => ?_
    exact PerfectlyComplete.bind (terminal_complete s a query)
      (words_complete s a query)
  exact PerfectlyComplete.bind (payload_complete s a a.hasAuxiliary rfl) harg

end BinaryJoltQed.Piop.Integer.ExponentModel
