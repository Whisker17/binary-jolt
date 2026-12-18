import BinaryJoltQed.Piop.Integer.Exponent.Statements
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Compiler

/-!
# Routing decoder pieces and auxiliary claims to the sparse prologue

The sparse relations account for the decoder and auxiliary claims, leaving the native and
advice claims to check separately.
-/

namespace BinaryJoltQed.Piop.Integer

open Records ExponentClaims
open BF128Ghash (ConcreteBF128Ghash)

variable {s : LeafSources} {sch : ExponentSchedule s.system.logBits}
  (c : ExponentClaims s sch) (d : s.bundle.Data) (payload : sch.AuxiliaryPayload)

/-- The verifier binds the live count without changing the rounded class domain.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts`,
`crates/binary-jolt-verifier/src/bitz/sparse.rs::MemberBlock::from_block` -/
private theorem block_capacity {b : Block} (hb : b ∈ s.layout.classBlocks) :
    b.records = s.layout.counts b.opcode ∧
      s.layout.counts b.opcode ≤ 2 ^ b.logCapacity := by
  obtain ⟨op, _, rfl⟩ := List.mem_map.mp hb
  exact ⟨rfl, (s.admitted.live_le op).trans (Nat.le_pow_clog (by decide) _)⟩

/-- Only remainder views use decoded coordinates. -/
private theorem decoder_shape {op : MOpcode} {part : DecoderPart} {i : ℕ}
    {cs : List (LeafSource × ℕ)} (hcs : cs ∈ recordReads op)
    (hc : (LeafSource.decoded part, i) ∈ cs) : SparseShape.hasDecoder op := by
  obtain ⟨v, hv, hm⟩ := List.mem_flatMap.mp hcs
  obtain ⟨j, _, rfl⟩ := List.mem_map.mp hm
  have he : v = .quotient ∨ v = .gapWithZero := by
    cases v <;> simp [viewReads] at hc ⊢
    split at hc <;> simp at hc
  unfold SparseShape.hasDecoder
  unfold MOpcode.integerClass at hv
  rcases he with rfl | rfl <;> cases h : op.shape <;> simp [h, Shape.integerClass] at hv ⊢

/-- Each decoder class belongs to a reserved opcode. The verifier groups all of the
opcode's packed spans into a single block for its sparse checks.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
private theorem decoder_class (p : PieceClass) (hm : p ∈ s.classes) (part : DecoderPart)
    (he : p.source = .decoded part) :
    SparseShape.hasDecoder p.opcode ∧ ∃ b ∈ s.layout.classBlocks, b.opcode = p.opcode := by
  have owner (b : Block) (hb : b ∈ s.layout.blocks) :
      ∃ a ∈ s.layout.classBlocks, a.opcode = b.opcode :=
    List.mem_map.mp ((LayoutProof.class_opcodes s.admitted b.opcode).mp
      (List.mem_map_of_mem (f := Block.opcode) hb))
  rcases p with ⟨op, src⟩
  change src = _ at he
  subst src
  unfold LeafSources.classes at hm
  have hm := List.mem_eraseDups.mp hm
  cases h : s.layout.placement with
  | shared w ts =>
    rw [h] at hm
    obtain ⟨b, hb, hm⟩ := List.mem_flatMap.mp hm
    obtain ⟨⟨src, i⟩, hcs, he⟩ := List.mem_map.mp hm
    obtain ⟨rfl, rfl⟩ := PieceClass.mk.inj he
    obtain ⟨cs, hc, hi⟩ := List.mem_flatten.mp hcs
    exact ⟨decoder_shape hc hi, owner b hb⟩
  | perClass rs =>
    rw [h] at hm
    obtain ⟨r, _, hm⟩ := List.mem_flatMap.mp hm
    split at hm
    · contradiction
    rename_i b hb
    obtain ⟨⟨src, i⟩, hcs, he⟩ := List.mem_map.mp hm
    obtain ⟨rfl, rfl⟩ := PieceClass.mk.inj he
    obtain ⟨cs, hc, hi⟩ := List.mem_flatten.mp hcs
    exact ⟨decoder_shape (List.mem_of_mem_drop (List.mem_of_mem_take hc)) hi,
      owner b (List.mem_of_getElem? hb)⟩

/-- Membership in the decoder list retains the original index and exact weight.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::split_decoder` -/
private theorem decoder_mem (e : DecoderPiece × ConcreteBF128Ghash) :
    e ∈ c.decoder ↔ ∃ k part, (s.classes.get k).source = .decoded part ∧
      e = (⟨(s.classes.get k).opcode, part, (c.boundPiece k).weight⟩, c.original k) := by
  unfold decoder ExponentClaims.boundPieces
  rw [List.mem_filterMap]
  constructor
  · rintro ⟨p, hp, he⟩
    obtain ⟨k, _, rfl⟩ := List.mem_map.mp hp
    split at he
    · rename_i part h
      exact ⟨k, part, h, (Option.some.inj he).symm⟩
    contradiction
  · rintro ⟨k, part, h, rfl⟩
    refine ⟨c.boundPiece k, List.mem_map_of_mem (List.mem_finRange k), ?_⟩
    change (s.classes.get k).source = _ at h
    simp only [OriginalClaim.piece, boundPiece, h]

/-- Every decoder has a unique reserved opcode and the optional payload fits its partials.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry::new` -/
theorem sparse_well_formed : c.sparseShape.WellFormed := by
  constructor
  · change (s.layout.classBlocks.map Block.opcode).Nodup
    have hn : MOpcode.all.Nodup := by decide
    simpa [MLayout.classBlocks, Function.comp_def] using
      hn.filter (fun op => decide (s.layout.capacities op ≠ 0))
  constructor
  · intro p hp
    obtain ⟨e, he, rfl⟩ := List.mem_map.mp hp
    obtain ⟨k, part, hs, rfl⟩ := (decoder_mem c e).mp he
    exact decoder_class (s := s) _ (List.get_mem _ _) part hs
  · intro a ha
    simp only [sparseShape] at ha
    split at ha
    · obtain rfl := Option.mem_def.mp ha |>.symm |> Option.some.inj
      exact le_trans (by decide : auxiliaryPartialBits ≤ 9) (le_max_left _ _)
    · contradiction

/-- The padded decoder projection agrees with the sum over the live records.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::live_weight` -/
private theorem projection_eq (k : Fin s.classes.length) (part : DecoderPart)
    (hs : (s.classes.get k).source = .decoded part) {index : ℕ} {b : Block}
    (hb : s.layout.classBlocks[index]? = some b) (hop : b.opcode = (s.classes.get k).opcode) :
    decoderProjection b.opcode b.logCapacity ((c.sparseSources d payload).records index)
      ⟨(s.classes.get k).opcode, part, (c.boundPiece k).weight⟩ =
    s.sourceSum d (s.classes.get k) (c.boundPiece k).weight := by
  let p := s.classes.get k
  obtain ⟨hrecords, hcap⟩ := block_capacity (s := s) (List.mem_of_getElem? hb)
  rw [hop] at hcap
  have hw : p.opcode.width ≤ 64 := by rcases width_cases p.opcode with h | h <;> omega
  unfold decoderProjection LeafSources.sourceSum
  rw [hop]
  trans ∑ r ∈ Finset.range (s.layout.counts p.opcode), ∑ i ∈ Finset.range p.opcode.width,
    (c.boundPiece k).weight r i * bitValue (p.read (s.records d p.opcode r) i)
  · symm
    refine Finset.sum_of_injOn id (fun _ _ _ _ h => h) (Finset.range_mono hcap) ?_ ?_
    · intro r _ hn
      have hr : ¬r < s.layout.counts p.opcode := fun h => hn ⟨r, Finset.mem_range.mpr h, rfl⟩
      simp only [boundPiece, LeafSources.sourceWeight, show ¬r < s.layout.counts
        (s.classes.get k).opcode from hr, ↓reduceIte, zero_mul, Finset.sum_const_zero]
    · intro r hr
      simp only [p, id, SparseSources.records, sparseShape, sparseSources, hb, hrecords, hop,
        Finset.mem_range.mp hr, ↓reduceIte, PieceClass.read, hs, bitValue, boolField]
      cases part <;> rfl
  · refine Finset.sum_congr rfl fun r _ => Finset.sum_subset (Finset.range_mono hw) ?_
    intro i _ hi
    rw [show (c.boundPiece k).weight r i = 0 from
      source_weight_zero s _ _ r i (le_of_not_gt (fun h => hi (Finset.mem_range.mpr h))), zero_mul]

/-- One decoder value with its rounded class block and local projection.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
private def decoderOK (e : DecoderPiece × ConcreteBF128Ghash) : Prop :=
  ∃ (i : ℕ) (b : Block), s.layout.classBlocks[i]? = some b ∧ b.opcode = e.1.opcode ∧
    SparseShape.hasDecoder b.opcode ∧
    e.2 = decoderProjection b.opcode b.logCapacity ((c.sparseSources d payload).records i) e.1

/-- A decoder check has exactly the truth value of the corresponding bound piece. -/
private theorem decoder_ok (k : Fin s.classes.length) (part : DecoderPart)
    (hs : (s.classes.get k).source = .decoded part) :
    decoderOK c d payload
      (⟨(s.classes.get k).opcode, part, (c.boundPiece k).weight⟩, c.original k) ↔
      (c.boundPiece k).Holds d := by
  constructor
  · rintro ⟨i, b, hb, hop, _, hv⟩
    exact hv.trans (projection_eq c d payload k part hs hb hop)
  · intro hv
    obtain ⟨hd, b, hm, hop⟩ := decoder_class (s := s) _ (List.get_mem _ _) part hs
    obtain ⟨i, hb⟩ := List.mem_iff_getElem?.mp hm
    exact ⟨i, b, hb, hop, hop.symm ▸ hd,
      hv.trans (projection_eq c d payload k part hs hb hop).symm⟩

-- CHECK: `crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::decoder_inputs`
-- retains each piece's bound weight alongside its value.
/-- The indexed decoder values enumerate exactly the filtered decoder list. -/
private theorem decoder_indices :
    (∀ j : Fin c.sparseShape.decoderPieces.length,
      ∃ (i : ℕ) (b : Block), c.sparseShape.blocks[i]? = some b ∧
        b.opcode = c.sparseShape.decoderPieces[j].opcode ∧ SparseShape.hasDecoder b.opcode ∧
        c.prologueInput.decoderValues j = decoderProjection b.opcode b.logCapacity
          ((c.sparseSources d payload).records i) (c.prologueInput.piece j)) ↔
      ∀ e ∈ c.decoder, decoderOK c d payload e := by
  have he : c.sparseShape.decoderPieces.length = c.decoder.length := List.length_map _
  have hp (j : Fin c.sparseShape.decoderPieces.length) :
      c.prologueInput.piece j = (c.decoder.get (Fin.cast he j)).1 := by
    have mapped : c.sparseShape.decoderPieces[j] =
        (⟨s.classes.idxOf ⟨(c.decoder.get (Fin.cast he j)).1.opcode,
          .decoded (c.decoder.get (Fin.cast he j)).1.part⟩,
          (c.decoder.get (Fin.cast he j)).1.opcode,
          (c.decoder.get (Fin.cast he j)).1.part⟩ : DecoderSource) := by
      change c.sparseShape.decoderPieces[j.val] = _
      unfold sparseShape
      rw [List.getElem_map]
      rfl
    unfold PrologueInput.piece
    rw [mapped]
    rfl
  have hop (j : Fin c.sparseShape.decoderPieces.length) :
      c.sparseShape.decoderPieces[j].opcode = (c.decoder.get (Fin.cast he j)).1.opcode :=
    congrArg DecoderPiece.opcode (hp j)
  simp_rw [hop, hp]
  change (∀ j, decoderOK c d payload (c.decoder.get (Fin.cast he j))) ↔ _
  constructor
  · intro h e hm
    obtain ⟨j, rfl⟩ := List.mem_iff_get.mp hm
    exact h (Fin.cast he.symm j)
  · exact fun h j => h _ (List.get_mem _ _)

-- CHECK: `crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxDraw::new`
-- uses the weights of the bound claims on the common payload.
/-- The auxiliary component charges precisely the claims of the nonterminal levels. -/
private theorem auxiliary_indices (ha : AuxiliaryClaimSumEq) :
    (∀ (aux : AuxiliaryGeometry) (hAux : c.sparseShape.auxiliary = some aux) (k : Fin aux.claimCount),
      have hClaims : c.sparseShape.auxiliaryClaims = aux.claimCount := by
        simp [SparseShape.auxiliaryClaims, hAux]
      c.prologueInput.auxiliaryValues (Fin.cast hClaims.symm k) =
        ∑ i ∈ Finset.range (2 ^ aux.variableCount),
          c.prologueInput.auxiliaryWeight (Fin.cast hClaims.symm k) i *
            (c.sparseSources d payload).auxiliaryTable i) ↔
      ∀ k, (c.auxiliary k).Holds payload := by
  let aux : AuxiliaryGeometry := ⟨sch.payloadLog, sch.nonterminalCount⟩
  have eqv (k : Fin sch.nonterminalCount) :
      (pointAt (fun j => (c.auxiliary j).value) k =
        ∑ i ∈ Finset.range (2 ^ sch.payloadLog),
          pointAt (fun j => (c.auxiliary j).payloadWeight) k i *
            (c.sparseSources d payload).auxiliaryTable i) ↔
        (c.auxiliary k).Holds payload := by
    rw [← Fin.sum_univ_eq_sum_range, AuxiliaryClaim.Holds, ha _ sch k _ payload]
    simp only [pointAt, k.isLt, ↓reduceDIte, sparseSources, boundedBits, Fin.isLt]
  constructor
  · intro h k
    have he : c.sparseShape.auxiliary = some aux := by
      simp [sparseShape, ExponentSchedule.hasAuxiliary, Nat.zero_lt_of_lt k.isLt, aux]
    exact (eqv k).mp (h aux he k)
  · intro h a he k
    have hAuxEq : a = aux := by
      simp only [sparseShape] at he
      split at he
      · exact (Option.some.inj he).symm
      · contradiction
    subst a
    exact (eqv k).mpr (h k)

/-- The sparse checks use the padded records of each reserved class.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
def blockChecks : Prop :=
  ∀ (i : ℕ) (b : Block), s.layout.classBlocks[i]? = some b →
    ∀ r < 2 ^ b.logCapacity,
      SparseChecksHold b.opcode ((c.sparseSources d payload).records i r)

/-- Split and reassemble the three disjoint kinds of original piece. -/
theorem route_pieces (ha : AuxiliaryClaimSumEq) (adv : OriginalClaim s → Prop) :
    (((∀ k, if (c.boundPiece k).piece.source = .word .advice then adv (c.boundPiece k)
        else (c.boundPiece k).Holds d) ∧ ∀ k, (c.auxiliary k).Holds payload) ∧
      blockChecks c d payload) ↔
    c.sparseShape.SparseRelationsHold c.prologueInput (c.sparseSources d payload) ∧
      (∀ p ∈ c.native, p.Holds d) ∧ ∀ p ∈ c.advice, adv p := by
  unfold SparseShape.SparseRelationsHold
  rw [decoder_indices, auxiliary_indices c d payload ha]
  have mem (k) : c.boundPiece k ∈ c.boundPieces := List.mem_map_of_mem (List.mem_finRange k)
  constructor
  · rintro ⟨⟨ho, haux⟩, hc⟩
    refine ⟨⟨hc, ?_, haux⟩, ?_, ?_⟩
    · intro e he
      obtain ⟨k, part, hs, rfl⟩ := (decoder_mem c e).mp he
      apply (decoder_ok c d payload k part hs).mpr
      have h : (c.boundPiece k).piece.source = .decoded part := hs
      simpa only [h, reduceCtorEq, ↓reduceIte] using ho k
    · intro p hp
      obtain ⟨hm, hn⟩ := List.mem_filter.mp hp
      obtain ⟨k, _, rfl⟩ := List.mem_map.mp hm
      have h : (c.boundPiece k).piece.source ≠ .word .advice := by
        intro he
        simp [he, LeafSource.nativeCode] at hn
      simpa only [h, ↓reduceIte] using ho k
    · intro p hp
      obtain ⟨hm, hv⟩ := List.mem_filter.mp hp
      obtain ⟨k, _, rfl⟩ := List.mem_map.mp hm
      simpa only [of_decide_eq_true hv, ↓reduceIte] using ho k
  · rintro ⟨⟨hc, hd, haux⟩, hn, hv⟩
    refine ⟨⟨fun k => ?_, haux⟩, hc⟩
    split
    · rename_i he
      exact hv _ (List.mem_filter.mpr ⟨mem k, decide_eq_true he⟩)
    · rename_i he
      by_cases h : ∃ part, (c.boundPiece k).piece.source = .decoded part
      · obtain ⟨part, hs⟩ := h
        exact (decoder_ok c d payload k part hs).mp
          (hd _ ((decoder_mem c _).mpr ⟨k, part, hs, rfl⟩))
      · apply hn _ (List.mem_filter.mpr ⟨mem k, ?_⟩)
        cases hs : (c.boundPiece k).piece.source with
        | flag f => cases f <;> rfl
        | word w => cases w <;> first | rfl | exact (he hs).elim
        | decoded part => exact (h ⟨_, hs⟩).elim

end BinaryJoltQed.Piop.Integer
