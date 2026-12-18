import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Bridge

/-!
# The M gather does not use a native RAM word

The prepared sources for an M endpoint come from leaf columns, sign checks, sparse
checks or membership. Neither RAM source occurs in any of these lists. Replacing the
RAM word at the cycle terminal therefore preserves the gathered claim.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.LivePlan

open Interactive Integer Integer.Bridge Integer.Records Hosted Verifier.Transcript Reduce.Ports

/-- The M read plan never requests a RAM source, including when the placement has no pointer.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
private theorem prepared_no_ram (counts : MOpcode → ℕ) (s : SourceId)
    (mem : s ∈ preparedComposition counts) : s ≠ .ramPre ∧ s ≠ .ramPost := by
  have reserved : 0 < (MOpcode.all.map counts).sum := by
    by_contra h
    rw [prepared_empty counts (Nat.eq_zero_of_not_pos h)] at mem
    exact List.not_mem_nil mem
  rcases (prepared_mem counts s reserved).mp mem with rfl | rfl | h
  · decide
  · decide
  obtain ⟨entry, hm, rfl⟩ := List.mem_map.mp h
  rw [plannedEndpoints, List.mem_append] at hm
  rcases hm with leaf | sparse
  · obtain ⟨block, _, here⟩ := List.mem_flatMap.mp leaf
    obtain ⟨s, hs, rfl⟩ := List.mem_map.mp here
    change s ≠ .ramPre ∧ s ≠ .ramPost
    obtain ⟨entry, _, got⟩ := List.mem_filterMap.mp hs
    rcases entry with ⟨_, source⟩
    cases source with
    | decoder part => simp [plannedLeaf] at got
    | column column =>
      rcases column with ⟨(_ | _ | _ | _)⟩ | ⟨(_ | _ | _)⟩ | digit <;>
        simp [plannedLeaf, plannedColumn, BridgeSource.sourceId] at got
      all_goals subst s; exact ⟨by nofun, by nofun⟩
  · unfold plannedSparseEndpoints at sparse
    have raw := (List.mem_append.mp sparse).elim
      (fun h => (List.mem_filter.mp h).1) (fun h => (List.mem_filter.mp h).1)
    obtain ⟨block, _, here⟩ := List.mem_flatMap.mp raw
    obtain ⟨s, hs, rfl⟩ := List.mem_map.mp here
    change s ≠ .ramPre ∧ s ≠ .ramPost
    have noRAM (o : MOpcode) : SourceId.ramPre ∉ plannedSparse o ++ plannedSign o ∧
        SourceId.ramPost ∉ plannedSparse o ++ plannedSign o := by
      rcases o with op | op <;> cases op <;> decide
    exact ⟨fun eq => (noRAM block.opcode).1 (eq ▸ hs),
      fun eq => (noRAM block.opcode).2 (eq ▸ hs)⟩

private theorem unchanged {load store : Bool} (op : CycleValues true load store)
    (newRam : F128) (s : SourceId) (r : ℕ → F128) (x : Fin wordBits → F128)
    (pre : s ≠ .ramPre) (post : s ≠ .ramPost) :
    s.nativeClaim ({op with base := {op.base with ramRead := newRam}} :
      CycleValues true load store).sources r x = s.nativeClaim op.sources r x := by
  cases s <;> first | rfl | contradiction

/-- Changing the RAM read leaves the M gather claim unchanged because the prepared
composition selects neither RAM source.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic`,
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_claim` -/
theorem gather_ram {shape : Spec.Shape} {inst : Spec.Instance shape} {O : OracleBundle}
    (live : LivePlan inst) (view : BridgeView O)
    (placement : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore)
      (committedTable view))
    (coverage : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount)
    (record : SlotRecord view) (reads : List BridgeRead)
    {read : O.Data → Witness shape} (matched : live.Matches read view)
    (point : Fin view.logT → F128) (vals : Fin (view.sourceCount + reads.length) → F128)
    (op : CycleValues true view.straddleLoad view.straddleStore) (newRam : F128) :
    let host := gatherHost inst view placement coverage record reads
    (host.gather ()).expectedFinalClaim ⟨point, vals, List.ofFn point,
      ({op with base := {op.base with ramRead := newRam}} :
        CycleValues true view.straddleLoad view.straddleStore).expanded, []⟩ =
    (host.gather ()).expectedFinalClaim ⟨point, vals, List.ofFn point, op.expanded, []⟩ := by
  intro host
  dsimp only [host, CycleHost.gather, gatherHost, cycleGatherMember]
  rw [(AdapterProofs.cycle_opening_order _ _ _).2, (AdapterProofs.cycle_opening_order _ _ _).2]
  refine Finset.sum_congr rfl fun i _ => ?_
  have mem : view.registration.source i ∈ view.composition :=
    List.mem_ofFn.mpr ⟨i, rfl⟩
  rw [matched.sources] at mem
  obtain ⟨pre, post⟩ := prepared_no_ram _ _ mem
  exact congrArg (_ * ·) (unchanged op newRam _ _ _ pre post)

end BinaryJoltQed.Piop.Composition.Configured.LivePlan
