import BinaryJoltQed.Piop.Ledger.Defs.Epoch1.Prices
import BinaryJoltQed.Piop.Router.Cycles.Defs.Join

/-!
# Prices of the epoch-1 outer and router sites

Each result gives the physical loss and the coordinate count of one site of the epoch-1
schedule up to the router's cycle rounds, as in the price table of the epoch-1 plan. A product
has record dimension $m_P$, a crossing family $m$, and $t$ is the trace exponent.

## Main results

* `ReplayShape.f2_price`, `binaryGather_price`, `straddleValue_price`, `straddleGather_price`,
  `link_price`, `link_absent`: the site prices.
* `ReplayShape.link_coordinates_eq_drawCount`: the link phase draws what the cycle join
  expects.
-/

namespace BinaryJoltQed.Piop.Ledger.Epoch1

namespace ReplayShape

variable (shape : ReplayShape)

private theorem mem_squeezes (s : Squeeze) :
    s ∈ shape.squeezes ↔ Event.squeeze s ∈ shape.schedule := by
  rw [squeezes, List.mem_filterMap]
  constructor
  · rintro ⟨event, h, heq⟩
    cases event <;> simp [Event.squeeze?] at heq
    exact heq ▸ h
  · exact fun h => ⟨_, h, rfl⟩


private theorem in_branch (e : Event) (p : Prop) [Decidable p] (a b : List Event) :
    e ∈ (if p then a else b) ↔ (p ∧ e ∈ a) ∨ (¬ p ∧ e ∈ b) := by
  split <;> simp_all

private theorem mem_draw (i j : Site) (f : Field) (g k : Guard) (ps qs : List (List ChallengeGroup))
    (shared sub : List (Subdraw × ℕ)) :
    Event.squeeze ⟨i, f, g, ps, shared⟩ ∈ draw j k qs sub ↔
      i = j ∧ f = .binary ∧ g = k ∧ ps = qs ∧ shared = sub ∧ coordinates qs.flatten ≠ 0 := by
  simp [draw, fieldDraw, in_branch] <;> tauto

private theorem not_in_sumcheck (s : Squeeze) (w : Window) :
    Event.squeeze s ∉ sumcheck w := by
  simp [sumcheck, in_branch]

private def frontSite : Site → Bool
  | .primeSampler | .fqJoint | .fqLambda | .auxiliarySamples | .exponentColumn | .exponentSlot
  | .exponentChild _ | .combination | .sparsePrologue | .auxiliaryCoefficients
  | .auxiliaryOpening _ => true
  | _ => false

private theorem not_in_front {site : Site} (h : frontSite site = false)
    (f : Field) (g : Guard) (ps : List (List ChallengeGroup)) (shared : List (Subdraw × ℕ)) :
    let e := Event.squeeze ⟨site, f, g, ps, shared⟩
    e ∉ shape.frontEvents ∧ e ∉ (shape.front.map FrontShape.sparseEvents).getD [] ∧
      e ∉ (shape.front.map FrontShape.openingEvents).getD [] := by
  have ne : ∀ i, frontSite i = true → site ≠ i := by
    intro i hi he
    simp [he, hi] at h
  have hp : ∀ layer, site ≠ .exponentChild layer := fun _ => ne _ rfl
  have hw : ∀ whir, site ≠ .auxiliaryOpening whir := fun _ => ne _ rfl
  cases hm : shape.m with
  | absent | empty => simp [frontEvents, front, hm]
  | reserved bridge fr =>
    cases hq : fr.plan.prime <;>
      simp [frontEvents, front, hm, FrontShape.events, FrontShape.primeEvents, hq,
        FrontShape.arithmeticEvents, FrontShape.auxiliaryCommitEvents, FrontShape.exponentEvents,
        FrontShape.sparseEvents, FrontShape.openingEvents, fieldDraw, in_branch,
        not_in_sumcheck, mem_draw, List.mem_flatMap,
        ne .primeSampler rfl, ne .fqJoint rfl, ne .fqLambda rfl, ne .auxiliarySamples rfl,
        ne .exponentColumn rfl, ne .exponentSlot rfl, hp, ne .combination rfl,
        ne .sparsePrologue rfl, ne .auxiliaryCoefficients rfl, hw]

/-- At a site of the main protocol, only draws in its own stage can match. -/
private theorem mem_main {site : Site} (h : frontSite site = false)
    (f : Field) (g : Guard) (ps : List (List ChallengeGroup)) (shared : List (Subdraw × ℕ)) :
    Event.squeeze ⟨site, f, g, ps, shared⟩ ∈ shape.schedule ↔
      Event.squeeze ⟨site, f, g, ps, shared⟩ ∈ draw .f2 (.phase 1) [shape.f2Groups] ∨
      Event.squeeze ⟨site, f, g, ps, shared⟩ ∈ plainLinear (.batching .outer) (1 + shape.outerMembers.length) ∨
      Event.squeeze ⟨site, f, g, ps, shared⟩ ∈ shape.slotInputEvents ∨ Event.squeeze ⟨site, f, g, ps, shared⟩ ∈ shape.cycleEvents ∨ Event.squeeze ⟨site, f, g, ps, shared⟩ ∈ shape.readEvents ∨
      Event.squeeze ⟨site, f, g, ps, shared⟩ ∈ shape.imageEvents ∨ Event.squeeze ⟨site, f, g, ps, shared⟩ ∈ shape.valueEvents ∨ Event.squeeze ⟨site, f, g, ps, shared⟩ ∈ shape.bytecodeEvents ∨
      Event.squeeze ⟨site, f, g, ps, shared⟩ ∈ shape.reductionEvents ∨ Event.squeeze ⟨site, f, g, ps, shared⟩ ∈ shape.openingEvents := by
  obtain ⟨ha, hb, hc⟩ := shape.not_in_front h f g ps shared
  simp [schedule, ha, hb, hc, outerEvents, slotEvents, not_in_sumcheck, ReplayShape.exit,
    Epoch1.exit, or_assoc]

/-- A unique nonempty draw at a site determines the lookup. -/
theorem squeezeAt_of_draw {site : Site} (guard : Guard) (parts : List (List ChallengeGroup))
    (shared : List (Subdraw × ℕ))
    (hsite : ∀ f g ps sh, Event.squeeze ⟨site, f, g, ps, sh⟩ ∈ shape.schedule ↔
      Event.squeeze ⟨site, f, g, ps, sh⟩ ∈ draw site guard parts shared)
    (hpos : coordinates parts.flatten ≠ 0) :
    shape.squeezeAt site = some ⟨site, .binary, guard, parts, shared⟩ := by
  simp [mem_draw, hpos] at hsite
  unfold squeezeAt
  cases h : shape.squeezes.find? (·.site = site) with
  | none =>
    have hmem := (shape.mem_squeezes _).mpr
      ((hsite .binary guard parts shared).mpr ⟨rfl, rfl, rfl, rfl⟩)
    exact False.elim (List.find?_eq_none.mp h _ hmem (by simp))
  | some s =>
    have heq : s.site = site := by simpa using List.find?_some h
    obtain ⟨s, f, g, ps, sh⟩ := s
    change s = site at heq
    subst s
    obtain ⟨rfl, rfl, rfl, rfl⟩ :=
      (hsite f g ps sh).mp ((shape.mem_squeezes _).mp (List.mem_of_find?_eq_some h))
    rfl

private theorem price_of_draw {site : Site} (guard : Guard) (parts : List (List ChallengeGroup))
    {loss count : ℕ}
    (hsite : ∀ f g ps sh, Event.squeeze ⟨site, f, g, ps, sh⟩ ∈ shape.schedule ↔
      Event.squeeze ⟨site, f, g, ps, sh⟩ ∈ draw site guard parts)
    (hprice : phaseLoss parts.flatten = loss ∧ coordinates parts.flatten = count ∧ count ≠ 0) :
    ∃ s, shape.squeezeAt site = some s ∧ s.loss = loss ∧ s.coordinates = count := by
  obtain ⟨hloss, hcount, hpos⟩ := hprice
  exact ⟨_, shape.squeezeAt_of_draw guard parts [] hsite (by rw [hcount]; exact hpos), hloss, hcount⟩

/-- F2 draws $\tau$ and each product's point in separate relations, so its loss is the largest
of $6 + t$ and the $m_P$. -/
theorem f2_price : ∃ squeeze, shape.squeezeAt .f2 = some squeeze ∧
    squeeze.loss = (shape.products.map (·.2.recordBits)).foldr max (6 + shape.logT) ∧
    squeeze.coordinates = 6 + shape.logT + (shape.products.map (·.2.recordBits)).sum := by
  apply shape.price_of_draw (.phase 1) [shape.f2Groups]
  · intro f g ps sh
    simp [shape.mem_main (site := .f2) rfl, slotInputEvents, cycleEvents, readEvents,
      imageEvents, valueEvents, bytecodeEvents, reductionEvents, openingEvents, plainLinear,
      ReplayShape.exit, Epoch1.exit, mem_draw, not_in_sumcheck, in_branch, List.mem_flatMap]
  · cases hg : shape.gf <;> cases hc : shape.cl <;>
      simp [f2Groups, products, hg, hc, group, GroupKind.len] <;>
      (try split_ifs) <;> simp_all [phaseLoss, coordinates, relationBit, GroupKind.loss, GroupKind.len,
        List.dedup_cons] <;>
      omega

/-- A product's gather draws its point and five coefficients, loss $m_P + 1$. The closing
gather adds the slot lanes and the two slot multipliers, loss $m_P + 2$. -/
theorem binaryGather_price {product : Product} {dims : ProductShape}
    (hmem : (product, dims) ∈ shape.products) :
    ∃ squeeze, shape.squeezeAt (.binaryGather product) = some squeeze ∧
      squeeze.loss = dims.recordBits + 1 + (decide (shape.finalProduct = some product)).toNat ∧
      squeeze.coordinates =
        dims.recordBits + 5 + 4 * (decide (shape.finalProduct = some product)).toNat := by
  apply shape.price_of_draw (.phase 2)
    (gatherParts (group (.point dims.recordBits) 0) 5 (shape.finalProduct = some product))
  · intro f g ps sh
    simp only [shape.mem_main (site := (.binaryGather product)) rfl]
    cases product <;> cases ha : shape.gf <;> cases hb : shape.cl <;>
      simp [products, ha, hb] at hmem <;> subst_vars <;>
      simp [ha, hb, slotInputEvents, cycleEvents, readEvents,
      imageEvents, valueEvents, bytecodeEvents, reductionEvents, openingEvents, plainLinear,
      ReplayShape.exit, Epoch1.exit, mem_draw, not_in_sumcheck, in_branch, List.mem_flatMap, products]
  · by_cases h : shape.finalProduct = some product <;> by_cases hz : dims.recordBits = 0 <;>
      simp [gatherParts, h, group, GroupKind.len, hz, phaseLoss, coordinates, relationBit,
        GroupKind.loss] <;> omega

/-- A crossing family's value point has $m + 6$ coordinates for loads and $m + 7$ for stores. -/
theorem straddleValue_price {family : Spec.StraddleFamily} {records : ℕ}
    (hmem : (family, records) ∈ shape.crossings) :
    ∃ squeeze, shape.squeezeAt (.straddleValue family) = some squeeze ∧
      squeeze.loss = straddleValueWidth family records ∧
      squeeze.coordinates = straddleValueWidth family records := by
  apply shape.price_of_draw (.phase 1) [group (.point (straddleValueWidth family records)) 0]
  · intro f g ps sh
    simp only [shape.mem_main (site := (.straddleValue family)) rfl]
    cases family <;> cases ha : shape.load <;> cases hb : shape.store <;>
      simp [crossings, ha, hb] at hmem <;> subst_vars <;>
      simp [ha, hb, slotInputEvents, cycleEvents, readEvents,
      imageEvents, valueEvents, bytecodeEvents, reductionEvents, openingEvents, plainLinear,
      ReplayShape.exit, Epoch1.exit, mem_draw, not_in_sumcheck, in_branch, List.mem_flatMap, crossings]
  · cases family <;>
      simp [straddleValueWidth, group, GroupKind.len, phaseLoss, coordinates, relationBit,
        GroupKind.loss] <;> omega

/-- A crossing family's gather draws three coefficients, loss 1. The closing gather adds the
slot lanes and the two slot multipliers, loss 2. -/
theorem straddleGather_price {family : Spec.StraddleFamily} {records : ℕ}
    (hmem : (family, records) ∈ shape.crossings) :
    ∃ squeeze, shape.squeezeAt (.straddleGather family) = some squeeze ∧
      squeeze.loss = 1 + (decide (shape.finalCrossing = some family)).toNat ∧
      squeeze.coordinates = 3 + 4 * (decide (shape.finalCrossing = some family)).toNat := by
  apply shape.price_of_draw (.phase 1) (gatherParts [] 3 (shape.finalCrossing = some family))
  · intro f g ps sh
    simp only [shape.mem_main (site := (.straddleGather family)) rfl]
    cases family <;> cases ha : shape.load <;> cases hb : shape.store <;>
      simp [crossings, ha, hb] at hmem <;> subst_vars <;>
      simp [ha, hb, slotInputEvents, cycleEvents, readEvents,
      imageEvents, valueEvents, bytecodeEvents, reductionEvents, openingEvents, plainLinear,
      ReplayShape.exit, Epoch1.exit, mem_draw, not_in_sumcheck, in_branch, List.mem_flatMap, crossings]
  · by_cases h : shape.finalCrossing = some family <;> simp [h] <;> decide

private theorem mem_link (f : Field) (g : Guard) (ps : List (List ChallengeGroup))
    (sh : List (Subdraw × ℕ)) :
    Event.squeeze ⟨.link, f, g, ps, sh⟩ ∈ shape.schedule ↔
      Event.squeeze ⟨.link, f, g, ps, sh⟩ ∈ draw .link (.phase 1) [shape.linkGroups] := by
  simp [shape.mem_main (site := .link) rfl, slotInputEvents, cycleEvents, readEvents,
      imageEvents, valueEvents, bytecodeEvents, reductionEvents, openingEvents, plainLinear,
      ReplayShape.exit, Epoch1.exit, mem_draw, not_in_sumcheck, in_branch, List.mem_flatMap]

/-- The link phase is present exactly when a crossing family is occupied. It draws $2 + m$
elements per family in the family's own relation, so its loss is the largest $m + 1$. -/
theorem link_price (hcross : shape.crossings ≠ []) :
    ∃ squeeze, shape.squeezeAt .link = some squeeze ∧
      squeeze.loss = (shape.crossings.map (·.2 + 1)).foldr max 0 ∧
      squeeze.coordinates = (shape.crossings.map (2 + ·.2)).sum := by
  apply shape.price_of_draw (.phase 1) [shape.linkGroups] (shape.mem_link)
  rcases hl : shape.load with _ | (_ | load) <;>
    rcases hs : shape.store with _ | (_ | store) <;>
    simp [crossings, hl, hs] at hcross
  all_goals
    simp [linkGroups, crossings, hl, hs, group, GroupKind.len, phaseLoss, coordinates,
      relationBit, GroupKind.loss] <;> omega

/-- Without an occupied crossing family there is no link phase. -/
theorem link_absent (hcross : shape.crossings = []) : shape.squeezeAt .link = none := by
  unfold squeezeAt
  apply List.find?_eq_none.mpr
  rintro ⟨site, f, g, ps, sh⟩ hmem heq
  have : site = .link := of_decide_eq_true heq
  subst site
  have h := (shape.mem_link f g ps sh).mp ((shape.mem_squeezes _).mp hmem)
  simp [draw, fieldDraw, linkGroups, hcross, coordinates] at h

/-- The link phase draws the count that the epoch-1 cycle join expects with no port group. -/
theorem link_coordinates_eq_drawCount {squeeze : Squeeze}
    (hat : shape.squeezeAt .link = some squeeze) :
    squeeze.coordinates =
      (Router.Cycles.Join.CrossingLinks.mk [] 0 0 shape.load shape.store).drawCount := by
  by_cases h : shape.crossings = []
  · rw [shape.link_absent h] at hat
    contradiction
  obtain ⟨s, hs, _, hcount⟩ := shape.link_price h
  rw [hat] at hs
  cases hs
  cases hl : shape.load <;> cases hs : shape.store <;>
    simpa [Router.Cycles.Join.CrossingLinks.drawCount, Router.Cycles.Join.crossingDraws,
      crossings, hl, hs] using hcount

end ReplayShape

end BinaryJoltQed.Piop.Ledger.Epoch1
