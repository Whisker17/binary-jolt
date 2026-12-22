import BinaryJoltQed.Piop.Memory.Read.Defs.Epoch1
import BinaryJoltQed.Piop.Memory.Read.Defs.PortLanguages
import BinaryJoltQed.Piop.Memory.Read.Defs.ProtocolSpec
import BinaryJoltQed.Piop.Memory.Read.Proofs.Meaning

/-!
# The epoch-1 read batch is the configured batch without comparisons

A plan of epoch-1 families has no comparison, so its configured batch draws no comparison point
and its only fold is the fold $f$ of $c_{\rm mem}$. Every accessor reads virtually, its
read-address share is $f$ times its virtual reads, and the port target is $f\,c_{\rm mem}$.
Fresh folds therefore test exactly the virtual-read claim: the folded read claim holds for every
draw if and only if $c_{\rm mem}$ is the true virtual read. The protection draw costs
$(a + 2)/q$ with a writer and a virtual reader, $(a+1)/q$ with a writer alone, and $1/q$
otherwise, and `protection_bound` covers it unchanged.

## Main results

* `portComparisons_toPortPlan`, `accessorCount_toPortPlan`, `writerCount_toPortPlan`,
  `memoryReads_toPortPlan`, `foldCount_toPortPlan`, `extraProtectionLoss_toPortPlan`: the
  counts of an epoch-1 plan.
* `crossings_counts`, `load_counts`: the counts with both crossing families and with the load
  alone.
* `accessor_readsVirtually`: every accessor of an epoch-1 plan reads virtually.
* `readTable_toPortPlan`, `portTarget_toPortPlan`: one fold for the reads and the target.
* `foldedReadsHold_iff_virtualReadsHold`: the folded read claim is the virtual-read claim.
-/

namespace BinaryJoltQed.Piop.Memory.Read.Epoch1

open Interactive
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-- An epoch-1 plan has no comparison.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan` -/
theorem portComparisons_toPortPlan (plan : ReadPlan) : portComparisons plan.toPortPlan = [] := by
  simp [portComparisons, ReadPlan.toPortPlan, ReadFamily.toPort, List.filterMap_map]

/-- The accessors of an epoch-1 plan are its virtual readers.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::accessors` -/
theorem accessorCount_toPortPlan (plan : ReadPlan) :
    accessorCount plan.toPortPlan = (plan.filter ReadFamily.readsVirtually).length := by
  simp [accessorCount, accessorFamilies, ReadPlan.toPortPlan, List.filter_map, Function.comp_def,
    ReadFamily.toPort]

/-- The writers of an epoch-1 plan are its writing families.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::writers` -/
theorem writerCount_toPortPlan (plan : ReadPlan) :
    writerCount plan.toPortPlan = (plan.filter ReadFamily.writes).length := by
  simp [writerCount, ReadPlan.toPortPlan, List.filter_map, Function.comp_def, ReadFamily.toPort]

/-- An epoch-1 plan reads $c_{\rm mem}$ exactly when some family reads virtually. -/
theorem memoryReads_toPortPlan (plan : ReadPlan) :
    memoryReads plan.toPortPlan = if plan.any ReadFamily.readsVirtually then 1 else 0 := by
  simp [memoryReads, ReadPlan.toPortPlan, List.any_map, Function.comp_def, ReadFamily.toPort]

/-- The only fold of an epoch-1 plan is the fold of $c_{\rm mem}$.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw` -/
theorem foldCount_toPortPlan (plan : ReadPlan) :
    foldCount plan.toPortPlan = memoryReads plan.toPortPlan := by
  simp [foldCount, portComparisons_toPortPlan]

/-- **The extra protection loss of an epoch-1 plan**: $a$ for the writer address and one for
the fold when some family writes, and nothing otherwise. With a writer and a virtual reader the
protection draw costs $(a + 2)/q$.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::groups` -/
theorem extraProtectionLoss_toPortPlan (plan : ReadPlan) (addressBits : ℕ) :
    extraProtectionLoss plan.toPortPlan addressBits =
      if plan.any ReadFamily.writes then
        addressBits + (if plan.any ReadFamily.readsVirtually then 1 else 0)
      else 0 := by
  rw [extraProtectionLoss, foldCount_toPortPlan, memoryReads_toPortPlan]
  simp only [ReadPlan.toPortPlan, List.any_map, Function.comp_def, ReadFamily.toPort]
  split_ifs <;> simp_all

/-- **Both crossing families**: two virtual readers, one writer and one fold, so the protection
draw costs $(a + 2)/q$. -/
theorem crossings_counts (addressBits : ℕ) :
    let plan := (ReadPlan.toPortPlan [crossingFamily false, crossingFamily true])
    accessorCount plan = 2 ∧ writerCount plan = 1 ∧ foldCount plan = 1 ∧
      extraProtectionLoss plan addressBits = addressBits + 1 :=
  ⟨rfl, rfl, rfl, rfl⟩

/-- **The crossing load alone**: one virtual reader, no writer and no writer address, so the
protection draw costs $1/q$. -/
theorem load_counts (addressBits : ℕ) :
    let plan := (ReadPlan.toPortPlan [crossingFamily false])
    accessorCount plan = 1 ∧ writerCount plan = 0 ∧ writerBits plan addressBits = 0 ∧
      extraProtectionLoss plan addressBits = 0 :=
  ⟨rfl, rfl, rfl, rfl⟩

/-- An accessor retains the empty comparison field of its epoch-1 family. -/
private theorem accessor_noComparison (plan : ReadPlan)
    (accessor : Fin (accessorCount plan.toPortPlan)) :
    ((accessorFamilies plan.toPortPlan).get accessor).comparison = none := by
  have hmem := List.get_mem (accessorFamilies plan.toPortPlan) accessor
  generalize (accessorFamilies plan.toPortPlan).get accessor = family at hmem ⊢
  obtain ⟨hfamily, -⟩ := List.mem_filter.mp hmem
  obtain ⟨family, -, rfl⟩ := List.mem_map.mp hfamily
  rfl

/-- **Every accessor of an epoch-1 plan reads virtually**, since none compares. -/
theorem accessor_readsVirtually (plan : ReadPlan)
    (accessor : Fin (accessorCount plan.toPortPlan)) :
    ((accessorFamilies plan.toPortPlan).get accessor).readsVirtually = true := by
  have hmem := List.get_mem (accessorFamilies plan.toPortPlan) accessor
  simpa only [accessor_noComparison, Option.isSome_none, Bool.false_or] using
    (List.mem_filter.mp hmem).2

variable {config : ReadConfig} {oracle : OracleBundle}

/-- **The read-address share of an epoch-1 accessor** is the fold $f$ times its virtual reads.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_access` -/
theorem readTable_toPortPlan (plan : ReadPlan) (hooks : PortHooks config oracle plan.toPortPlan)
    (draws : PortDraws config.logKRam plan.toPortPlan)
    (accessor : Fin (accessorCount plan.toPortPlan)) (data : oracle.Data)
    (k : Fin (2 ^ config.logKRam)) (cycle : Fin (2 ^ config.logT)) :
    hooks.readTable draws accessor data k cycle =
      memoryFold plan draws.2 * hooks.virtualRead accessor data k cycle := by
  simp only [PortHooks.readTable, accessor_noComparison, accessor_readsVirtually, memoryFold]
  simp [portComparisons_toPortPlan]

/-- **The port target of an epoch-1 plan** is the fold $f$ times the bridge target $c_{\rm mem}$,
and zero without a virtual reader.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::targets` -/
theorem portTarget_toPortPlan (plan : ReadPlan) (draws : PortDraws config.logKRam plan.toPortPlan)
    (memory : Fin (memoryReads plan.toPortPlan) → F128) :
    portTarget plan.toPortPlan draws memory =
      memoryFold plan draws.2 * (List.ofFn memory).getD 0 0 := by
  have empty : ∀ out, comparisonTargets (portComparisons plan.toPortPlan) out = [] := by
    rw [portComparisons_toPortPlan]
    intro out
    rfl
  have size : foldCount plan.toPortPlan = 0 ∨ foldCount plan.toPortPlan = 1 := by
    rw [foldCount_toPortPlan, memoryReads_toPortPlan]
    split <;> simp
  simp only [portTarget, empty, List.length_nil, Nat.not_lt_zero, ↓reduceIte, Nat.sub_zero,
    memoryFold]
  generalize protectionFolds plan.toPortPlan draws.2 = folds
  generalize foldCount plan.toPortPlan = n at folds size ⊢
  rcases size with rfl | rfl <;> simp

/-- **The folded read claim of an epoch-1 plan is the virtual-read claim**: the weighted reads
give $f\,c_{\rm mem}$ for every draw of the fold $f$ exactly when $c_{\rm mem}$ is the true
virtual read. No comparison message and no comparison residual remain. -/
theorem foldedReadsHold_iff_virtualReadsHold (plan : ReadPlan)
    (hooks : PortHooks config oracle plan.toPortPlan) (bits : ReadBits config)
    (data : oracle.Data) (p : Fin 6 → F128) (memory : Fin (memoryReads plan.toPortPlan) → F128) :
    FoldedReadsHold config hooks bits data p memory ↔
      VirtualReadsHold config hooks bits data p memory := by
  rw [portReads_iff_carried config oracle _ hooks bits data p memory]
  apply and_iff_right
  intro accessor shape compared
  rw [accessor_noComparison] at compared
  contradiction

end BinaryJoltQed.Piop.Memory.Read.Epoch1
