import BinaryJoltQed.Piop.Memory.Read.Proofs.Batching
import BinaryJoltQed.Piop.Memory.Read.Proofs.Report

/-! Composition of the challenge tests, cubic rounds and opening reports. -/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open Interactive Interaction Sumcheck Matrix
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open PFunctor FreeM OracleComp
open scoped ENNReal NNReal

attribute [local instance] fieldComparison lawfulFieldComparison

variable (config : ReadConfig) (oracle : OracleBundle) (bitsOf : oracle.Data → ReadBits config)
  (data : oracle.Data) (claims : ReadInput config) (M : List F128 → Prop)

/-- The three copies of the oracles at the start of Sum-check contain the same data. -/
private theorem mapped_rounds {plan : PortPlan} (hooks : PortHooks config oracle plan)
    (τ : Fin config.logKRam → F128) (γ : Fin 3 → F128)
    (draws : PortDraws config.logKRam plan) (β : Fin 3 → F128) (s : F128)
    (carry : CarriesThroughRounds M) :
    let S := readBatch config oracle bitsOf hooks claims.p claims.r₃ τ γ draws
    let n := config.logKRam + config.logT
    let start := (s, (β, fun _ : Fin 3 => initialStatement config))
    let pending := PortReadsDisjoint config hooks (bitsOf data) data ∧
      ComparisonsHonest hooks data claims.p _ draws.1
    Certificate ((S.sumcheckWith ![0, 1] cubicCodec n Unit start).mapBundle
        (c' := .base oracle) (OracleMap.tuple fun _ => OracleMap.id oracle))
      data (fun _ => data)
      ((start, fun _ => data) ∈ S.language ![0, 1] n ∧ pending ∧ M [])
      (fun y => ((y.1, (β, fun _ => y.2.2 0)), fun _ => data) ∈ S.language ![0, 1] 0 ∧
        pending ∧ M (y.2.2 0).val) (cubicCodec.sumcheckRbrError n) :=
  Certificate.mapped _ (readRounds_certificate config oracle bitsOf hooks data claims.p
    claims.r₃ τ γ draws β s _ M carry)

/-- At the empty plan the comparison block has no moves and no target. -/
private theorem empty_comparison (hooks : PortHooks config oracle [])
    (τ : (Fin config.logKRam → F128) × (Fin 3 → F128)) :
    (afterOutput config hooks (bitsOf data) data claims 0 τ ∧ M []) ↔
    beforeProtection config hooks bitsOf data claims 0 M τ.1 τ.2 () := by
  constructor
  · rintro ⟨⟨⟨a, b, c⟩, f, g, h⟩, m⟩
    exact ⟨⟨b, fun d => sub_eq_zero.mpr (f ((), d) trivial), c⟩, ⟨g, h⟩, ⟨a, trivial⟩, m⟩
  · rintro ⟨⟨b, f, c⟩, ⟨g, h⟩, ⟨a, _⟩, m⟩
    refine ⟨⟨⟨a, b, c⟩, ?_, g, h⟩, m⟩
    rintro ⟨out, d⟩ _
    exact sub_eq_zero.mp (f d)

/-- Without ports each product sum has one term, giving the native Sum-check script. -/
private theorem native_loop (hooks : PortHooks config oracle [])
    (τ : Fin config.logKRam → F128) (γ : Fin 3 → F128)
    (draws : PortDraws config.logKRam []) (β : Fin 3 → F128) (s : F128) :
    (readBatch config oracle bitsOf hooks claims.p claims.r₃ τ γ draws).sumcheckWith ![0, 1]
        cubicCodec (config.logKRam + config.logT) Unit
        (s, β, fun _ => initialStatement config) =
      (Summand.sumOf (members config oracle bitsOf claims.p claims.r₃ τ γ
        (protectionCoefficient [] draws.2))).sumcheckWith ![0, 1]
        cubicCodec (config.logKRam + config.logT) Unit
        (s, β, fun _ => initialStatement config) := by
  let loop : (oracle.Data → Fin 3 → Fin 3 → BooleanPoint config → F128) →
      Choreo .oracle (.base (MemberTables oracle)) (MemberTables oracle) Unit Unit
        (F128 × (Fin 3 → F128) × RoundPoints config)
        (cubicCodec.sumcheckProtocolSpec (config.logKRam + config.logT)) := fun factors =>
    (Summand.sumOf (fun i : Fin 3 => productSummand (config.logKRam + config.logT) oracle
      (fun d => factors d i))).sumcheckWith ![0, 1] cubicCodec (config.logKRam + config.logT)
        Unit (s, β, fun _ => initialStatement config)
  exact congrArg loop (funext fun d => empty_member_factors config hooks (bitsOf d) d claims.p
    claims.r₃ τ γ (protectionCoefficient [] draws.2))

/-- The native script uses the empty plan's three sums and has no endpoint messages. -/
private theorem native_certificate (hooks : PortHooks config oracle [])
    (carry : CarriesThroughRounds M) :
    Certificate (nativeProtocol config oracle bitsOf claims) data data
      (ConfiguredInputHolds config bitsOf hooks claims 0 data ∧ M [])
      (fun y => (y, data) ∈ configuredOutputLanguage config oracle bitsOf [] hooks ∧
        M (List.ofFn (Fin.append y.aRam y.r₄)))
      (memoryReadRoundError config.logKRam config.logT) := by
  refine output_step config hooks bitsOf data claims 0 M rfl ?_
  intro τ
  rw [empty_comparison config oracle bitsOf data claims M hooks τ]
  refine batch_step config hooks bitsOf data claims 0 M τ.1 τ.2 () rfl (fun _ => rfl) ?_
  intro γp β
  let draws : PortDraws config.logKRam [] := ((), γp)
  let s := β ⬝ᵥ portTargets τ.2 claims.rs1Value claims.rs2Value claims.rdPreValue
    claims.ramReadValue draws 0
  have rounds := mapped_rounds config oracle bitsOf data claims M hooks τ.1 τ.2 draws β s carry
  have cert := Certificate.bind rounds (fun y =>
    nativeReport_certificate config oracle bitsOf hooks claims τ.1 τ.2 γp β y data M)
  have noTarget : portTarget [] draws 0 = 0 := Fin.sum_univ_zero _
  erw [native_loop config oracle bitsOf claims hooks τ.1 τ.2 draws β s] at cert
  simp only [s, portTargets, noTarget, add_zero] at cert
  simp only [portTargets, show portTarget [] ((), γp) 0 = 0 from noTarget, add_zero]
  exact cert

/-- The port script carries comparison targets and adds the port terms to the RAM member. -/
private theorem port_certificate (plan : PortPlan) (hooks : PortHooks config oracle plan)
    (memory : Fin (memoryReads plan) → F128) (carry : CarriesThroughRounds M) :
    Certificate (portProtocol config oracle bitsOf plan hooks (claims, memory)) data data
      (ConfiguredInputHolds config bitsOf hooks claims memory data ∧ M [])
      (fun y => PortOutputHolds config bitsOf hooks y.1 y.2 data ∧
        M (List.ofFn (Fin.append y.1.aRam y.1.r₄)))
      (configuredRoundError plan config.logKRam config.logT) := by
  let _ := outputDrawSampleable config.logKRam (portComparisons plan)
  let _ := protectionDrawSampleable config.logKRam plan
  let _ := comparisonsUniformChallenges (portComparisons plan)
  refine output_step config hooks bitsOf data claims memory M rfl ?_
  intro τ
  refine Certificate.bind (comparisons_step config hooks bitsOf data claims memory M τ) ?_
  intro out
  let x := outputPoint (portComparisons plan) τ
  let γ := registerCoefficients (portComparisons plan) τ out
  refine batch_step config hooks bitsOf data claims memory M x γ out rfl (fun _ => rfl) ?_
  intro d β
  let draws := (out, d)
  let s := β ⬝ᵥ portTargets γ claims.rs1Value claims.rs2Value claims.rdPreValue
    claims.ramReadValue draws memory
  exact Certificate.bind
    (mapped_rounds config oracle bitsOf data claims M hooks x γ draws β s carry)
    (fun y => portReport_certificate config oracle bitsOf hooks claims x γ draws β y data M)

/-- Every plan carries any side condition satisfying the cubic restriction bound. -/
theorem configured_certificate (plan : PortPlan) (hooks : PortHooks config oracle plan)
    (input : ConfiguredInput config plan) (carry : CarriesThroughRounds M) :
    Certificate (configuredProtocol config oracle bitsOf plan hooks input) data data
      ((input, data) ∈ configuredInputLanguage config oracle bitsOf plan hooks ∧ M [])
      (fun y => (y, data) ∈ configuredOutputLanguage config oracle bitsOf plan hooks ∧
        M (List.ofFn (Fin.append (ConfiguredOutput.native plan y).aRam
          (ConfiguredOutput.native plan y).r₄)))
      (configuredRoundError plan config.logKRam config.logT) := by
  cases plan with
  | nil => exact native_certificate config oracle bitsOf data input M hooks carry
  | cons family rest =>
    exact port_certificate config oracle bitsOf data input.1 M (family :: rest) hooks input.2 carry

end BinaryJoltQed.Piop.Memory.Read
