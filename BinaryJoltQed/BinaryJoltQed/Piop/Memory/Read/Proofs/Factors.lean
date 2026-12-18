import BinaryJoltQed.Piop.Memory.Read.Statements

/-!
# Products of three factors in the memory read batch

Each memory read member starts with a native product of three factors. The RAM member also
includes the port terms.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open Interactive Interaction Sumcheck Matrix
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.EvalContext (mleAt)

/-- The triples in each member, starting with the native term. -/
def readFactors (config : ReadConfig) {oracle : OracleBundle} {plan : PortPlan}
    (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data)
    (p : Fin 6 → F128) (r₃ : Fin config.logT → F128) (τ : Fin config.logKRam → F128)
    (γ : Fin 3 → F128) (draws : PortDraws config.logKRam plan) (member : Fin 3) :
    Fin (endpointCount plan + 1) → Fin 3 → BooleanPoint config → F128 :=
  Fin.cons
    (portMemberFactors config hooks bits data p r₃ τ γ (protectionCoefficient plan draws.2) member)
    fun term => if member = 1 then
        portRamTerms config hooks bits data p r₃ (protectionCoefficient plan draws.2) draws term
      else fun _ _ => 0

/-- The value of one member when each factor is evaluated by `evaluate`. -/
def memberValue {n m : ℕ} (evaluate : ((Fin n → Fin 2) → F128) → F128)
    (factors : Fin m → Fin 3 → (Fin n → Fin 2) → F128) : F128 :=
  ∑ term, evaluate (factors term 0) * evaluate (factors term 1) * evaluate (factors term 2)

/-- Evaluate a Boolean table at a field point by multilinear interpolation. -/
def cubeValue {n : ℕ} (x : Fin n → F128) (f : (Fin n → Fin 2) → F128) : F128 :=
  mleAt x fun i => f (finFunctionFinEquiv.symm i)

end BinaryJoltQed.Piop.Memory.Read
