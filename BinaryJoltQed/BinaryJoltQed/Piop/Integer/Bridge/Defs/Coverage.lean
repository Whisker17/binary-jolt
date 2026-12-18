import BinaryJoltQed.Piop.Integer.Bridge.Defs.Tables

/-!
# Coverage registration

After the first batch, the integer argument has left weighted claims on virtual sources, its
*endpoints*. Coverage registration adds the two *class membership* claims and combines every
claim into one *gather* per source.
1. the verifier draws the membership point $\tau$ of $m$ coordinates.
2. it computes the two membership claims at $\tau$ (every live record names an `ADVICE` row, and
   the row's immediate is the record's class code).
3. it draws one gather coefficient per claim, endpoints first and then the two membership claims,
   and sums the weighted claims of each source into that source's gather.

Without reserved M ranks, the verifier draws nothing and rejects any endpoint.

## Main definitions

* `Registration`: the public data of the registration.
* `bitPacking`, `adviceMembershipWeight`, `immMembershipWeight`, `adviceMembershipValue`,
  `immMembershipValue`: the membership claims.
* `registeredSource`, `registeredWeight`, `registeredValue`: the endpoints followed by the
  membership claims.
* `gatherWeight`, `gatherValue`: the gathers.
* `CoverageOutput`, `coverageProtocolSpec`, `coverageProtocol`, `coverageRbrError`: the protocol.
* `MembershipHolds`, `coverageInputLanguage`, `coverageOutputLanguage`: its languages.
* `emptyCoverageProtocol`: the registration without reserved M ranks.

## Main results

None here; see `BinaryJoltQed.Piop.Integer.Bridge.Statements`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open scoped ENNReal Interactive.Choreo.ProtocolNotation
open Interactive Interaction PFunctor FreeM Verifier.Transcript

variable {O : OracleBundle}

/-- The weight of word bit `bit` in the packed immediate: the field element $X^b$, whose
coefficient vector is $2^b$. These powers form part of the binary polynomial basis, so the packed
word determines its Boolean bits.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::OmegaTensor::packed_word_window` -/
def bitPacking (bit : Fin (2 ^ wordBits)) : F128 := rawField (2 ^ (bit : ℕ))

/-- The weight of the `Advice` membership claim: $\mathrm{eq}(\tau, i)$ at bit zero of every live
record, a scalar weight.
`crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::membership_weights` -/
def adviceMembershipWeight {logRecords : ℕ} (live : ℕ) (point : Fin logRecords → F128) :
    Fin (2 ^ logRecords) → Fin (2 ^ wordBits) → F128 :=
  fun record bit => if (record : ℕ) < live ∧ (bit : ℕ) = 0 then cubeWeight point record else 0

/-- The weight of the `Imm` membership claim: $\mathrm{eq}(\tau, i) \, X^b$ at every word bit of
every live record.
`crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::membership_weights` -/
def immMembershipWeight {logRecords : ℕ} (live : ℕ) (point : Fin logRecords → F128) :
    Fin (2 ^ logRecords) → Fin (2 ^ wordBits) → F128 :=
  fun record bit => if (record : ℕ) < live then cubeWeight point record * bitPacking bit else 0

/-- The value of the `Advice` membership claim: the live mass at $\tau$, which is its true value
when every live record names an `ADVICE` row.
`crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::membership_at` -/
def adviceMembershipValue {logRecords : ℕ} (live : ℕ) (point : Fin logRecords → F128) : F128 :=
  liveMass point live

/-- The value of the `Imm` membership claim: $\sum_{i < \mathit{live}} \mathrm{eq}(\tau, i) \,
c_i$ with $c_i$ the class code of record $i$, its true value when every live record's row holds
the record's class code in its immediate.
`crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::membership_at` -/
def immMembershipValue {logRecords sourceCount : ℕ}
    (registration : Registration logRecords sourceCount) (live : ℕ)
    (point : Fin logRecords → F128) : F128 :=
  ∑ record : Fin (2 ^ logRecords),
    if (record : ℕ) < live then cubeWeight point record * rawField (registration.recordCode record)
    else 0

/-- The sources of the registered claims: the endpoints, then `Advice` and `Imm`. -/
def registeredSource {logRecords sourceCount : ℕ}
    (registration : Registration logRecords sourceCount) :
    Fin (registration.endpointCount + 2) → Fin sourceCount :=
  Fin.append registration.endpointSource ![registration.adviceSource, registration.immSource]

/-- The weights of the registered claims at the membership point: the endpoints' weights, then
the two membership weights. -/
def registeredWeight {logRecords sourceCount : ℕ}
    (registration : Registration logRecords sourceCount) (live : ℕ)
    (point : Fin logRecords → F128) :
    Fin (registration.endpointCount + 2) → Fin (2 ^ logRecords) → Fin (2 ^ wordBits) → F128 :=
  Fin.append registration.endpointWeight
    ![adviceMembershipWeight live point, immMembershipWeight live point]

/-- The values of the registered claims: the endpoint values `values`, then the two membership
values. -/
def registeredValue {logRecords sourceCount : ℕ}
    (registration : Registration logRecords sourceCount) (live : ℕ)
    (point : Fin logRecords → F128) (values : Fin registration.endpointCount → F128) :
    Fin (registration.endpointCount + 2) → F128 :=
  Fin.append values
    ![adviceMembershipValue live point, immMembershipValue registration live point]

/-- **The weight of a gather**: $\Omega_j = \sum_{e \to j} c_e \, \omega_e$ over the registered
claims of source $j$, with the gather coefficients $c$.
`crates/binary-jolt-verifier/src/bitz/bridge/verify.rs::combine_gathers` -/
def gatherWeight {logRecords sourceCount : ℕ}
    (registration : Registration logRecords sourceCount) (live : ℕ)
    (point : Fin logRecords → F128) (coefficients : Fin (registration.endpointCount + 2) → F128)
    (source : Fin sourceCount) : Fin (2 ^ logRecords) → Fin (2 ^ wordBits) → F128 :=
  fun record bit => ∑ claim,
    if registeredSource registration claim = source then
      coefficients claim * registeredWeight registration live point claim record bit
    else 0

/-- **The value of a gather**: $v_j = \sum_{e \to j} c_e \, v_e$.
`crates/binary-jolt-verifier/src/bitz/bridge/verify.rs::combine_gathers` -/
def gatherValue {logRecords sourceCount : ℕ}
    (registration : Registration logRecords sourceCount) (live : ℕ)
    (point : Fin logRecords → F128) (coefficients : Fin (registration.endpointCount + 2) → F128)
    (values : Fin registration.endpointCount → F128) (source : Fin sourceCount) : F128 :=
  ∑ claim,
    if registeredSource registration claim = source then
      coefficients claim * registeredValue registration live point values claim
    else 0

/-- **The output of coverage registration**, the interface to the second router batch: the
membership point $\tau$, the gather coefficients, and one gather value per source. The gather
weights are `gatherWeight` of the point and the coefficients. -/
structure CoverageOutput (logRecords sourceCount endpointCount : ℕ) where
  /-- The membership point $\tau$. -/
  membershipPoint : Fin logRecords → F128
  /-- The gather coefficients, one per endpoint and then one per membership claim. -/
  coefficients : Fin (endpointCount + 2) → F128
  /-- The gather values, one per source in source-code order. -/
  gatherValues : Fin sourceCount → F128

/-- **Coverage challenges.** The verifier draws the membership point as a vector of $m$
coordinates. It computes the membership values locally, then draws one coefficient per
registered claim. No message separates the coefficients.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::membership_groups`,
`crates/binary-jolt-verifier/src/bitz/bridge/verify.rs::combine_gathers` -/
abbrev coverageProtocolSpec (logRecords endpointCount : ℕ) : OracleProtocolSpec :=
  FreeM.append (OracleProtocolSpec.challenge (Fin logRecords → F128) OracleProtocolSpec.done)
    fun _ => OracleProtocolSpec.challenge (Fin (endpointCount + 2) → F128) OracleProtocolSpec.done

/-- **Coverage registration with reserved M ranks.** The endpoint order, source indices and tiles
come from the same view as the committed table. The input gives the claimed endpoint values.
1. The verifier draws the membership point $\tau$.
2. It computes the `Advice` and `Imm` membership claims at $\tau$.
3. It draws one gather coefficient per endpoint and per membership claim.
The output is $\tau$, the coefficients and the gather values `gatherValue`.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register`,
`crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::draw_membership` -/
def coverageProtocol (view : BridgeView O) :
    Choreo.OracleScript (Fin view.registration.endpointCount → F128) O
      (CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount) O
      (coverageProtocolSpec view.logRecords view.registration.endpointCount) :=
  protocol
    input values, oracles data
    verifier sends challenge membershipPoint : Fin view.logRecords → F128
    verifier sends challenge coefficients : Fin (view.registration.endpointCount + 2) → F128
    output ⟨membershipPoint, coefficients,
        gatherValue view.registration view.live membershipPoint coefficients values⟩, oracles data

/-- **The membership identities hold on every live record.** The virtual advice bit is one
and the packed virtual immediate is the record's class code. Once the pointer and bytecode
digits select single rows, these identities determine the opcode of the fetched row
(`docs/book/src/protocol/bitz.md`). -/
def MembershipHolds (view : BridgeView O) (data : O.Data) : Prop :=
  ∀ record : Fin (2 ^ view.logRecords), (record : ℕ) < view.live →
    view.virtualSource view.registration.adviceSource data record ⟨0, Nat.two_pow_pos _⟩ = 1 ∧
      ∑ bit, bitPacking bit * view.virtualSource view.registration.immSource data record bit =
        rawField (view.registration.recordCode record)

/-- **The true inputs of coverage registration**: every endpoint value is its weighted claim on
the virtual source it names, and class membership holds. -/
def coverageInputLanguage (view : BridgeView O) :
    Set ((Fin view.registration.endpointCount → F128) × O.Data) :=
  {input |
    (∀ endpoint, input.1 endpoint =
      virtualClaim (view.registration.endpointWeight endpoint)
        (view.virtualSource (view.registration.endpointSource endpoint) input.2)) ∧
    MembershipHolds view input.2}

/-- **The true outputs of coverage registration**: every gather value is the gather's weighted
claim on its virtual source. -/
def coverageOutputLanguage (view : BridgeView O) :
    Set (CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount × O.Data) :=
  {output | ∀ source, output.1.gatherValues source =
    virtualClaim
      (gatherWeight view.registration view.live output.1.membershipPoint output.1.coefficients source)
      (view.virtualSource source output.2)}

/-- **The round-by-round error of coverage registration**: $m/q$ for the membership point, since
a failed membership makes a nonzero multilinear polynomial in the $m$ coordinates of $\tau$
(the `Membership` phase's loss, `PhaseGroups` with one point of $m$ coordinates), and $1/q$ for
the gather coefficients, which keep a false claim in its gather unless an independent linear
combination vanishes, with $q = |\mathbb{F}_{2^{128}}|$.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::membership_groups`,
`crates/binary-jolt-verifier/src/grinding/phase.rs::loss` -/
def coverageRbrError (logRecords endpointCount : ℕ) :
    ChallengeNode oracleRoles (coverageProtocolSpec logRecords endpointCount) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (OracleProtocolSpec.challenge (Fin logRecords → F128) OracleProtocolSpec.done)
    (fun _ => OracleProtocolSpec.challenge (Fin (endpointCount + 2) → F128)
      OracleProtocolSpec.done)
    (fun _ => (logRecords : ℝ≥0∞) / (Fintype.card F128 : ℝ≥0∞))
    fun _ _ => (Fintype.card F128 : ℝ≥0∞)⁻¹

/-- **Coverage registration without reserved M ranks.** The verifier draws nothing,
registers no gather and rejects any native endpoint.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def emptyCoverageProtocol (endpointCount : ℕ) :
    Choreo.OracleScript (Fin endpointCount → F128) O Unit O OracleProtocolSpec.done :=
  protocol
    input _values, oracles data
    verifier checks "native endpoints require a live M table" : endpointCount = 0
    output (), oracles data

end BinaryJoltQed.Piop.Integer.Bridge
