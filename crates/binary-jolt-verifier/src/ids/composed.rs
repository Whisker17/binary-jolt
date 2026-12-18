use super::relations::RETIRED_LINK_CYCLE_CL;
use super::{
    BitsReductionChallenge, BitsReductionDerived, BytecodeAddressDerived, BytecodeChallenge,
    BytecodeCycleDerived, ChallengeId, ChunkMirrorDerived, CommittedPolynomial, DerivedId,
    ImageInitDerived, LinkChallenge, LinkDerived, OpeningId, OuterDerived, OutputCheckDerived,
    PolynomialId, RamRaChallenge, RamRaProductDerived, RamValChallenge, RamValEvaluationDerived,
    ReadCheckingDerived, RegistersReadChallenge, RegistersValChallenge, RelationId, Router,
    RouterCycleDerived, RouterShortChallenge, RouterShortDerived, StaticPolynomial,
    ValEvaluationDerived, VirtualPolynomial, FAMILY,
};
use jolt_protocol_traits::ids::composed::{
    ComposedOpeningId, ExternalId, VerifierChallengeId, VerifierDerivedId,
};

impl From<OpeningId> for ComposedOpeningId {
    fn from(id: OpeningId) -> Self {
        let (kind, tag, payload) = match id.polynomial {
            PolynomialId::Virtual(p) => {
                let (tag, payload) = p.parts();
                (0, tag, payload)
            }
            PolynomialId::Static(p) => {
                let (tag, payload) = p.parts();
                (2, tag, payload)
            }
            PolynomialId::Committed(p) => {
                let (tag, payload) = p.parts();
                (1, tag, payload)
            }
        };
        Self::External(ExternalId {
            family: FAMILY,
            index: id.relation.parts().0
                | kind << 8
                | tag << 16
                | payload.min((1_u64 << 40) - 1) << 24,
        })
    }
}
impl TryFrom<ComposedOpeningId> for OpeningId {
    type Error = ComposedOpeningId;
    fn try_from(id: ComposedOpeningId) -> Result<Self, Self::Error> {
        let index = match id {
            ComposedOpeningId::External(ExternalId {
                family: FAMILY,
                index,
            }) => index,
            ComposedOpeningId::External(_)
            | ComposedOpeningId::Jolt(_)
            | ComposedOpeningId::FieldInline(_) => return Err(id),
        };
        let relation = RelationId::decode(index & 255, 0).ok_or(id)?;
        let tag = (index >> 16) & 255;
        let payload = index >> 24;
        let polynomial = match (index >> 8) & 255 {
            0 => PolynomialId::Virtual(VirtualPolynomial::decode(tag, payload).ok_or(id)?),
            1 => PolynomialId::Committed(CommittedPolynomial::decode(tag, payload).ok_or(id)?),
            2 if matches!(
                (relation, tag),
                (RelationId::BytecodeReadAddress, 0) | (RelationId::ImageInitEval, 1)
            ) =>
            {
                PolynomialId::Static(StaticPolynomial::decode(tag, payload).ok_or(id)?)
            }
            _ => return Err(id),
        };
        let decoded = Self {
            polynomial,
            relation,
        };
        if ComposedOpeningId::from(decoded) == id {
            Ok(decoded)
        } else {
            Err(id)
        }
    }
}
impl From<DerivedId> for VerifierDerivedId {
    fn from(id: DerivedId) -> Self {
        let (relation, tag, payload) = match id {
            DerivedId::SpartanOuter(term) => {
                let (tag, payload) = term.parts();
                (0, tag, payload)
            }
            DerivedId::RouterShort(term) => {
                let (tag, payload) = term.parts();
                (3, tag, payload)
            }
            DerivedId::RouterCycle(router, term) => {
                let (tag, payload) = term.parts();
                (4 + router.parts().0, tag, payload)
            }
            DerivedId::RegistersReadChecking(term) => {
                let (tag, payload) = term.parts();
                (9, tag, payload)
            }
            DerivedId::RamReadChecking(term) => {
                let (tag, payload) = term.parts();
                (10, tag, payload)
            }
            DerivedId::RamOutputCheck(term) => {
                let (tag, payload) = term.parts();
                (11, tag, payload)
            }
            DerivedId::RegistersValEvaluation(term) => {
                let (tag, payload) = term.parts();
                (12, tag, payload)
            }
            DerivedId::RamValEvaluation(term) => {
                let (tag, payload) = term.parts();
                (13, tag, payload)
            }
            DerivedId::BytecodeReadAddress(term) => {
                let (tag, payload) = term.parts();
                (14, tag, payload)
            }
            DerivedId::BytecodeReadCycle(term) => {
                let (tag, payload) = term.parts();
                (15, tag, payload)
            }
            DerivedId::RamRaProduct(term) => {
                let (tag, payload) = term.parts();
                (16, tag, payload)
            }
            DerivedId::ImageInitEval(term) => {
                let (tag, payload) = term.parts();
                (18, tag, payload)
            }
            DerivedId::BitsReduction(term) => {
                let (tag, payload) = term.parts();
                (17, tag, payload)
            }
            DerivedId::ChunkMirror(term) => {
                let (tag, payload) = term.parts();
                (26, tag, payload)
            }
            DerivedId::LinkCycleGf(term) => {
                let (tag, payload) = term.parts();
                (23, tag, payload)
            }
            DerivedId::LinkCycleCl(term) => {
                let (tag, payload) = term.parts();
                (RETIRED_LINK_CYCLE_CL, tag, payload)
            }
        };
        Self::External(ExternalId {
            family: FAMILY,
            index: relation | tag << 8 | payload.min((1_u64 << 48) - 1) << 16,
        })
    }
}
impl TryFrom<VerifierDerivedId> for DerivedId {
    type Error = VerifierDerivedId;
    fn try_from(id: VerifierDerivedId) -> Result<Self, Self::Error> {
        let index = match id {
            VerifierDerivedId::External(ExternalId {
                family: FAMILY,
                index,
            }) => index,
            VerifierDerivedId::External(_)
            | VerifierDerivedId::Jolt(_)
            | VerifierDerivedId::FieldInline(_) => return Err(id),
        };
        let tag = (index >> 8) & 255;
        let payload = index >> 16;
        let decoded = match index & 255 {
            0 => Self::SpartanOuter(OuterDerived::decode(tag, payload).ok_or(id)?),
            3 => Self::RouterShort(RouterShortDerived::decode(tag, payload).ok_or(id)?),
            relation @ 4..=8 => {
                let router = Router::decode(relation - 4, 0).ok_or(id)?;
                let derived = RouterCycleDerived::decode(router, tag, payload).ok_or(id)?;
                Self::RouterCycle(router, derived)
            }
            9 if tag <= 1 => {
                Self::RegistersReadChecking(ReadCheckingDerived::decode(tag, payload).ok_or(id)?)
            }
            10 if tag != 1 => {
                Self::RamReadChecking(ReadCheckingDerived::decode(tag, payload).ok_or(id)?)
            }
            11 => Self::RamOutputCheck(OutputCheckDerived::decode(tag, payload).ok_or(id)?),
            12 => {
                Self::RegistersValEvaluation(ValEvaluationDerived::decode(tag, payload).ok_or(id)?)
            }
            13 => Self::RamValEvaluation(RamValEvaluationDerived::decode(tag, payload).ok_or(id)?),
            14 => {
                Self::BytecodeReadAddress(BytecodeAddressDerived::decode(tag, payload).ok_or(id)?)
            }
            15 => Self::BytecodeReadCycle(BytecodeCycleDerived::decode(tag, payload).ok_or(id)?),
            16 => Self::RamRaProduct(RamRaProductDerived::decode(tag, payload).ok_or(id)?),
            17 => Self::BitsReduction(BitsReductionDerived::decode(tag, payload).ok_or(id)?),
            18 => Self::ImageInitEval(ImageInitDerived::decode(tag, payload).ok_or(id)?),
            23 => Self::LinkCycleGf(LinkDerived::decode(tag, payload).ok_or(id)?),
            RETIRED_LINK_CYCLE_CL => {
                Self::LinkCycleCl(LinkDerived::decode(tag, payload).ok_or(id)?)
            }
            26 => Self::ChunkMirror(ChunkMirrorDerived::decode(tag, payload).ok_or(id)?),
            _ => return Err(id),
        };
        if VerifierDerivedId::from(decoded) == id {
            Ok(decoded)
        } else {
            Err(id)
        }
    }
}
impl From<RegistersReadChallenge> for ChallengeId {
    fn from(id: RegistersReadChallenge) -> Self {
        Self::RegistersReadChecking(id)
    }
}
impl From<RegistersValChallenge> for ChallengeId {
    fn from(id: RegistersValChallenge) -> Self {
        Self::RegistersValEvaluation(id)
    }
}
impl From<RamValChallenge> for ChallengeId {
    fn from(id: RamValChallenge) -> Self {
        Self::RamValEvaluation(id)
    }
}
impl From<BytecodeChallenge> for ChallengeId {
    fn from(id: BytecodeChallenge) -> Self {
        Self::BytecodeReadAddress(id)
    }
}
impl From<RamRaChallenge> for ChallengeId {
    fn from(id: RamRaChallenge) -> Self {
        Self::RamRaProduct(id)
    }
}
impl From<BitsReductionChallenge> for ChallengeId {
    fn from(id: BitsReductionChallenge) -> Self {
        Self::BitsReduction(id)
    }
}
impl From<ChallengeId> for VerifierChallengeId {
    fn from(id: ChallengeId) -> Self {
        let (relation, tag) = match id {
            ChallengeId::RouterShort(term) => (3, term.parts().0),
            ChallengeId::RegistersReadChecking(term) => (9, term.parts().0),
            ChallengeId::RamValEvaluation(term) => (13, term.parts().0),
            ChallengeId::RegistersValEvaluation(term) => (12, term.parts().0),
            ChallengeId::BytecodeReadAddress(term) => (14, term.parts().0),
            ChallengeId::RamRaProduct(term) => (16, term.parts().0),
            ChallengeId::BitsReduction(term) => (17, term.parts().0),
            ChallengeId::LinkCycleGf(term) => (23, term.parts().0),
            ChallengeId::LinkCycleCl(term) => (RETIRED_LINK_CYCLE_CL, term.parts().0),
            ChallengeId::LinkCycleKeccak(term) => (25, u64::from(term)),
        };
        Self::External(ExternalId {
            family: FAMILY,
            index: relation | tag << 8,
        })
    }
}
impl TryFrom<VerifierChallengeId> for ChallengeId {
    type Error = VerifierChallengeId;
    fn try_from(id: VerifierChallengeId) -> Result<Self, Self::Error> {
        let index = match id {
            VerifierChallengeId::External(ExternalId {
                family: FAMILY,
                index,
            }) => index,
            VerifierChallengeId::External(_)
            | VerifierChallengeId::Jolt(_)
            | VerifierChallengeId::FieldInline(_) => return Err(id),
        };
        let tag = (index >> 8) & 255;
        let payload = index >> 16;
        let decoded = match index & 255 {
            3 => Self::RouterShort(RouterShortChallenge::decode(tag, payload).ok_or(id)?),
            9 => {
                Self::RegistersReadChecking(RegistersReadChallenge::decode(tag, payload).ok_or(id)?)
            }
            12 => {
                Self::RegistersValEvaluation(RegistersValChallenge::decode(tag, payload).ok_or(id)?)
            }
            13 => Self::RamValEvaluation(RamValChallenge::decode(tag, payload).ok_or(id)?),
            14 => Self::BytecodeReadAddress(BytecodeChallenge::decode(tag, payload).ok_or(id)?),
            16 => Self::RamRaProduct(RamRaChallenge::decode(tag, payload).ok_or(id)?),
            17 => Self::BitsReduction(BitsReductionChallenge::decode(tag, payload).ok_or(id)?),
            23 => Self::LinkCycleGf(LinkChallenge::decode(tag, payload).ok_or(id)?),
            RETIRED_LINK_CYCLE_CL if tag < 5 => {
                Self::LinkCycleCl(LinkChallenge::decode(tag, payload).ok_or(id)?)
            }
            25 if tag < 12 && payload == 0 => Self::LinkCycleKeccak(tag as u8),
            _ => return Err(id),
        };
        if VerifierChallengeId::from(decoded) == id {
            Ok(decoded)
        } else {
            Err(id)
        }
    }
}
