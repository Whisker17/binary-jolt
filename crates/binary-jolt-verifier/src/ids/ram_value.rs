use super::RamValEvaluationDerived;

impl RamValEvaluationDerived {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::Lt => (0, 0),
            Self::RamInitialInput => (1, 0),
            Self::RamInitialSnapshot => (2, 0),
            Self::RamFinalSnapshot => (3, 0),
            Self::ProtectionWeight => (4, 0),
            Self::EqReadCycle => (5, 0),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, 0) => Some(Self::Lt),
            (1, 0) => Some(Self::RamInitialInput),
            (2, 0) => Some(Self::RamInitialSnapshot),
            (3, 0) => Some(Self::RamFinalSnapshot),
            (4, 0) => Some(Self::ProtectionWeight),
            (5, 0) => Some(Self::EqReadCycle),
            _ => None,
        }
    }
}
