//! Stable key and proof family kinds and their admission declarations.

use crate::configuration::Addon;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum FamilyKind {
    GfMultiply = 1,
    Keccak = 2,
    IntegerM = 3,
    CarrylessMultiply = 4,
    Bigint = 6,
    Rmw = 7,
    Trap = 8,
    StraddleLoad = 9,
    StraddleStore = 10,
}

impl FamilyKind {
    /// The number of exponent positions for one configured kind.
    pub fn exponent_slots(code: u16) -> usize {
        1 + usize::from(code == Self::Keccak.code())
    }

    pub const fn code(self) -> u16 {
        self as u16
    }

    #[inline]
    pub const fn from_code(code: u16) -> Option<Self> {
        match FamilySpec::from_code(code) {
            Some(spec) => Some(spec.kind),
            None => None,
        }
    }

    #[inline]
    pub const fn spec(self) -> &'static FamilySpec {
        match FamilySpec::from_code(self.code()) {
            Some(spec) => spec,
            None => unreachable!(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordDeclaration {
    Exponent { n_min: u8 },
    Classes,
}

impl RecordDeclaration {
    pub const fn n_min(self) -> u8 {
        match self {
            Self::Exponent { n_min } => n_min,
            Self::Classes => 0,
        }
    }

    /// A present slot encodes its local reservation height plus one.
    pub fn size_byte(self, capacity: usize) -> u8 {
        match self {
            Self::Exponent { .. } => capacity
                .checked_sub(1)
                .map_or(0, |last| last.bit_width() as u8 + 1),
            Self::Classes => 0,
        }
    }

    pub const fn is_class_counted(self) -> bool {
        matches!(self, Self::Classes)
    }

    pub const fn admits_exponent(self) -> bool {
        matches!(self, Self::Exponent { .. })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FamilySpec {
    pub kind: FamilyKind,
    pub addon: Option<Addon>,
    pub memory: bool,
    pub records: RecordDeclaration,
    pub retained_binary: bool,
    /// The record exponent is at most the trace exponent.
    pub straddle: bool,
}

impl FamilySpec {
    const fn new(kind: FamilyKind, addon: Option<Addon>, records: RecordDeclaration) -> Self {
        Self {
            kind,
            addon,
            records,
            memory: false,
            retained_binary: false,
            straddle: false,
        }
    }

    #[inline]
    pub const fn from_code(code: u16) -> Option<&'static Self> {
        let mut rows = FAMILIES;
        while let [row, rest @ ..] = rows {
            if row.kind.code() == code {
                return Some(row);
            }
            rows = rest;
        }
        None
    }

    pub const fn is_integer_m(&self) -> bool {
        matches!(self.kind, FamilyKind::IntegerM)
    }
}

const KECCAK_MIN_RECORDS: u8 = 9;

pub const FAMILIES: &[FamilySpec] = &{
    let exponent = RecordDeclaration::Exponent { n_min: 0 };
    [
        FamilySpec {
            retained_binary: true,
            ..FamilySpec::new(FamilyKind::GfMultiply, Some(Addon::Xgf128), exponent)
        },
        FamilySpec {
            memory: true,
            ..FamilySpec::new(
                FamilyKind::Keccak,
                Some(Addon::Xkeccak),
                RecordDeclaration::Exponent {
                    n_min: KECCAK_MIN_RECORDS,
                },
            )
        },
        FamilySpec::new(
            FamilyKind::IntegerM,
            Some(Addon::M),
            RecordDeclaration::Classes,
        ),
        FamilySpec {
            retained_binary: true,
            ..FamilySpec::new(FamilyKind::CarrylessMultiply, Some(Addon::Zbc), exponent)
        },
        FamilySpec {
            memory: true,
            ..FamilySpec::new(
                FamilyKind::Bigint,
                Some(Addon::Xbigint),
                RecordDeclaration::Classes,
            )
        },
        FamilySpec {
            memory: true,
            ..FamilySpec::new(FamilyKind::Rmw, None, exponent)
        },
        FamilySpec {
            memory: true,
            ..FamilySpec::new(FamilyKind::Trap, None, exponent)
        },
        FamilySpec {
            memory: true,
            straddle: true,
            ..FamilySpec::new(FamilyKind::StraddleLoad, Some(Addon::Zicclsm), exponent)
        },
        FamilySpec {
            memory: true,
            straddle: true,
            ..FamilySpec::new(FamilyKind::StraddleStore, Some(Addon::Zicclsm), exponent)
        },
    ]
};

const _: [(); 1] = [(); (FamilyKind::Keccak.spec().records.n_min() == KECCAK_MIN_RECORDS) as usize];

const _: () = {
    let mut rows = FAMILIES;
    let mut code = 0;
    while let [row, rest @ ..] = rows {
        assert!(row.kind.code() > code);
        rows = rest;
        code = row.kind.code();
    }
};

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (d) key family codes stay sparse after the M merge
    #[test]
    fn family_codes_are_sparse() {
        for code in 1..=10 {
            let expected = (code != 5).then_some(code);
            let spec = FamilySpec::from_code(code).map(|spec| spec.kind.code());
            let kind = FamilyKind::from_code(code).map(FamilyKind::code);
            assert_eq!((spec, kind), (expected, expected));
        }
    }
}
