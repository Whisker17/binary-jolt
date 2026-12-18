use binary_jolt_arith::straddle::Family;
use binary_jolt_arith::Layout;
use binary_jolt_verifier::proof::RouterCycleValues;
use binary_jolt_verifier::public::routes::{Factor, SourceWord};
use binary_jolt_verifier::stages::router::cycles::straddle::{
    StraddleFamilyValues, StraddleValues,
};
use jolt_field::{Zero, F128};

use super::{shape_error, RouterCyclesOpening, ScheduleError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct NativeTerminals {
    pub(super) advice: bool,
    pub(super) straddle: [bool; 2],
    increment: bool,
    exit: bool,
}

impl NativeTerminals {
    pub(super) fn new(layout: &Layout, advice: bool, increment: bool, straddle: [bool; 2]) -> Self {
        Self {
            advice,
            straddle,
            increment,
            exit: layout.configuration().ap(),
        }
    }

    pub(super) fn has_straddle(self) -> bool {
        self.straddle[0] || self.straddle[1]
    }

    pub(super) fn additive(self) -> bool {
        self.exit
    }

    pub(super) fn openings(self) -> Vec<RouterCyclesOpening> {
        let mut fields = vec![
            RouterCyclesOpening::Word(SourceWord::Rs1Value),
            RouterCyclesOpening::Word(SourceWord::Rs2Value),
            RouterCyclesOpening::Word(SourceWord::RdPreValue),
            RouterCyclesOpening::Word(SourceWord::Imm),
            RouterCyclesOpening::Word(SourceWord::FallThroughPC),
            RouterCyclesOpening::Word(SourceWord::PCPlusImm),
            RouterCyclesOpening::Word(SourceWord::PC),
            RouterCyclesOpening::Word(SourceWord::NextPC),
            RouterCyclesOpening::VariantBits,
            RouterCyclesOpening::Factor(Factor::Variant),
        ];
        fields.extend(self.advice.then_some(RouterCyclesOpening::Advice));
        fields.extend(
            self.straddle[0].then_some(RouterCyclesOpening::StraddleCount(Family::StraddleLoad)),
        );
        fields.extend(
            self.straddle[1].then_some(RouterCyclesOpening::StraddleCount(Family::StraddleStore)),
        );
        fields.extend([
            RouterCyclesOpening::Factor(Factor::ShiftKind),
            RouterCyclesOpening::Factor(Factor::Pos(0)),
            RouterCyclesOpening::Factor(Factor::Pos(1)),
            RouterCyclesOpening::Word(SourceWord::RamReadValue),
            RouterCyclesOpening::Factor(Factor::AccessKind),
        ]);
        fields.extend(
            self.increment
                .then_some(RouterCyclesOpening::Word(SourceWord::Inc)),
        );
        fields.extend([
            RouterCyclesOpening::Factor(Factor::KeyKind),
            RouterCyclesOpening::Factor(Factor::Branch),
            RouterCyclesOpening::Factor(Factor::ShouldBranch),
        ]);
        fields.extend(self.exit.then_some(RouterCyclesOpening::Exit));
        fields
    }

    pub(super) fn wire(self, fields: &[F128]) -> Result<RouterCycleValues, ScheduleError> {
        let mut fields = fields.iter().copied();
        let mut next = || fields.next().ok_or_else(shape_error);
        let wire = RouterCycleValues {
            rs1_value: next()?,
            rs2_value: next()?,
            rd_pre_value: next()?,
            imm: next()?,
            fall_through_pc: next()?,
            pc_plus_imm: next()?,
            pc: next()?,
            next_pc: next()?,
            variant_bits: next()?,
            variant: next()?,
            advice: self.advice.then(&mut next).transpose()?,
            straddle: {
                let load = self.straddle[0].then(&mut next).transpose()?;
                let store = self.straddle[1].then(&mut next).transpose()?;
                self.has_straddle().then(|| StraddleValues {
                    cells: None,
                    families: [load, store].map(|count| {
                        count.map(|count| StraddleFamilyValues {
                            count,
                            link: F128::zero(),
                            weight: F128::zero(),
                        })
                    }),
                })
            },
            shift_kind: next()?,
            pos_ra_0: next()?,
            pos_ra_1: next()?,
            ram_read_value: next()?,
            access_kind: next()?,
            inc: self.increment.then(&mut next).transpose()?,
            key_kind: next()?,
            branch: next()?,
            should_branch: next()?,
            exit: self.exit.then(&mut next).transpose()?,
            common_inc_link: None,
            ports: Default::default(),
        };
        if fields.next().is_some() {
            return Err(shape_error());
        }
        Ok(wire)
    }

    pub(super) fn zero_wire(self) -> Result<RouterCycleValues, ScheduleError> {
        self.wire(&vec![F128::zero(); self.openings().len()])
    }
}
