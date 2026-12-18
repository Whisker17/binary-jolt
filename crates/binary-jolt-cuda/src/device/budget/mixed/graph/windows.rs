//! Cooperative interpreter boundaries for the T26, RAM25, Bytecode19 schedule.
use std::ops::Range;

use super::{Error, Id, Joint};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Fence {
    Bind,
    Partials,
    Reduction,
    Draw,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Driver {
    pub grid: Id,
    pub rounds: Range<u16>,
    pub fences: [Fence; 4],
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Windows {
    pub drivers: Vec<Driver>,
    pub output: Option<Range<u16>>,
    pub registers: Range<u16>,
    /// Native first, followed by members in verifier order. Scalars end at the common terminal.
    pub bytecode: Vec<Range<u16>>,
}

impl Joint {
    pub(super) fn bytecode_driver(self) -> &'static str {
        if self.ports {
            "ports.driver"
        } else if self.k.is_some() {
            "k.driver"
        } else {
            "bytecode.driver"
        }
    }

    /// The first round of a resumed grid consumes the preceding grid's draw.
    /// The enclosing grid performs each fence even when a member is padding.
    pub fn windows(self, hosted: &[u16]) -> Result<Windows, Error> {
        self.validate()?;
        let lengths = std::iter::once(19).chain(hosted.iter().copied());
        let end = lengths.clone().fold(19, u16::max);
        let bytecode = lengths.map(|n| end - n..end).collect();
        let drivers = [
            ("ram.driver", 0, 0..10),
            ("ram.driver", 1, 10..20),
            ("ram.driver", 2, 20..51),
            ("value.driver", 0, 0..26),
            (self.bytecode_driver(), 0, 0..end),
        ]
        .map(|(op, index, rounds)| Driver {
            grid: Id::new(op, index),
            rounds,
            fences: [Fence::Bind, Fence::Partials, Fence::Reduction, Fence::Draw],
        })
        .into();
        Ok(Windows {
            drivers,
            output: (!self.role.has_output()).then_some(0..25),
            registers: 20..51,
            bytecode,
        })
    }
}
