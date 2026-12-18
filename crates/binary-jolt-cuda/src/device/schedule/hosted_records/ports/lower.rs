//! Lowers `HostedDeviceSpec::PortCarrier` (`SymbolicPortSpec`) families into the
//! compact factored device representation for `cuda/device/hosted_records/compact_ports.{cu,cuh}`.

mod image;
pub mod schedule;

pub(super) use image::RankLayout;
pub use image::{CompactPortFamilyImage, CompactPortMemberImage, CompactRoundMembers};
pub use schedule::{schedule_member_dag, ScheduledMemberDag};

use jolt_field::F128;

use super::HostedRecordError;

#[derive(Default)]
pub struct Meta {
    pub(super) words: Vec<u32>,
}

impl Meta {
    pub(super) fn at(&self) -> Result<u32, HostedRecordError> {
        offset(self.words.len())
    }

    pub(super) fn align(&mut self, step: usize) {
        let rem = self.words.len() % step;
        if rem != 0 {
            self.words.resize(self.words.len() + (step - rem), 0);
        }
    }

    pub(super) fn extend(&mut self, words: impl IntoIterator<Item = u32>) {
        self.words.extend(words);
    }

    pub(super) fn fields(mut self) -> Vec<F128> {
        self.align(4);
        self.words
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| {
                let raw = u128::from(c[0])
                    | u128::from(c[1]) << 32
                    | u128::from(c[2]) << 64
                    | u128::from(c[3]) << 96;
                F128::from_raw(raw)
            })
            .collect()
    }
}

pub(crate) fn offset(value: usize) -> Result<u32, HostedRecordError> {
    u32::try_from(value).map_err(|_| HostedRecordError::Shape("port metadata offset exceeds u32"))
}

pub(super) fn lane_point(bits: usize, lane: usize) -> Vec<F128> {
    (0..bits)
        .map(|bit| F128::from_raw(u128::from((lane >> bit) & 1 != 0)))
        .collect()
}
