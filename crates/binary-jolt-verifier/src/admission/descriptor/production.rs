use super::{
    admission::CONTINUATION_ADVICE_CHUNK_CAP, ContinuationScope, DomainError,
    RegistrationDescriptor,
};
#[cfg(any(test, feature = "test-utils"))]
use super::{RecordKey, GF128_SLOT, INTEGER_SLOT, KECCAK_SLOT, ZBC_SLOT, ZICCLSM_SLOT};
#[cfg(any(test, feature = "test-utils"))]
use crate::stages::link::binary::descriptor::KeccakRecordShape;
use crate::{
    admission::bounds::{ContextBound, MAX_PUBLIC_IO_WORDS},
    advice::MAX_LOG_WORDS,
    join::{union::NODE_ADVICE_BYTES, MAX_EXECUTION_CHUNKS},
    statement::Statement,
};
use binary_jolt_arith::{Addon, Configuration};

#[cfg(feature = "test-utils")]
pub(super) const TRACE_MAX: u8 = 28;
// Placement can double the committed sheets of a full trace.
#[cfg(feature = "test-utils")]
pub(super) const COMMITTED_ROWS_MAX: u8 = TRACE_MAX + 1;
use crate::snapshot::SNAPSHOT_BITS_MAX;
#[cfg(any(test, feature = "test-utils"))]
pub(super) const GF128_CYCLES: u8 = 1;
#[cfg(any(test, feature = "test-utils"))]
pub(super) const ZBC_CYCLES: u8 = 1;

pub const RV64IM_ZICCLSM_XKECCAK: Configuration = Configuration::RV64I
    .with(Addon::M)
    .with(Addon::Zicclsm)
    .with(Addon::Xkeccak);
pub const RV64IM_ALL_XBIGINT: Configuration = Configuration::ALL_ON.with(Addon::Xbigint);

/// Statement ceilings bound by a registration descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatementCaps {
    pub snapshot_bits_max: u8,
    pub chunk_count_max: u32,
    pub public_io_words_max: u32,
    pub advice_bytes_max: u64,
}

impl StatementCaps {
    pub(super) const MAX: Self = Self {
        snapshot_bits_max: SNAPSHOT_BITS_MAX,
        chunk_count_max: MAX_EXECUTION_CHUNKS,
        public_io_words_max: MAX_PUBLIC_IO_WORDS as u32,
        advice_bytes_max: 8 << MAX_LOG_WORDS,
    };

    pub(super) const NODE: Self = Self {
        chunk_count_max: 1,
        advice_bytes_max: NODE_ADVICE_BYTES as u64,
        ..Self::MAX
    };

    pub(super) fn check(self, scope: ContinuationScope) -> Result<(), DomainError> {
        let chunk_max = match scope {
            ContinuationScope::SingleOnly | ContinuationScope::SingleAdvised => {
                Self::MAX.chunk_count_max
            }
            ContinuationScope::Advised => CONTINUATION_ADVICE_CHUNK_CAP,
            #[cfg(any(test, feature = "test-utils"))]
            ContinuationScope::TestChunks => Self::MAX.chunk_count_max,
        };
        for (valid, name) in [
            (
                (1..=chunk_max).contains(&self.chunk_count_max),
                "chunk count cap",
            ),
            (
                self.advice_bytes_max <= Self::MAX.advice_bytes_max,
                "advice bytes cap",
            ),
            (
                self.public_io_words_max <= Self::MAX.public_io_words_max,
                "public I/O cap",
            ),
            (
                self.snapshot_bits_max <= Self::MAX.snapshot_bits_max,
                "snapshot exponent cap",
            ),
        ] {
            if !valid {
                return Err(DomainError::Restriction(name));
            }
        }
        Ok(())
    }
}

impl RegistrationDescriptor {
    pub(crate) fn validate_horizon(&self, n_max: u32) -> Result<(), DomainError> {
        if !(1..=self.fields().statement_caps.chunk_count_max).contains(&n_max) {
            return Err(DomainError::Resource("execution horizon"));
        }
        Ok(())
    }

    pub(crate) fn validate_statement_caps(
        &self,
        statement: &Statement,
        advice_bytes: Option<u64>,
        n_max: Option<u32>,
    ) -> Result<(), DomainError> {
        let caps = self.fields().statement_caps;
        let _io_words = ContextBound::io_words(
            statement.device.inputs.len(),
            statement.device.outputs.len(),
            u128::from(caps.public_io_words_max),
        )
        .map_err(|_| DomainError::Resource("public I/O words"))?;
        let device = &statement.device;
        if advice_bytes.unwrap_or_default() > caps.advice_bytes_max
            || device.untrusted_advice.len() as u64 > caps.advice_bytes_max
            || device.memory_layout.max_untrusted_advice_size > caps.advice_bytes_max
        {
            return Err(DomainError::Resource("untrusted advice"));
        }
        if let Some(n_max) = n_max {
            self.validate_horizon(n_max)?;
        }
        if let Some(chunk) = &statement.continuation {
            if chunk.index() >= n_max.unwrap_or(caps.chunk_count_max) {
                return Err(DomainError::Resource("execution horizon"));
            }
            if chunk
                .snapshot_in()
                .into_iter()
                .chain(chunk.snapshot_out())
                .any(|snapshot| snapshot.n() > caps.snapshot_bits_max)
            {
                return Err(DomainError::Dimension("snapshot"));
            }
        }
        Ok(())
    }
}

/// Lower bound for planner projections over native heights. Concrete headers
/// charge every reserved slot, even when the reservation is a power of two.
#[cfg(any(test, feature = "test-utils"))]
pub fn minimum_cycles(key: RecordKey, log_rows: u8, records: u64) -> Result<u64, DomainError> {
    let least_live = |bits: u8| match bits.checked_sub(1) {
        None => Some(1),
        Some(shift) => 1_u64
            .checked_shl(u32::from(shift))
            .and_then(|live| live.checked_add(1)),
    };
    let keccak_min = KeccakRecordShape::MIN_RECORDS as u8;
    match key.component_slot {
        INTEGER_SLOT => Some(records),
        GF128_SLOT => least_live(log_rows).and_then(|live| live.checked_mul(GF128_CYCLES.into())),
        ZBC_SLOT => least_live(log_rows).and_then(|live| live.checked_mul(ZBC_CYCLES.into())),
        KECCAK_SLOT if log_rows == keccak_min => Some(1),
        KECCAK_SLOT => least_live(log_rows),
        ZICCLSM_SLOT if key.straddle_family().is_some() => least_live(log_rows),
        _ => return Err(DomainError::Declarations),
    }
    .ok_or(DomainError::Declarations)
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "the test uses valid domain data")]
mod tests {
    use super::*;
    #[cfg(feature = "test-utils")]
    use crate::{continuation::Continuation, snapshot::SnapshotIdentity};
    #[cfg(feature = "test-utils")]
    use common::jolt_device::{JoltDevice, MemoryConfig};

    #[cfg(feature = "test-utils")]
    use {super::super::rows, crate::admission::DescriptorPolicy};

    // keep: (e) a statement is bounded by the caps of its own row
    #[cfg(feature = "test-utils")]
    #[test]
    fn statement_caps_bound_advice_horizon_and_snapshots() {
        let fixture = rows::fixture(Configuration::RV64I, 1).unwrap();
        let mut fields = fixture.fields().clone();
        fields.statement_caps.snapshot_bits_max = 5;
        fields.statement_caps.public_io_words_max = 3;
        let narrow = DescriptorPolicy::experimental()
            .admit(&fields.encode())
            .unwrap();
        for row in [
            &rows::scoped_eth_block(RV64IM_ALL_XBIGINT).unwrap(),
            &rows::node().unwrap(),
            &fixture,
            narrow.descriptor(),
        ] {
            check_statement_caps(row);
        }
    }

    #[cfg(feature = "test-utils")]
    fn check_statement_caps(row: &RegistrationDescriptor) {
        let caps = row.fields().statement_caps;
        let mut statement = Statement {
            device: JoltDevice::new(&MemoryConfig {
                max_untrusted_advice_size: caps.advice_bytes_max,
                program_size: Some(8),
                ..MemoryConfig::default()
            }),
            continuation: Some(Continuation::Last {
                pc_in: 0,
                c: caps.chunk_count_max - 1,
                r_in: vec![0; row.fields().configuration.register_count()],
                snapshot_in: SnapshotIdentity::new(5, [0; 32], None).unwrap(),
            }),
        };
        let validate = |statement: &Statement, len, n_max| {
            row.validate_statement_caps(statement, Some(len), Some(n_max))
        };
        assert_eq!(
            validate(&statement, caps.advice_bytes_max, caps.chunk_count_max),
            Ok(())
        );
        assert_eq!(
            validate(&statement, caps.advice_bytes_max + 1, caps.chunk_count_max),
            Err(DomainError::Resource("untrusted advice"))
        );
        assert_eq!(
            validate(&statement, caps.advice_bytes_max, caps.chunk_count_max + 1),
            Err(DomainError::Resource("execution horizon"))
        );
        assert_eq!(
            validate(&statement, caps.advice_bytes_max, caps.chunk_count_max - 1),
            Err(DomainError::Resource("execution horizon"))
        );

        statement.device.memory_layout.max_untrusted_advice_size += 1;
        assert_eq!(
            validate(&statement, caps.advice_bytes_max, caps.chunk_count_max),
            Err(DomainError::Resource("untrusted advice"))
        );
        statement.device.memory_layout.max_untrusted_advice_size = caps.advice_bytes_max;
        let inputs = (caps.public_io_words_max as usize - 2) * 8;
        statement.device.inputs.resize(inputs, 0);
        assert_eq!(
            validate(&statement, caps.advice_bytes_max, caps.chunk_count_max),
            Ok(())
        );
        statement.device.inputs.push(0);
        assert_eq!(
            validate(&statement, caps.advice_bytes_max, caps.chunk_count_max),
            Err(DomainError::Resource("public I/O words"))
        );
        if caps.snapshot_bits_max == 5 {
            statement.device.inputs.truncate(inputs);
            if let Some(Continuation::Last { snapshot_in, .. }) = &mut statement.continuation {
                *snapshot_in = SnapshotIdentity::new(6, [0; 32], None).unwrap();
            }
            assert_eq!(
                validate(&statement, caps.advice_bytes_max, caps.chunk_count_max),
                Err(DomainError::Dimension("snapshot"))
            );
        }
    }

    // keep: (e) proof-header exponents and counts reach the port cap and cycle costs without a panic
    #[test]
    fn port_cap_never_panics() {
        use super::super::{bigint_keys, versions::port_cap};
        const EXPONENTS: [u8; 8] = [0, 1, 31, 32, 33, 63, 64, u8::MAX];
        const COUNTS: [u64; 7] = [
            0,
            1,
            (1 << 32) - 1,
            1 << 32,
            (1 << 32) + 1,
            u32::MAX as u64,
            u64::MAX,
        ];
        let plain = [
            KECCAK_SLOT,
            GF128_SLOT,
            ZBC_SLOT,
            INTEGER_SLOT,
            ZICCLSM_SLOT,
            u8::MAX,
        ]
        .map(|slot| RecordKey {
            component_slot: slot,
            class_id: 0,
        });
        for exponent in EXPONENTS {
            let cap = std::panic::catch_unwind(|| port_cap(exponent)).unwrap();
            assert_eq!(cap.ok(), 1_u64.checked_shl(u32::from(exponent)));
            for key in plain.into_iter().chain(bigint_keys()) {
                for records in COUNTS {
                    let cycles =
                        std::panic::catch_unwind(|| minimum_cycles(key, exponent, records));
                    assert!(matches!(
                        cycles.unwrap(),
                        Ok(_) | Err(DomainError::Declarations)
                    ));
                }
            }
        }
        let bigint = bigint_keys().next().unwrap();
        assert_eq!(minimum_cycles(bigint, 0, u64::MAX), Ok(u64::MAX));
        let keccak = plain[0];
        assert_eq!(minimum_cycles(keccak, 64, 0), Ok((1 << 63) + 1));
        assert_eq!(
            minimum_cycles(keccak, 65, 0),
            Err(DomainError::Declarations)
        );
    }
}
