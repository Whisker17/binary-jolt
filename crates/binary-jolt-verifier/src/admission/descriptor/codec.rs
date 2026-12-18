use super::{
    ContinuationScope, DescriptorFields, DomainError, NativePolicy, RecordDomain, RecordKey,
    RegistrationDescriptor, ResourceCaps, SizeMasks, StatementCaps, MAX_DESCRIPTOR_BYTES,
    MAX_RECORD_DOMAINS, SCHEMA_VERSION,
};
use crate::format::{read_epoch, FORMAT_EPOCH};
use binary_jolt_arith::Configuration;
#[cfg(all(feature = "keccak-precompile", target_arch = "riscv64"))]
use jolt_platform::keccak::hash::{Hasher, Intrinsics};
#[cfg(not(all(feature = "keccak-precompile", target_arch = "riscv64")))]
use sha3::{Digest, Sha3_256};

const RECORD_DOMAIN_BYTES: usize = 21;
const PREFIX_BYTES: usize = 2 + 4 + 3 * 2 + 8 + 1 + 6 * 8 + 2;
const SUFFIX_BYTES: usize = 2 + 8 + 3 * 16 + 4 + 8 + 4 + 1 + 1;

/// SHA3-256 identity of validated canonical descriptor bytes, independent of the proof hash build.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DescriptorDigest(pub [u8; 32]);

impl RegistrationDescriptor {
    /// Canonical little-endian descriptor fields.
    pub fn encode(&self) -> Vec<u8> {
        self.fields.encode()
    }

    pub fn digest(&self) -> DescriptorDigest {
        self.digest
    }
}

impl DescriptorFields {
    pub(super) fn encode(&self) -> Vec<u8> {
        let fields = self;
        let mut out = Vec::with_capacity(
            PREFIX_BYTES + SUFFIX_BYTES + RECORD_DOMAIN_BYTES * fields.record_domains.len(),
        );
        out.extend(SCHEMA_VERSION.to_le_bytes());
        out.extend(fields.format_epoch.to_le_bytes());
        for id in [
            fields.hash_suite,
            fields.commitment_backend,
            fields.parameter_set,
        ] {
            out.extend(id.to_le_bytes());
        }
        out.extend(fields.configuration.profile_word().to_le_bytes());
        out.push(fields.program_modes);
        let sizes = fields.sizes;
        for mask in [
            sizes.trace_bits,
            sizes.ram_bits,
            sizes.bytecode_bits,
            sizes.image_bits,
            sizes.static_row_bits,
            sizes.committed_row_bits,
        ] {
            out.extend(mask.to_le_bytes());
        }
        out.extend((fields.record_domains.len() as u16).to_le_bytes());
        for entry in &fields.record_domains {
            out.push(entry.key.component_slot);
            out.extend(entry.key.class_id.to_le_bytes());
            out.extend(entry.present_log_rows.to_le_bytes());
            out.push(entry.key_log_rows_max);
            out.extend(entry.max_real_records.to_le_bytes());
            out.push(u8::from(entry.allow_absent));
        }
        out.push(fields.native_policy.digit_width_max);
        out.push(fields.native_policy.digit_count_max);
        out.extend(fields.native_policy.native_sheets_max.to_le_bytes());
        for cap in [
            fields.caps.tiles,
            fields.caps.expanded_coefficients,
            fields.caps.pointer_read_entries,
        ] {
            out.extend(cap.to_le_bytes());
        }
        let caps = fields.statement_caps;
        out.extend(caps.chunk_count_max.to_le_bytes());
        out.extend(caps.advice_bytes_max.to_le_bytes());
        out.extend(caps.public_io_words_max.to_le_bytes());
        out.push(caps.snapshot_bits_max);
        match fields.continuation_scope {
            ContinuationScope::SingleOnly => out.push(0),
            ContinuationScope::Advised => out.push(2),
            ContinuationScope::SingleAdvised => out.push(3),
            #[cfg(any(test, feature = "test-utils"))]
            ContinuationScope::TestChunks => out.push(4),
        }
        out
    }

    pub(super) fn digest(&self) -> DescriptorDigest {
        DescriptorDigest::of_bytes(&self.encode())
    }
}

impl DescriptorDigest {
    pub(super) fn of_bytes(bytes: &[u8]) -> Self {
        let domain = b"binary-jolt/registration-descriptor/v1\0";
        let length = (bytes.len() as u32).to_le_bytes();
        #[cfg(all(feature = "keccak-precompile", target_arch = "riscv64"))]
        {
            let mut hash = Hasher::sha3_256(Intrinsics);
            hash.update(domain);
            hash.update(&length);
            hash.update(bytes);
            let mut digest = [0; 32];
            for (chunk, lane) in digest
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(hash.finalize())
            {
                *chunk = lane.to_le_bytes();
            }
            DescriptorDigest(digest)
        }
        #[cfg(not(all(feature = "keccak-precompile", target_arch = "riscv64")))]
        {
            let mut hash = Sha3_256::new();
            hash.update(domain);
            hash.update(length);
            hash.update(bytes);
            DescriptorDigest(hash.finalize().into())
        }
    }
}

impl RegistrationDescriptor {
    /// Parses a canonical descriptor of either supported suite.
    /// Checks the schema and epoch before enforcing the size limit and reading the body.
    pub fn decode(bytes: &[u8]) -> Result<Self, DomainError> {
        Self::new(DescriptorFields::decode(bytes)?)
    }
}

impl DescriptorFields {
    /// Parses descriptor fields without checking them.
    pub(super) fn decode(bytes: &[u8]) -> Result<Self, DomainError> {
        let oversized = bytes.len() > MAX_DESCRIPTOR_BYTES;
        let mut reader = Reader(bytes);
        if u16::from_le_bytes(reader.read()?) != SCHEMA_VERSION {
            return Err(if oversized {
                DomainError::DescriptorLength
            } else {
                DomainError::SchemaVersion
            });
        }
        reader.0 = read_epoch(reader.0)?;
        if oversized {
            return Err(DomainError::DescriptorLength);
        }
        let hash_suite = u16::from_le_bytes(reader.read()?);
        let commitment_backend = u16::from_le_bytes(reader.read()?);
        let parameter_set = u16::from_le_bytes(reader.read()?);
        let word = u64::from_le_bytes(reader.read()?);
        let configuration = word
            .checked_sub(1)
            .and_then(|mask| u16::try_from(mask).ok())
            .and_then(Configuration::from_mask)
            .ok_or(DomainError::Unknown("configuration"))?;
        let program_modes = reader.byte()?;
        let sizes = SizeMasks {
            trace_bits: u64::from_le_bytes(reader.read()?),
            ram_bits: u64::from_le_bytes(reader.read()?),
            bytecode_bits: u64::from_le_bytes(reader.read()?),
            image_bits: u64::from_le_bytes(reader.read()?),
            static_row_bits: u64::from_le_bytes(reader.read()?),
            committed_row_bits: u64::from_le_bytes(reader.read()?),
        };
        let count = usize::from(u16::from_le_bytes(reader.read()?));
        if count > MAX_RECORD_DOMAINS {
            return Err(DomainError::RecordDomains);
        }
        if reader.0.len() < count * RECORD_DOMAIN_BYTES + SUFFIX_BYTES {
            return Err(DomainError::Truncated);
        }
        let mut record_domains = Vec::with_capacity(count);
        for _ in 0..count {
            record_domains.push(RecordDomain {
                key: RecordKey {
                    component_slot: reader.byte()?,
                    class_id: u16::from_le_bytes(reader.read()?),
                },
                present_log_rows: u64::from_le_bytes(reader.read()?),
                key_log_rows_max: reader.byte()?,
                max_real_records: u64::from_le_bytes(reader.read()?),
                allow_absent: reader.boolean()?,
            });
        }
        let native_policy = NativePolicy {
            digit_width_max: reader.byte()?,
            digit_count_max: reader.byte()?,
            native_sheets_max: u64::from_le_bytes(reader.read()?),
        };
        let caps = ResourceCaps {
            tiles: u128::from_le_bytes(reader.read()?),
            expanded_coefficients: u128::from_le_bytes(reader.read()?),
            pointer_read_entries: u128::from_le_bytes(reader.read()?),
        };
        let statement_caps = StatementCaps {
            chunk_count_max: u32::from_le_bytes(reader.read()?),
            advice_bytes_max: u64::from_le_bytes(reader.read()?),
            public_io_words_max: u32::from_le_bytes(reader.read()?),
            snapshot_bits_max: reader.byte()?,
        };
        let continuation_scope = match reader.byte()? {
            0 => ContinuationScope::SingleOnly,
            2 => ContinuationScope::Advised,
            3 => ContinuationScope::SingleAdvised,
            #[cfg(any(test, feature = "test-utils"))]
            4 => ContinuationScope::TestChunks,
            _ => return Err(DomainError::Unknown("continuation scope")),
        };
        if !reader.0.is_empty() {
            return Err(DomainError::TrailingBytes);
        }
        Ok(Self {
            format_epoch: FORMAT_EPOCH,
            hash_suite,
            commitment_backend,
            parameter_set,
            configuration,
            program_modes,
            sizes,
            record_domains,
            native_policy,
            caps,
            statement_caps,
            continuation_scope,
        })
    }
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn read<const N: usize>(&mut self) -> Result<[u8; N], DomainError> {
        let (value, rest) = self
            .0
            .split_first_chunk::<N>()
            .ok_or(DomainError::Truncated)?;
        self.0 = rest;
        Ok(*value)
    }

    fn byte(&mut self) -> Result<u8, DomainError> {
        let [value] = self.read()?;
        Ok(value)
    }

    fn boolean(&mut self) -> Result<bool, DomainError> {
        match self.byte()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(DomainError::Unknown("boolean")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DomainError, RegistrationDescriptor, RECORD_DOMAIN_BYTES, SUFFIX_BYTES};
    use crate::{admission::descriptor::rows, proof::allocation_watch::watch};

    // keep: (b) a truncated descriptor must not allocate its declared records
    #[test]
    fn truncated_descriptor_with_record_count() -> Result<(), String> {
        let row = rows::node().map_err(|err| format!("node row: {err:?}"))?;
        let mut bytes = row.encode();
        bytes.truncate(
            bytes.len() - row.fields().record_domains.len() * RECORD_DOMAIN_BYTES - SUFFIX_BYTES,
        );
        let (result, allocations) = watch(|| RegistrationDescriptor::decode(&bytes));
        if !matches!(result, Err(DomainError::Truncated)) {
            return Err(format!("expected Truncated, got {result:?}"));
        }
        if allocations != 0 {
            return Err(format!("expected 0 allocations, got {allocations}"));
        }
        Ok(())
    }
}
