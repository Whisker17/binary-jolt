//! The verifier's view of the program: public rows and image words, or a committed key.
//! Both views derive their metadata and program digest through `describe`.
//!
//! The host port fixture shares the static row encoder for integration tests.

pub use crate::error::ProgramError;
use crate::hash_suite::{HashSuite, SuiteHasher};
use crate::{
    commitment::{BitsCommitmentScheme, StaticGeometry},
    key::{ProgramKey, ProgramMetadata},
};
use binary_jolt_arith::bytecode::{LoweringError, LoweringInstruction};
use binary_jolt_arith::{BitsRow, Bytecode, BytecodeError, Layout};

use std::sync::Arc;

pub use crate::transcript::ProgramMode;

/// The instruction set a program is proven under. A further ISA extends the bound
/// program metadata append-only, so Rv64i digests stay unchanged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Isa {
    #[default]
    Rv64i,
}

/// The machine a program is proven on: its program mode and instruction set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MachineConfig {
    pub program: ProgramMode,
    pub isa: Isa,
}

/// The proof sections a program mode admits; committed proofs carry the static geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgramShape {
    Public { log_K_bytecode: usize },
    Committed(StaticGeometry),
}

impl ProgramShape {
    pub fn log_K_bytecode(&self) -> usize {
        match self {
            Self::Public { log_K_bytecode } => *log_K_bytecode,
            Self::Committed(geometry) => geometry.log_K_bytecode(),
        }
    }
    /// The static table, present only for a committed program.
    pub fn static_geometry(&self) -> Option<StaticGeometry> {
        match self {
            Self::Public { .. } => None,
            Self::Committed(geometry) => Some(*geometry),
        }
    }
    /// The batch `memory.image` image exponent, present only for a committed program.
    pub fn log_image_words(&self) -> Option<usize> {
        self.static_geometry()
            .map(|geometry| geometry.log_image_words())
    }
}

/// Validated metadata and the canonical program digest shared by both modes.
pub struct ProgramDescription {
    pub metadata: ProgramMetadata,
    pub program_digest: [u8; 32],
}

// Expands inside each constructor to preserve the registered guest's code generation.
macro_rules! image_bounds {
    ($bytecode:ident, $image:ident, $start:ident, $words:ident) => {
        let mut previous = None;
        for &(index, value) in $image {
            if previous.is_some_and(|prior| index <= prior) {
                return Err(ProgramError::ImageOrder);
            }
            if value == 0 {
                return Err(ProgramError::ImageZero);
            }
            let address =
                u128::from($bytecode.lowest_address()) + u128::from(WORD_BYTES) * u128::from(index);
            if address >= 1_u128 << 64 {
                return Err(ProgramError::ImageAddressOverflow);
            }
            previous = Some(index);
        }
        let ($start, $words) = match ($image.first(), $image.last()) {
            (Some(&(first, _)), Some(&(last, _))) => {
                (first, u128::from(last) - u128::from(first) + 1)
            }
            _ => (
                RAM_START_ADDRESS
                    .checked_sub($bytecode.lowest_address())
                    .ok_or(ProgramError::ImageStart)?
                    / WORD_BYTES,
                0,
            ),
        };
    };
}

/// Validates the image and bytecode PC range before deriving metadata and digest.
/// Image indices count RAM words above the bytecode's lowest address.
pub fn describe(
    bytecode: &Bytecode,
    image: &[(u64, u64)],
    entry_pc: u64,
) -> Result<ProgramDescription, ProgramError> {
    let configuration = bytecode.configuration();
    image_bounds!(bytecode, image, image_start, image_words);
    let metadata = ProgramMetadata {
        pad_index: bytecode.pad_index().map(|i| i as u64),
        profile: StaticProfile::new(configuration),
        pc_base: bytecode.pc_base(),
        entry_pc,
        geometry: StaticGeometry::for_image_words(configuration, bytecode.log_K(), image_words)?,
        extent: bytecode.extent(),
        lowest_address: bytecode.lowest_address(),
        image_start,
        families: FamilyEntry::of(configuration),
    };
    metadata.validate()?;
    if !bytecode.check_pad_predecessors() {
        return Err(KeyError::PadPredecessor.into());
    }
    let program_digest = program_digest(bytecode, image, metadata.lowest_address);
    Ok(ProgramDescription {
        metadata,
        program_digest,
    })
}

/// Encodes every bytecode row into the leading rows of `rows`, one row per
/// bytecode address.
pub fn encode_bytecode(bytecode: &Bytecode, rows: &mut [BitsRow]) -> Result<(), ProgramError> {
    let codec = Codec::for_configuration(
        bytecode.configuration(),
        bytecode.lowest_address(),
        bytecode.pc_base(),
    );
    encode_rows!(bytecode, rows, codec);
    Ok(())
}

/// Hashes the text and validated image of a committed program, excluding continuation padding.
/// The domain distinguishes RV64I, the Pair-lane schema and the other configured profiles.
/// Program digests use SHA3-256 under every suite: a program exists before a
/// registration selects its suite, and the key digest binds the suite.
fn program_digest(bytecode: &ProgramText, image: &[(u64, u64)], lowest_address: u64) -> [u8; 32] {
    let mut hash = SuiteHasher::new(HashSuite::Sha3_256);
    hash.update(if bytecode.configuration() == Configuration::RV64I {
        &b"binary-jolt-program-v1"[..]
    } else if bytecode.configuration().xgf128() {
        &b"binary-jolt-program-v1-pair"[..]
    } else {
        &b"binary-jolt-program-v1-configured"[..]
    });
    let count = bytecode
        .decoded_rows()
        .iter()
        .filter(|row| row.variant.is_some())
        .count();
    hash.update((count as u64).to_le_bytes());
    for (index, row) in bytecode.decoded_rows().iter().enumerate() {
        if let Some(variant) = row.variant {
            hash.update(row.pc.to_le_bytes());
            let op = bytecode.family_opcode(index).unwrap_or(variant as u8);
            hash.update([op, row.rs1, row.rs2, row.rd]);
            hash.update(row.source_imm(lowest_address).to_le_bytes());
        }
    }
    hash.update((image.len() as u64).to_le_bytes());
    for &(index, value) in image {
        hash.update((lowest_address + WORD_BYTES * index).to_le_bytes());
        hash.update(value.to_le_bytes());
    }
    hash.finalize()
}

/// A program the verifier holds in full: encoded bytecode rows and nonzero image words.
pub struct PublicProgram {
    metadata: ProgramMetadata,
    program_digest: [u8; 32],
    digest: [u8; 32],
    rows: Arc<Vec<BitsRow>>,
    image: Vec<(u64, u64)>,
}

impl PublicProgram {
    /// Lowers `instructions` under `layout`'s configuration and builds the public
    /// program. A source instruction, lane row or call of an add-on outside the
    /// configuration is rejected with [`ProgramError::AbsentFamily`], as key
    /// derivation rejects it in committed mode.
    pub fn lower(
        instructions: &[LoweringInstruction],
        layout: &Layout,
        image: Vec<(u64, u64)>,
        entry_pc: u64,
    ) -> Result<Self, ProgramError> {
        let bytecode = Bytecode::preprocess_descriptors(instructions, layout).map_err(|error| {
            if let BytecodeError::Lowering(LoweringError::AbsentFamily { family }) = error {
                ProgramError::AbsentFamily { family }
            } else {
                ProgramError::Bytecode(error)
            }
        })?;
        Self::new(&bytecode, image, entry_pc)
    }

    /// Encodes the rows of the configuration. The digest binds the program
    /// digest, the eight metadata words and the family list, each entry its kind in
    /// 2 bytes little-endian and its `n_max` in 1 byte; with no families the input is
    /// the 133 bytes of the `rv64i` digest.
    pub fn new(
        bytecode: &Bytecode,
        image: Vec<(u64, u64)>,
        entry_pc: u64,
    ) -> Result<Self, ProgramError> {
        let ProgramDescription {
            metadata,
            program_digest,
        } = describe(bytecode, &image, entry_pc)?;
        let mut rows = Vec::new();
        rows.try_reserve_exact(bytecode.rows().len())
            .map_err(|_| ProgramError::Allocation)?;
        rows.resize(bytecode.rows().len(), BitsRow::default());
        encode_bytecode(bytecode, &mut rows)?;
        let mut hash = SuiteHasher::new(HashSuite::Sha3_256);
        hash.update(b"binary-jolt-public-program-f128-ud-v1");
        hash.update(program_digest);
        for word in metadata.words() {
            hash.update(word.to_le_bytes());
        }
        for family in &metadata.families {
            hash.update(family.kind.to_le_bytes());
            hash.update([family.n_max]);
        }
        let mut extension = Vec::new();
        metadata.write_continuation(&mut extension);
        hash.update(&extension);
        Ok(Self {
            digest: hash.finalize(),
            metadata,
            program_digest,
            rows: Arc::new(rows),
            image,
        })
    }
    pub fn metadata(&self) -> &ProgramMetadata {
        &self.metadata
    }
    pub fn program_digest(&self) -> &[u8; 32] {
        &self.program_digest
    }
    /// Binds the program digest and metadata; the preamble absorbs it.
    pub fn digest(&self) -> &[u8; 32] {
        &self.digest
    }
    /// The `2^log_K_bytecode` encoded bytecode rows.
    pub fn rows(&self) -> &Arc<Vec<BitsRow>> {
        &self.rows
    }
    pub fn image(&self) -> &[(u64, u64)] {
        &self.image
    }
}

/// The program view held by verifier preprocessing.
pub enum Program<S: BitsCommitmentScheme> {
    Public(Arc<PublicProgram>),
    Committed(Arc<ProgramKey<S>>),
}

impl<S: BitsCommitmentScheme> Program<S> {
    /// Public program identity or the digest of the complete trusted program key.
    pub fn binding_digest(&self) -> &[u8; 32] {
        match self {
            Self::Public(program) => program.digest(),
            Self::Committed(key) => key.digest(),
        }
    }

    pub fn metadata(&self) -> &ProgramMetadata {
        match self {
            Self::Public(program) => program.metadata(),
            Self::Committed(key) => key.metadata(),
        }
    }
    pub fn mode(&self) -> ProgramMode {
        match self {
            Self::Public(_) => ProgramMode::Public,
            Self::Committed(_) => ProgramMode::Committed,
        }
    }
    pub fn key(&self) -> Option<&Arc<ProgramKey<S>>> {
        match self {
            Self::Public(_) => None,
            Self::Committed(key) => Some(key),
        }
    }
    pub fn public(&self) -> Option<&Arc<PublicProgram>> {
        match self {
            Self::Public(program) => Some(program),
            Self::Committed(_) => None,
        }
    }
    /// The proof sections this program admits.
    pub fn shape(&self) -> ProgramShape {
        let geometry = self.metadata().geometry;
        match self {
            Self::Public(_) => ProgramShape::Public {
                log_K_bytecode: geometry.log_K_bytecode(),
            },
            Self::Committed(_) => ProgramShape::Committed(geometry),
        }
    }
}

// Counted-node ELFs include the source locations of the program types above.
use crate::key::{FamilyEntry, KeyError, StaticProfile};
use binary_jolt_arith::{Codec, Configuration, WORD_BYTES};
use common::constants::RAM_START_ADDRESS;

use encoding::encode_rows;

mod encoding {
    macro_rules! encode_rows {
        ($bytecode:expr, $rows:ident, $codec:ident) => {
            let expected = $bytecode.rows().len();
            let actual = $rows.len();
            for (row, destination) in $bytecode.rows().iter().zip(
                $rows
                    .get_mut(..expected)
                    .ok_or(ProgramError::StaticRows { expected, actual })?,
            ) {
                *destination = $codec.encode(row)?;
            }
        };
    }
    pub(super) use encode_rows;
}

mod ports;
pub use ports::PortProgram;
use ports::ProgramText;

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests inspect literal fixtures"
)]
pub(crate) mod tests {
    use super::*;
    use crate::admission::Admission;
    use crate::statement::tests::{bytecode, EmptyWire, FixtureScheme};
    use binary_jolt_arith::Layout;
    use binary_jolt_arith::MemoryFamily;
    use jolt_riscv::SourceInstruction;

    // keep: (a) continuation padding preserves source program identity
    #[test]
    fn pad_growth_preserves_source_digest() {
        use binary_jolt_arith::Addon;
        use binary_jolt_isa::decode_instruction;
        use binary_jolt_isa::{BinaryJoltExtension, Profile};

        let profile = Profile::RV64I.with(BinaryJoltExtension::Xgf128);
        // The grown PC range ends exactly at 2^64; the original table is full:
        // the extent fills the bytecode domain.
        let pc_base = u64::MAX - 16_383;
        let extent = 2048;
        let last = extent - 1;
        let decoded = [(0, 0xc041_030b), (1, 0x0061_31a3), (last, 0x0000_0073)]
            .into_iter()
            .map(|(index, word)| {
                decode_instruction(word, pc_base + 4 * index as u64, false, &profile).unwrap()
            })
            .collect::<Vec<_>>();
        let gf = Configuration::RV64I
            .with(Addon::Zicclsm)
            .with(Addon::Xgf128);
        let image = [(1, 0x1234), (3, 0x5678)];
        for configuration in [gf, gf.with(Addon::M)] {
            let layout = Layout::new_with_configuration(11, 6, 0x1000, configuration).unwrap();
            let original = Bytecode::preprocess(&decoded, &layout).unwrap();
            let before = describe(&original, &image, pc_base).unwrap();
            let first = original.rows()[0];
            let store = original.rows()[1];
            let stall = original.rows()[last];
            assert!(first.pair);
            let opcode = original.family_opcode(0);
            assert_eq!(original.extent(), 2048);

            let padded = original.with_continuations().unwrap();
            assert_eq!(padded.log_K(), 12);
            assert_eq!(padded.pad_index(), Some(extent));
            assert_eq!(padded.rows()[0], first);
            assert_eq!(padded.rows()[last], stall);
            assert!(padded.rows()[extent].exit);
            assert_eq!(padded.family_opcode(0), opcode);
            assert_eq!(padded.rows()[1], store);
            let public = PublicProgram::new(&padded, image.into(), pc_base).unwrap();
            assert_eq!(public.metadata().pc_base, before.metadata.pc_base);
            assert_eq!(public.metadata().extent, before.metadata.extent);
            assert_eq!(
                public.metadata().lowest_address,
                before.metadata.lowest_address
            );
            assert_eq!(public.program_digest(), &before.program_digest);
        }
    }

    // keep: (d) public preamble digests bind family lists and continuation padding
    #[test]
    fn configured_public_programs_bind_their_family_lists() {
        use binary_jolt_arith::Addon;
        use jolt_riscv::{NormalizedOperands, SourceInstructionKind as Kind, SourceInstructionRow};
        let source = SourceInstruction::new(
            Kind::ADD,
            SourceInstructionRow {
                address: 0,
                operands: NormalizedOperands {
                    rs1: Some(0),
                    rs2: Some(0),
                    rd: Some(1),
                    imm: 0,
                },
                inline: None,
                is_compressed: false,
            },
        );
        let lower = |configuration| {
            let layout = Layout::new_with_configuration(11, 6, 0, configuration).unwrap();
            Bytecode::preprocess(std::slice::from_ref(&source), &layout).unwrap()
        };
        let rv64i = PublicProgram::new(&lower(Configuration::RV64I), Vec::new(), 0).unwrap();
        // Each configuration's family entries as (kind, n_max), from the
        // precompile family numbers.
        for (configuration, entries) in [
            (Configuration::RV64I, &[][..]),
            (
                Configuration::RV64I.with(Addon::Zicclsm),
                &[(9, 32), (10, 32)],
            ),
            (Configuration::RV64I.with(Addon::Zbc), &[(4_u16, 32_u8)]),
            (Configuration::RV64I.with(Addon::M), &[(3, 32)]),
            (Configuration::RV64I.with(Addon::Xgf128), &[(1, 32)]),
        ] {
            let code = lower(configuration);
            let program = PublicProgram::new(&code, Vec::new(), 0).unwrap();
            let codec =
                Codec::for_configuration(configuration, code.lowest_address(), code.pc_base());
            assert_eq!(program.rows().len(), code.rows().len());
            for (row, source) in program.rows().iter().zip(code.rows()) {
                assert_eq!(*row, codec.encode(source).unwrap());
            }
            let mut input = b"binary-jolt-public-program-f128-ud-v1".to_vec();
            input.extend_from_slice(program.program_digest());
            for word in program.metadata().words() {
                input.extend_from_slice(&word.to_le_bytes());
            }
            assert_eq!(input.len(), 133);
            for &(kind, n_max) in entries {
                input.extend_from_slice(&kind.to_le_bytes());
                input.push(n_max);
            }
            assert_eq!(input.len(), 133 + 3 * entries.len());
            let mut hash = SuiteHasher::new(HashSuite::Sha3_256);
            hash.update(&input);
            let digest: [u8; 32] = hash.finalize();
            assert_eq!(*program.digest(), digest, "{configuration}");
            if configuration != Configuration::RV64I {
                assert_ne!(program.digest(), rv64i.digest(), "{configuration}");
            }
            if configuration == Configuration::RV64I.with(Addon::Xgf128) {
                let padded =
                    PublicProgram::new(&code.with_continuations().unwrap(), Vec::new(), 0).unwrap();
                assert_eq!(padded.program_digest(), program.program_digest());
                input.extend(b"binary-jolt/key-continuation/v1\0\x01\0\0\0\0\0\0\0");
                let mut hash = SuiteHasher::new(HashSuite::Sha3_256);
                hash.update(input);
                let expected: [u8; 32] = hash.finalize();
                assert_eq!(*padded.digest(), expected);
                assert_ne!(padded.digest(), program.digest());
            }
        }
    }

    // keep: (e) public lowering rejects instructions from absent families
    #[test]
    fn public_lowering_rejects_absent_families() {
        use binary_jolt_arith::bytecode::LoweringInstruction;
        use binary_jolt_arith::{Addon, Mode};
        use jolt_program::image::decode::decode_instruction;
        use jolt_riscv::RV64IMAC_JOLT;
        let zicclsm = Configuration::RV64I.with(Addon::Zicclsm);
        let layout =
            |configuration| Layout::new_with_configuration(11, 6, 0x1000, configuration).unwrap();
        let decode = |word| {
            LoweringInstruction::Source(
                decode_instruction(word, 0x100, false, RV64IMAC_JOLT).unwrap(),
            )
        };
        // DIV x0, x1, x2: family 3 of M, whatever its destination.
        let div = decode(0x0220_c033);
        let lane = LoweringInstruction::Family {
            pc: 0x100,
            mode: Mode::Gf(0),
            rs1: 4,
            rs2: 6,
            rd: 2,
        };
        let call = LoweringInstruction::Call {
            family: MemoryFamily::Keccak,
            pc: 0x100,
            flavour: 0,
        };
        let carryless = LoweringInstruction::Family {
            pc: 0x100,
            mode: Mode::Cl(0),
            rs1: 1,
            rs2: 2,
            rd: 3,
        };
        for (instruction, configuration, family) in [
            (div, zicclsm, 3),
            (lane, zicclsm, 1),
            (call, zicclsm, 2),
            (carryless, Configuration::RV64I.with(Addon::M), 4),
        ] {
            assert_eq!(
                PublicProgram::lower(&[instruction], &layout(configuration), Vec::new(), 0x100)
                    .err(),
                Some(ProgramError::AbsentFamily { family }),
                "{configuration}"
            );
        }
        // ADD x1, x0, x0 lowers under zicclsm.
        let add = decode(0x0000_00b3);
        let program = PublicProgram::lower(&[add], &layout(zicclsm), Vec::new(), 0x100).unwrap();
        assert_eq!(
            program.metadata().families,
            [9, 10].map(|kind| FamilyEntry { kind, n_max: 32 })
        );
    }

    // keep: (e) typed family modes are validated even when rd is x0
    #[test]
    fn typed_family_modes_are_validated_before_digest_opcode_and_x0_rewrite() {
        use binary_jolt_arith::{Addon, Mode};

        let configuration = Configuration::RV64I
            .with(Addon::M)
            .with(Addon::Zbc)
            .with(Addon::Xgf128);
        let layout = Layout::new_with_configuration(4, 6, 0x1000, configuration).unwrap();
        let modes = (32..=63).map(Mode::Cl).chain((29..=60).map(Mode::Gf));
        for mode in modes.chain([Mode::Cl(u8::MAX), Mode::Gf(u8::MAX)]) {
            for rd in [0, 2] {
                let instruction = LoweringInstruction::Family {
                    pc: 0x100,
                    mode,
                    rs1: 4,
                    rs2: 6,
                    rd,
                };
                assert!(matches!(
                    PublicProgram::lower(&[instruction], &layout, Vec::new(), 0x100),
                    Err(ProgramError::Bytecode(BytecodeError::Lowering(
                        LoweringError::Mode { mode: actual }
                    ))) if actual == mode
                ));
            }
        }
    }

    // keep: (e) bigint lowering rejects reserved and disabled flavours
    #[test]
    fn typed_bigint_calls_reject_reserved_and_disabled_flavours() {
        use binary_jolt_arith::Addon;

        let layout =
            |configuration| Layout::new_with_configuration(4, 6, 0x1000, configuration).unwrap();
        let base = Configuration::RV64I;
        let bigint = layout(base.with(Addon::Xbigint));
        let call = |flavour| LoweringInstruction::Call {
            pc: 0x100,
            family: MemoryFamily::Bigint,
            flavour,
        };
        for flavour in 10..=u8::MAX {
            assert!(matches!(
                PublicProgram::lower(&[call(flavour)], &bigint, Vec::new(), 0x100),
                Err(ProgramError::Bytecode(BytecodeError::Lowering(
                    LoweringError::Flavour { flavour: actual }
                ))) if actual == flavour
            ));
        }
        assert!(matches!(
            PublicProgram::lower(
                &[call(0)],
                &layout(base.with(Addon::Xkeccak)),
                Vec::new(),
                0x100
            ),
            Err(ProgramError::AbsentFamily { family: 6 })
        ));
    }

    // keep: (d) source program digest against the independently encoded all-on vector
    #[test]
    fn all_on_program_digest_is_a_literal() {
        use binary_jolt_arith::bytecode::LoweringInstruction;
        use binary_jolt_arith::Mode;
        use jolt_program::image::decode::decode_instruction;
        use jolt_riscv::RV64IMAC_JOLT;
        let decode = |word, pc| {
            LoweringInstruction::Source(decode_instruction(word, pc, false, RV64IMAC_JOLT).unwrap())
        };
        // The list of the expansion layout criterion: LD, LW, SH, LD x0, DIVU,
        // MUL, DIV x0, FMUL128 x2, x4, x6 and one KECCAKF call.
        let instructions = [
            decode(0x0002_b183, 0x100),
            decode(0x0002_a203, 0x104),
            decode(0x0062_9023, 0x108),
            decode(0x0002_b003, 0x10c),
            decode(0x0262_d1b3, 0x110),
            decode(0x0262_81b3, 0x114),
            decode(0x0262_c033, 0x118),
            LoweringInstruction::Family {
                pc: 0x11c,
                mode: Mode::Gf(0),
                rs1: 4,
                rs2: 6,
                rd: 2,
            },
            LoweringInstruction::Call {
                family: MemoryFamily::Keccak,
                pc: 0x120,
                flavour: 0,
            },
        ];
        let layout = Layout::new_with_configuration(11, 6, 0x1000, Configuration::ALL_ON).unwrap();
        let production = Bytecode::preprocess_descriptors(&instructions, &layout).unwrap();
        assert_eq!(production.family_opcode(8), Some(96));
        assert!(production.rows().iter().all(|row| row.tag.is_none()));
        let description = describe(&production, &[], 0x100).unwrap();
        sha3_fixtures::check_configured_digest(&description.program_digest);
        assert_eq!(
            description.metadata.families,
            [1, 2, 3, 4, 9, 10].map(|kind| FamilyEntry { kind, n_max: 32 })
        );
    }

    // keep: (e) public program construction rejects invalid memory images
    #[test]
    fn public_program_encodes_rows_and_binds_digest_and_metadata() {
        let bytecode = bytecode(RAM_START_ADDRESS - 16);
        let program = PublicProgram::new(&bytecode, vec![(2, 0x6f)], bytecode.pc_base()).unwrap();
        let codec = Codec::new(bytecode.lowest_address(), bytecode.pc_base());
        assert_eq!(program.rows().len(), 2);
        for (row, source) in program.rows().iter().zip(bytecode.rows()) {
            assert_eq!(*row, codec.encode(source).unwrap());
        }
        let mut hash = SuiteHasher::new(HashSuite::Sha3_256);
        hash.update(b"binary-jolt-public-program-f128-ud-v1");
        hash.update(program.program_digest());
        for word in program.metadata().words() {
            hash.update(word.to_le_bytes());
        }
        let digest: [u8; 32] = hash.finalize();
        assert_eq!(*program.digest(), digest);
        let admission = Admission::fixture::<FixtureScheme>(
            program.metadata().profile.configuration(),
            ProgramMode::Committed,
        );
        let key = ProgramKey::<FixtureScheme>::new_descriptor(
            &(),
            admission.selected_row().digest(),
            *program.program_digest(),
            program.metadata().clone(),
            EmptyWire,
            &admission,
        )
        .unwrap();
        assert_ne!(key.digest(), program.digest());
        let moved = PublicProgram::new(&bytecode, vec![(3, 0x6f)], bytecode.pc_base()).unwrap();
        assert_ne!(moved.program_digest(), program.program_digest());
        assert_ne!(moved.digest(), program.digest());
        for (image, expected) in [
            (vec![(2, 1), (2, 2)], ProgramError::ImageOrder),
            (vec![(2, 0)], ProgramError::ImageZero),
            (
                vec![(0x1fff_ffff_f000_0002, 1)],
                ProgramError::ImageAddressOverflow,
            ),
        ] {
            assert_eq!(
                PublicProgram::new(&bytecode, image, bytecode.pc_base()).err(),
                Some(expected)
            );
        }
    }

    mod sha3_fixtures {
        fn decode_hex(hex: &str) -> [u8; 32] {
            std::array::from_fn(|i| {
                u8::from_str_radix(hex.get(2 * i..2 * i + 2).unwrap(), 16).unwrap()
            })
        }

        pub(super) fn check_configured_digest(digest: &[u8; 32]) {
            // Python hashlib SHA3-256 of an independent 223-byte input:
            // the v1-pair label, the count 9, then (pc, op, rs1, rs2, rd, imm) with the
            // merged row's operand slots, base in rs2 and store data in rd, and
            // each advice row's mode code in imm:
            // (0x100, 18, 0, 5, 3, 0), (0x104, 17, 0, 5, 4, 0), (0x108, 23, 0, 5,
            // 6, 0), (0x10c, 43, 0, 5, 0, 0), (0x110, 69, 5, 6, 3, 5), (0x114, 64,
            // 5, 6, 3, 0), (0x118, 68, 5, 6, 0, 0), (0x11c, 83, 4, 6, 2, 263) and
            // the port call (0x120, 96, 10, 11, 12, 512), then no image.
            let hex = "c4f0335912372ea977becf78aa819a9deb33844ae7ee007b7d6b9337f2a83249";
            assert_eq!(*digest, decode_hex(hex));
        }
    }
}
