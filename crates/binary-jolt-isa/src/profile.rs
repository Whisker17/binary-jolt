use jolt_riscv::{
    JoltInstructionProfile, ProfileInstructionIndex, SourceExtension, SourceInstructionKind, RV64I,
    RV64IM,
};

/// Optional extensions in profile bit order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BinaryJoltExtension {
    M,
    Zbc,
    Xgf128,
    Xkeccak,
    Xbigint,
}

/// RV64I and the exact `jolt.success` word, with any subset of Binary Jolt extensions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Profile(u16);

impl Profile {
    pub const RV64I: Self = Self(0);

    const TEST_COMPRESSED_BIT: u16 = 1 << 5;

    /// A compressed profile for checking the ELF mode restrictions.
    #[cfg(any(test, feature = "test-utils"))]
    pub const RV64IMC: Self = Self(Self::TEST_COMPRESSED_BIT).with(BinaryJoltExtension::M);

    pub const fn with(self, extension: BinaryJoltExtension) -> Self {
        Self(self.0 | (1 << extension as u8))
    }

    pub const fn contains(self, extension: BinaryJoltExtension) -> bool {
        self.0 & (1 << extension as u8) != 0
    }

    /// The standard ISA subset for upstream APIs that take an instruction profile.
    pub const fn base_isa(self) -> JoltInstructionProfile {
        #[cfg(any(test, feature = "test-utils"))]
        if self.supports_compressed() {
            return JoltInstructionProfile {
                source_extensions: &[
                    SourceExtension::Rv64I,
                    SourceExtension::Rv64M,
                    SourceExtension::Rv64C,
                ],
                inline_extensions: &[],
            };
        }
        if self.contains(BinaryJoltExtension::M) {
            RV64IM
        } else {
            RV64I
        }
    }

    /// Projects the standard base and Inline kind for storage in an upstream Jolt program.
    /// The Binary Jolt decoder uses the full profile to admit individual vendor words.
    pub fn program_isa(self) -> JoltInstructionProfile {
        if !self.supports_source(SourceInstructionKind::Inline) {
            return self.base_isa();
        }
        #[cfg(any(test, feature = "test-utils"))]
        if self.supports_compressed() {
            return JoltInstructionProfile {
                source_extensions: &[
                    SourceExtension::Rv64I,
                    SourceExtension::Rv64M,
                    SourceExtension::Rv64C,
                    SourceExtension::JoltInline,
                ],
                inline_extensions: &[],
            };
        }
        JoltInstructionProfile {
            source_extensions: if self.contains(BinaryJoltExtension::M) {
                &[
                    SourceExtension::Rv64I,
                    SourceExtension::Rv64M,
                    SourceExtension::JoltInline,
                ]
            } else {
                &[SourceExtension::Rv64I, SourceExtension::JoltInline]
            },
            inline_extensions: &[],
        }
    }

    /// Checks whether the profile supports an instruction kind.
    /// For Inline, at least one enabled vendor extension must admit an Inline word.
    pub fn supports_source(self, kind: SourceInstructionKind) -> bool {
        if kind == SourceInstructionKind::Inline {
            return [
                BinaryJoltExtension::Zbc,
                BinaryJoltExtension::Xgf128,
                BinaryJoltExtension::Xkeccak,
                BinaryJoltExtension::Xbigint,
            ]
            .into_iter()
            .any(|extension| self.contains(extension));
        }
        kind == SourceInstructionKind::JoltSuccess || self.base_isa().supports_source(kind)
    }

    /// Returns the dense index among the admitted source instruction kinds.
    pub fn source_dense_index(
        self,
        kind: SourceInstructionKind,
    ) -> Option<ProfileInstructionIndex> {
        let index = SourceInstructionKind::ALL
            .iter()
            .copied()
            .filter(|candidate| self.supports_source(*candidate))
            .position(|candidate| candidate == kind)?;
        u16::try_from(index).ok().map(ProfileInstructionIndex)
    }

    pub const fn supports_compressed(self) -> bool {
        self.0 & Self::TEST_COMPRESSED_BIT != 0
    }

    #[cfg(feature = "image")]
    pub(crate) const fn upstream_for_success(self) -> JoltInstructionProfile {
        #[cfg(any(test, feature = "test-utils"))]
        if self.supports_compressed() {
            return JoltInstructionProfile {
                source_extensions: &[
                    SourceExtension::Rv64I,
                    SourceExtension::Rv64M,
                    SourceExtension::Rv64C,
                    SourceExtension::JoltCustom,
                ],
                inline_extensions: &[],
            };
        }
        JoltInstructionProfile {
            source_extensions: if self.contains(BinaryJoltExtension::M) {
                &[
                    SourceExtension::Rv64I,
                    SourceExtension::Rv64M,
                    SourceExtension::JoltCustom,
                ]
            } else {
                &[SourceExtension::Rv64I, SourceExtension::JoltCustom]
            },
            inline_extensions: &[],
        }
    }
}
