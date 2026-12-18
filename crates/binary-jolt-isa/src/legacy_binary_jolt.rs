use jolt_riscv::{JoltInstructionProfile, RV64I, RV64IM};

use crate::{BinaryJoltExtension, Profile};

/// Instruction profile declared by a Binary Jolt or upstream program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LegacyBinaryJoltProfile {
    Binary(Profile),
    Upstream(JoltInstructionProfile),
}

impl LegacyBinaryJoltProfile {
    /// Checks a production profile against the program declaration.
    /// A plain upstream RV64I or RV64IM declaration admits only its matching
    /// Binary Jolt profile without vendor extensions. Vendor profiles require
    /// a Binary Jolt declaration.
    pub fn accepts(self, selected: Profile) -> bool {
        if selected.supports_compressed() {
            return false;
        }
        match self {
            Self::Binary(declared) => declared == selected,
            Self::Upstream(declared) => {
                (declared == RV64I && selected == Profile::RV64I)
                    || (declared == RV64IM
                        && selected == Profile::RV64I.with(BinaryJoltExtension::M))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_riscv::SourceExtension;

    // keep: (e) declaration admission rejects every mismatched production profile.
    #[test]
    fn declaration_admission_checks_every_extension() {
        let extensions = [
            BinaryJoltExtension::M,
            BinaryJoltExtension::Zbc,
            BinaryJoltExtension::Xgf128,
            BinaryJoltExtension::Xkeccak,
            BinaryJoltExtension::Xbigint,
        ];
        let profile = |bits| {
            extensions
                .into_iter()
                .enumerate()
                .filter(|(index, _)| bits & (1 << index) != 0)
                .fold(Profile::RV64I, |profile, (_, extension)| {
                    profile.with(extension)
                })
        };

        for bits in 0..1 << extensions.len() {
            let profile_for_bits = profile(bits);
            let declared = LegacyBinaryJoltProfile::Binary(profile_for_bits);
            let projected = LegacyBinaryJoltProfile::Upstream(profile_for_bits.program_isa());
            for candidate in 0..1 << extensions.len() {
                assert_eq!(declared.accepts(profile(candidate)), bits == candidate);
                assert_eq!(
                    projected.accepts(profile(candidate)),
                    bits < 2 && bits == candidate
                );
            }
            assert_eq!(
                LegacyBinaryJoltProfile::Upstream(RV64I).accepts(profile(bits)),
                bits == 0
            );
            assert_eq!(
                LegacyBinaryJoltProfile::Upstream(RV64IM).accepts(profile(bits)),
                bits == 1
            );
        }

        assert!(!LegacyBinaryJoltProfile::Binary(Profile::RV64IMC).accepts(Profile::RV64IMC));
        let compressed_vendor = Profile::RV64IMC.with(BinaryJoltExtension::Xkeccak);
        assert_eq!(
            compressed_vendor.program_isa().source_extensions,
            &[
                SourceExtension::Rv64I,
                SourceExtension::Rv64M,
                SourceExtension::Rv64C,
                SourceExtension::JoltInline,
            ]
        );
    }
}
