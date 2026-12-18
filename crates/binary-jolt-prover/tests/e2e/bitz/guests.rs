//! Compiled M-extension guests with pinned ELFs and independently computed outputs.
use common::jolt_device::MemoryConfig;
use object::{File, Object, ObjectSection};
use sha2::{Digest, Sha256};

use super::{
    fixture::prepare_elf_configured_with_scheme,
    support::{counts, fixture_admission, roundtrip, MODES, RV64IM},
};

const COMPILER: &str = "rustc version 1.99.1 (58cf8f9c3 2026-10-13)";
const LINKER: &str = "Linker: LLD 23.1.1 (https://github.com/rust-lang/llvm-project.git 1b9c0d5ff9bbe7634aead059efe6b11a7eeba145)";

struct Guest {
    name: &'static str,
    elf: &'static [u8],
    sha256: &'static str,
    iterations: u64,
    seed: u64,
    output: [u64; 4],
}

// Matrix, dictionary, radix and SHA-256 vectors are frozen in mext/algorithms_tests.rs.
// The modular product uses Python's (a*b) % (2**256-189), independently of the guest limbs.
const GUESTS: [Guest; 5] = [
    Guest {
        name: "modmul256",
        elf: include_bytes!("../../../benches/guests/mext/modmul256/guest-m.elf"),
        sha256: "a2feea9b24117c28537c3b3c844478c4109afd49083ecd974064a5fef495f314",
        iterations: 1,
        seed: 0,
        output: [
            13_060_561_338_163_874_833,
            3_533_156_972_565_866_368,
            3_053_658_671_542_966_936,
            13_588_969_985_692_233_149,
        ],
    },
    Guest {
        name: "matrix-mul",
        elf: include_bytes!("../../../benches/guests/mext/matrix-mul/guest-m.elf"),
        sha256: "ceb6a55b284b14ac145f749e101442b5b5afb7f75f64f2ad8bf13232c7575dcd",
        iterations: 1,
        seed: 0,
        output: [
            15_339_941_145_438_836_714,
            10_589_857_573_837_356_886,
            8_412_022_851_212_345_009,
            16_107_441_489_176_370_693,
        ],
    },
    Guest {
        name: "hash-probe",
        elf: include_bytes!("../../../benches/guests/mext/hash-probe/guest-m.elf"),
        sha256: "8b3a7664924263a2f54c8c468f55c2c3022f7cf18578f1e426cc0877f2691eae",
        iterations: 1,
        seed: 0,
        output: [
            16_512_591_249_663_129_822,
            33,
            33,
            14_150_894_573_565_752_401,
        ],
    },
    Guest {
        name: "base-convert",
        elf: include_bytes!("../../../benches/guests/mext/base-convert/guest-m.elf"),
        sha256: "e8c7c1b933c9356b0dc70445556275872633b15a7f42db83859a9fadb08022d3",
        iterations: 1,
        seed: 0,
        output: [18_392_512_505_870_936_197, 245, 5, 399],
    },
    Guest {
        name: "sha256-chain",
        elf: include_bytes!("../../../benches/guests/mext/sha256-chain/guest-m.elf"),
        sha256: "b7850586d40f2831b3248bbac7f6301a2efc3bb853973d6db2b7f266438dacc4",
        iterations: 2,
        seed: 0x0123_4567_89ab_cdef,
        output: [
            6_994_466_004_131_965_720,
            6_670_256_063_251_013_972,
            13_036_707_838_222_970_131,
            2_079_996_925_802_150_844,
        ],
    },
];

impl Guest {
    fn check_toolchain(&self) {
        assert_eq!(hex::encode(Sha256::digest(self.elf)), self.sha256);
        let file = File::parse(self.elf).unwrap();
        let comments = file.section_by_name(".comment").unwrap().data().unwrap();
        for identity in [COMPILER, LINKER] {
            let mut comments = comments.split(|&byte| byte == 0);
            assert!(comments.any(|comment| comment == identity.as_bytes()));
        }
    }
}

#[test]
fn compiled_guests_prove_in_both_program_modes() {
    for guest in GUESTS {
        guest.check_toolchain();
        let input = [guest.iterations, guest.seed].map(u64::to_le_bytes);
        for mode in MODES {
            let prepared = prepare_elf_configured_with_scheme(
                guest.elf,
                RV64IM,
                mode,
                input.as_flattened(),
                (),
                MemoryConfig {
                    max_input_size: 16,
                    max_output_size: 32,
                    max_trusted_advice_size: 0,
                    max_untrusted_advice_size: 0,
                    stack_size: 65_536,
                    heap_size: 4096,
                    program_size: None,
                },
                None,
                &fixture_admission(RV64IM, mode),
            );
            assert_eq!(
                prepared.statement.device.outputs,
                guest.output.map(u64::to_le_bytes).as_flattened(),
                "{} {mode:?}",
                guest.name
            );
            let records = prepared.witness.integer_records().unwrap().counts();
            let (proof, _) = roundtrip(&prepared);
            assert_eq!(counts(&prepared, &proof), records.map(|count| count as u64));
        }
    }
}
