#![expect(
    clippy::unwrap_used,
    reason = "a caught panic fails the test through unwrap"
)]

use crate::{Bytecode, BytecodeRow, Codec, CodecError, Configuration, Layout, Variant};
use jolt_program::image::decode::decode_instruction;
use jolt_riscv::RV64IMAC_JOLT;

const RETIRED: [usize; 3] = [47, 48, 49];
const CAPTURE: [Variant; 2] = [Variant::CAPADDR, Variant::CAPRET];

// keep: (a) fused Zicclsm straddles: no configuration reaches the capture ROM, CAPADDR/CAPRET or a register above x31
#[test]
fn capture_rom_is_unreachable_for_every_configuration() {
    // LD x3,7(x5); SW x6,6(x5); LH x0,7(x5): every straddle shape, then a halt loop.
    let words = [0x0072_b183, 0x0062_a323, 0x0072_9003, 0x0000_006f];
    let source = words
        .into_iter()
        .zip((0x100..).step_by(4))
        .map(|(word, pc)| decode_instruction(word, pc, false, RV64IMAC_JOLT).unwrap())
        .collect::<Vec<_>>();
    for configuration in Configuration::ALL {
        assert!(configuration.variants().all(|v| !CAPTURE.contains(&v)));
        assert_eq!(configuration.register_count(), 32, "{configuration}");
        assert!(configuration.register_names().all(|name| name < 32));
        let layout = Layout::new_with_configuration(11, 6, 0x1000, configuration).unwrap();
        let code = Bytecode::preprocess(&source, &layout).unwrap();
        assert_eq!(
            (code.extent(), code.rows().get(4).unwrap().variant),
            (4, None),
            "{configuration}"
        );
        assert!(code
            .rows()
            .iter()
            .all(|row| row.variant.is_none_or(|v| !CAPTURE.contains(&v))));
    }
}

// keep: (e) the variant decoder, every configuration and the codec refuse retired variant, access and register IDs
#[test]
fn retired_ids_stay_reserved() {
    assert_eq!(CAPTURE.map(|v| v as u8), [44, 45]);
    assert_eq!(Variant::ADVICE as u8, 46);
    assert_eq!(Variant::from_index(50), Some(Variant::SUCCESS));
    for index in RETIRED {
        assert_eq!(Variant::from_index(index), None);
    }
    for configuration in Configuration::ALL {
        assert!(configuration
            .variants()
            .all(|v| !RETIRED.contains(&v.index())));
        assert!(configuration.access_kinds().all(|k| k.index() != 14));
        let codec = Codec::for_configuration(configuration, 0, 0);
        for variant in CAPTURE {
            let row = BytecodeRow {
                variant: Some(variant),
                ..BytecodeRow::default()
            };
            assert_eq!(codec.encode(&row), Err(CodecError::Variant));
        }
        for register in 32..=36 {
            let row = BytecodeRow {
                variant: Some(Variant::ADD),
                rd: register,
                ..BytecodeRow::default()
            };
            assert_eq!(
                codec.encode(&row),
                Err(CodecError::RegisterOutOfRange { register }),
                "{configuration} x{register}"
            );
        }
    }
}

// keep: (e) trace-derived word extents reach the port RAM floor without a panic
#[test]
fn port_ram_floor_never_panics() {
    const EXTENTS: [u64; 8] = [
        0,
        1,
        (1 << 32) - 1,
        1 << 32,
        (1 << 32) + 1,
        u32::MAX as u64,
        u64::MAX,
        usize::MAX as u64,
    ];
    for configuration in Configuration::ALL {
        for extent in EXTENTS {
            let exponent =
                std::panic::catch_unwind(|| configuration.ram_exponent([extent])).unwrap();
            match exponent {
                Some(exponent) => assert!(exponent < 64 && extent <= 1 << exponent),
                None => assert!(extent > 1 << 63, "{configuration} {extent}"),
            }
        }
    }
}
