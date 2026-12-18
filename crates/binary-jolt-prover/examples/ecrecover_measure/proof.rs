use super::{input, key_bytes, memory_config, signature, Result};
use binary_jolt_arith::{Addon, Bytecode, Configuration, MemoryCall, Mode};
use binary_jolt_isa::DecodeMode;
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt, Execution, Program};
use common::jolt_device::MemoryConfig;
use ecrecover_guest::{batch, recover, verify, Signature, Software, N, ONE, P, U256, ZERO};
use jolt_program::execution::TraceOutput;
use sha3::{Digest, Keccak256};
use std::{error::Error, str::FromStr};

#[path = "sample.rs"]
mod sample;
#[path = "scale.rs"]
mod scale;
pub(super) use sample::{sample, sample_chunks};
pub(super) use scale::scale;

#[derive(Clone, Copy)]
pub(super) enum Arm {
    Software,
    Precompile,
}

impl FromStr for Arm {
    type Err = Box<dyn Error + Send + Sync>;

    fn from_str(name: &str) -> Result<Self> {
        match name {
            "software" => Ok(Self::Software),
            "precompile" => Ok(Self::Precompile),
            _ => Err("expected software or precompile".into()),
        }
    }
}

impl Arm {
    fn name(self) -> &'static str {
        match self {
            Self::Software => "software",
            Self::Precompile => "precompile",
        }
    }

    fn configuration(self) -> Configuration {
        let rv64im = Configuration::RV64I.with(Addon::M);
        match self {
            Self::Software => rv64im,
            Self::Precompile => rv64im.with(Addon::Xbigint),
        }
    }
}

fn run_trace(elf: &[u8], program: &Program, input: &[u8]) -> Result<TraceOutput<Execution>> {
    Ok(trace_adapt(
        elf,
        input,
        &program.memory_config,
        DecodeMode::Strict,
        &program.bytecode,
        &program.image,
        program.entry_pc,
    )?)
}

fn checked_key(output: &TraceOutput<Execution>) -> Result<()> {
    const ADDRESS: [u8; 20] = [
        0x71, 0x56, 0x52, 0x6f, 0xbd, 0x7a, 0x3c, 0x72, 0x96, 0x9b, 0x54, 0xf6, 0x4e, 0x42, 0xc1,
        0x0f, 0xbb, 0x76, 0x8c, 0x8a,
    ];
    let expected = recover(&mut Software, &signature()).ok_or("host recovery failed")?;
    let expected = key_bytes(&expected);
    if output.device.panic
        || output.device.outputs != batch::digest([expected])
        || Keccak256::digest(expected)[12..] != ADDRESS
    {
        return Err("guest output differs from the recovery vector".into());
    }
    Ok(())
}

#[derive(Debug, Default, PartialEq, Eq)]
struct CallCounts {
    m: usize,
    mulmod: [u64; 2],
    invmod: [u64; 2],
    cycles: usize,
}

fn call_counts(bytecode: &Bytecode, output: &TraceOutput<Execution>) -> Result<CallCounts> {
    let mut counts = CallCounts::default();
    for fact in output
        .trace
        .facts
        .iter()
        .take(output.dimensions.trace_length)
    {
        let row = bytecode
            .rows()
            .get(fact.bytecode_index as usize)
            .ok_or("missing bytecode row")?;
        counts.m += usize::from(matches!(row.mode, Some(Mode::Mul(_))));
        if let Some(MemoryCall::Bigint(flavour)) = row.call {
            let calls = if flavour.is_inverse() {
                &mut counts.invmod
            } else {
                &mut counts.mulmod
            };
            *calls
                .get_mut(flavour.prime_slot())
                .ok_or("unexpected recovery modulus")? += 1;
            counts.cycles += 1;
        }
    }
    Ok(counts)
}

fn check_calls(arm: Arm, counts: &CallCounts) -> Result<()> {
    let correct = match arm {
        Arm::Software => counts.m > 0 && counts.mulmod == [0; 2] && counts.invmod == [0; 2],
        Arm::Precompile => counts.mulmod.iter().sum::<u64>() == 2475 && counts.invmod == [1, 1],
    };
    if !correct {
        return Err(format!("unexpected modular calls: {counts:?}").into());
    }
    Ok(())
}

#[expect(clippy::print_stdout, reason = "guest trace census")]
pub(super) fn trace_precompile(elf: &[u8]) -> Result<()> {
    let arm = Arm::Precompile;
    let program = preprocess_with_configuration(
        elf,
        memory_config(),
        DecodeMode::Strict,
        arm.configuration(),
    )?;
    let valid = signature();
    let output = run_trace(elf, &program, &input(&valid))?;
    checked_key(&output)?;
    let counts = call_counts(&program.bytecode, &output)?;
    check_calls(arm, &counts)?;
    let cycles = output.dimensions.trace_length;
    println!(
        "cycles={cycles} outside_calls={} {counts:?}",
        cycles - counts.cycles
    );
    drop(output);

    // G has even y. With R = G and z = s, the recovered point is infinity.
    let infinity = Signature {
        z: ONE,
        r: U256([
            0x59f2_815b_16f8_1798,
            0x029b_fcdb_2dce_28d9,
            0x55a0_6295_ce87_0b07,
            0x79be_667e_f9dc_bbac,
        ]),
        s: ONE,
        v: 0,
    };
    let invalid_signatures = [
        ("zero r", Signature { r: ZERO, ..valid }, [0, 0]),
        ("r equals n", Signature { r: N, ..valid }, [0, 0]),
        ("zero s", Signature { s: ZERO, ..valid }, [0, 0]),
        ("s equals n", Signature { s: N, ..valid }, [0, 0]),
        ("bad recovery id", Signature { v: 4, ..valid }, [0, 0]),
        ("lift overflows", Signature { v: 2, ..valid }, [0, 0]),
        (
            "lift equals p",
            Signature {
                r: U256([0x402d_a172_2fc9_baee, 0x4551_2319_50b7_5fc4, 1, 0]),
                v: 2,
                ..valid
            },
            [0, 0],
        ),
        (
            "off-curve lift",
            Signature {
                r: U256([5, 0, 0, 0]),
                ..valid
            },
            [0, 0],
        ),
        ("point at infinity", infinity, [0, 1]),
    ];
    for (case, invalid, expected_inversions) in invalid_signatures {
        let output = run_trace(elf, &program, &input(&invalid))?;
        let counts = call_counts(&program.bytecode, &output)?;
        if output.device.panic
            || output.device.outputs != batch::digest([[0; 64]])
            || counts.invmod != expected_inversions
        {
            return Err(
                format!("unexpected output or inverse calls for {case}: {counts:?}").into(),
            );
        }
    }
    println!("exceptional_cases={}", invalid_signatures.len());
    Ok(())
}

/// One verification input `z ‖ r ‖ s ‖ x ‖ y` and its expected verdict and
/// inverse calls modulo `[P, N]` on the Xbigint guest.
struct VerifyCase {
    name: &'static str,
    signature: Signature,
    key: [U256; 2],
    valid: bool,
    invmod: [u64; 2],
}

impl VerifyCase {
    fn input(&self) -> Vec<u8> {
        [self.signature.z, self.signature.r, self.signature.s]
            .iter()
            .chain(&self.key)
            .flat_map(U256::to_be_bytes)
            .collect()
    }
}

/// Valid low- and high-`s` signatures from the published recovery vectors,
/// with their keys checked against the published addresses, and the
/// rejections that return before, between and after the two inversions.
fn verify_cases() -> Result<Vec<VerifyCase>> {
    const HIGH_S_ADDRESS: [u8; 20] = [
        0xa9, 0x4f, 0x53, 0x74, 0xfc, 0xe5, 0xed, 0xbc, 0x8e, 0x2a, 0x86, 0x97, 0xc1, 0x53, 0x31,
        0x67, 0x7e, 0x6e, 0xbf, 0x0b,
    ];
    let low = signature();
    let key = recover(&mut Software, &low).ok_or("host recovery failed")?;
    // go-ethereum's `ecRecover.json` "ValidKey" vector, whose `s` is high.
    let high = Signature {
        z: U256::from_be_bytes(&hex32(
            "18c547e4f7b0f325ad1e56f57e26c745b09a3e503d86e00e5255ff7f715d3d1c",
        )?),
        r: U256::from_be_bytes(&hex32(
            "73b1693892219d736caba55bdb67216e485557ea6b6af75f37096c9aa6a5a75f",
        )?),
        s: U256::from_be_bytes(&hex32(
            "eeb940b1d03b21e36b0e47e79769f095fe2ab855bd91e3a38756b7d75a9c4549",
        )?),
        v: 1,
    };
    let high_key = recover(&mut Software, &high).ok_or("host recovery failed")?;
    if Keccak256::digest(key_bytes(&high_key))[12..] != HIGH_S_ADDRESS {
        return Err("high-s vector recovers the wrong address".into());
    }
    let mut wrong = low;
    wrong.z[0] ^= 1;
    let [x, y] = key;
    let generator = [
        U256([
            0x59f2_815b_16f8_1798,
            0x029b_fcdb_2dce_28d9,
            0x55a0_6295_ce87_0b07,
            0x79be_667e_f9dc_bbac,
        ]),
        U256([
            0x9c47_d08f_fb10_d4b8,
            0xfd17_b448_a685_5419,
            0x5da4_fbfc_0e11_08a8,
            0x483a_da77_26a3_c465,
        ]),
    ];
    let case = |name, signature, key, valid, invmod| VerifyCase {
        name,
        signature,
        key,
        valid,
        invmod,
    };
    Ok(vec![
        case("valid low s", low, key, true, [1, 1]),
        case("valid high s", high, high_key, true, [1, 1]),
        case("wrong message", wrong, key, false, [1, 1]),
        case("zero r", Signature { r: ZERO, ..low }, key, false, [0, 0]),
        case("s equals n", Signature { s: N, ..low }, key, false, [0, 0]),
        case(
            "off-curve key",
            low,
            [x, U256([y[0] ^ 1, y[1], y[2], y[3]])],
            false,
            [0, 0],
        ),
        case("x at least p key", low, [P, y], false, [0, 0]),
        // Key G with r = 2, s = 1 and z = N − 2: u1·G + u2·G = ∞.
        case(
            "point at infinity",
            Signature {
                z: U256([N[0] - 2, N[1], N[2], N[3]]),
                r: U256([2, 0, 0, 0]),
                s: ONE,
                v: 0,
            },
            generator,
            false,
            [0, 1],
        ),
    ])
}

fn hex32(text: &str) -> Result<[u8; 32]> {
    let mut bytes = [0; 32];
    for (i, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(text.get(2 * i..2 * i + 2).ok_or("short hex")?, 16)?;
    }
    Ok(bytes)
}

/// Traces the verification guest on every case of [`verify_cases`] and checks
/// each verdict against the expected one and host verification. On the
/// Xbigint arm it also checks the inverse calls; on the RV64IM arm, that no
/// bigint call occurs. Prints the census of the valid low-`s` case.
#[expect(clippy::print_stdout, reason = "guest trace census")]
pub(super) fn trace_verify(arm: Arm, elf: &[u8]) -> Result<()> {
    let program = preprocess_with_configuration(
        elf,
        MemoryConfig {
            max_input_size: 160,
            max_output_size: 8,
            ..memory_config()
        },
        DecodeMode::Strict,
        arm.configuration(),
    )?;
    let cases = verify_cases()?;
    for (index, case) in cases.iter().enumerate() {
        let output = run_trace(elf, &program, &case.input())?;
        let counts = call_counts(&program.bytecode, &output)?;
        let verdict = u64::from(case.valid).to_le_bytes();
        let calls_match = match arm {
            Arm::Software => counts.mulmod == [0; 2] && counts.invmod == [0; 2],
            Arm::Precompile => counts.invmod == case.invmod,
        };
        if output.device.panic
            || output.device.outputs != verdict
            || verify(&mut Software, &case.key, &case.signature) != case.valid
            || !calls_match
        {
            return Err(
                format!("unexpected verdict or calls for {}: {counts:?}", case.name).into(),
            );
        }
        if index == 0 {
            let cycles = output.dimensions.trace_length;
            println!(
                "cycles={cycles} outside_calls={} {counts:?}",
                cycles - counts.cycles
            );
        }
    }
    println!("verify_cases={}", cases.len());
    Ok(())
}
