use binary_jolt_isa::DecodeMode;
use binary_jolt_isa::Stride;
use object::{File as ObjectFile, Object, ObjectSection, ObjectSymbol, SymbolKind};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, ops::Range};

use super::{
    digest, memory::Memory, Arithmetic, CallerError, Identity, Modexp, RELEASE_ELF_SHA256,
};
use crate::ethblock::precompiles::{classify, Scope, TARGETS};

const SUCCESS_TAG: u64 = (1 << 63) + 35;
const AUTHORIZATION_BYTES: u64 = 136;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Ord, PartialOrd)]
#[serde(rename_all = "lowercase")]
pub(super) enum CallKind {
    Precompile,
    Sender,
    Authorization,
}

#[derive(Clone, Copy)]
pub(super) enum Entry {
    Target(CallKind, u64),
    Authorization { exit: u64 },
    Arithmetic(Arithmetic),
    Transaction,
    ValidateBlock,
}

pub(super) struct Abi {
    pub entries: HashMap<u64, Entry>,
    pub dispatch: u64,
    pub sender_return: u64,
    pub success_pc: u64,
    pub mode: DecodeMode,
    pub ranges: Option<ReleaseRanges>,
}

#[derive(Deserialize)]
pub(super) struct ImageSites {
    elf_sha256: String,
    dispatch: u64,
    sender_return: u64,
    success_pc: u64,
    authorization_loop: AuthorizationLoop,
}

#[derive(Deserialize)]
struct AuthorizationLoop {
    entry: u64,
    exit: u64,
}

#[derive(Deserialize)]
pub(super) struct ReleaseRanges {
    elf_sha256: String,
    pub complete: Vec<String>,
    ranges: Vec<InlineRange>,
}

#[derive(Deserialize)]
struct InlineRange {
    interval: [u64; 2],
    arithmetic: Arithmetic,
}

impl ReleaseRanges {
    fn validate(&self, elf: &[u8], text: Range<u64>) -> Result<(), CallerError> {
        if self.elf_sha256 != RELEASE_ELF_SHA256 || digest(elf) != self.elf_sha256 {
            return Err(CallerError::Image);
        }
        let mut previous = text.start;
        for span in &self.ranges {
            let [start, end] = span.interval;
            if previous > start
                || start >= end
                || end > text.end
                || !Stride::FULL.is_text_pc(start)
                || !Stride::FULL.is_text_pc(end)
            {
                return Err(CallerError::Image);
            }
            previous = end;
        }
        Ok(())
    }

    pub fn at(&self, pc: u64) -> Option<Arithmetic> {
        let index = self.ranges.partition_point(|span| span.interval[1] <= pc);
        let span = self.ranges.get(index)?;
        (span.interval[0] <= pc).then_some(span.arithmetic)
    }
}

impl Abi {
    pub fn resolve(
        elf: &[u8],
        diagnostic: Option<ImageSites>,
        ranges: Option<ReleaseRanges>,
    ) -> Result<Self, CallerError> {
        let sites = diagnostic.unwrap_or_else(|| ImageSites {
            elf_sha256: RELEASE_ELF_SHA256.to_owned(),
            dispatch: 0x8010_67e4,
            sender_return: 0x8010_969c,
            success_pc: 0x800a_f798,
            authorization_loop: AuthorizationLoop {
                entry: 0x8002_a5b4,
                exit: 0x8002_a5a8,
            },
        });
        if digest(elf) != sites.elf_sha256 {
            return Err(CallerError::Image);
        }
        let object = ObjectFile::parse(elf)?;
        if let Some(ranges) = &ranges {
            let text = object.section_by_name(".text").ok_or(CallerError::Image)?;
            let start = text.address();
            let end = start.checked_add(text.size()).ok_or(CallerError::Image)?;
            ranges.validate(elf, start..end)?;
        }
        let mut entries = HashMap::new();
        for symbol in object
            .symbols()
            .filter(|symbol| symbol.kind() == SymbolKind::Text && symbol.is_definition())
        {
            let name = symbol.name()?;
            if let Some(entry) = classify_entry(name)? {
                let _ = entries.insert(symbol.address(), entry);
            }
        }
        let AuthorizationLoop { entry, exit } = sites.authorization_loop;
        // Alloy EVM recovers each signed authorization while building the TxEnv.
        // The loop includes parity rejection before the crypto helper is called.
        let _ = entries.insert(entry, Entry::Authorization { exit });
        // The built-in path in EvmTr::frame_init calls PrecompileFn indirectly.
        // The image hash binds both sites and the Rust enum/Bytes layouts below.
        if !entries
            .values()
            .any(|entry| matches!(entry, Entry::Transaction))
            || !entries
                .values()
                .any(|entry| matches!(entry, Entry::Target(CallKind::Sender, _)))
        {
            return Err(CallerError::Image);
        }
        Ok(Self {
            entries,
            dispatch: sites.dispatch,
            sender_return: sites.sender_return,
            success_pc: sites.success_pc,
            mode: DecodeMode::DataHoles,
            ranges,
        })
    }
}

fn classify_entry(name: &str) -> Result<Option<Entry>, CallerError> {
    Ok(match classify(name) {
        Some(Scope::Target(index)) => {
            let (target, _) = TARGETS.get(index).ok_or(CallerError::Image)?;
            match *target {
                "sender_verification" | "authorization_recover_authority" => None,
                "authorization_recover_signer"
                    if name.ends_with("9secp256k124recover_signer_unchecked") =>
                {
                    Some(Entry::Target(CallKind::Sender, 0))
                }
                "authorization_recover_signer" => None,
                addr => Some(Entry::Target(
                    CallKind::Precompile,
                    u64::from_str_radix(addr.trim_start_matches("0x"), 16)
                        .map_err(|_| CallerError::Image)?,
                )),
            }
        }
        Some(Scope::Field(name)) => Some(Entry::Arithmetic(Arithmetic::field(name))),
        Some(Scope::Phase("native_keccak256")) => Some(Entry::Arithmetic(Arithmetic::Hash)),
        _ if name.contains("15revm_precompile9interface") && name.contains("6Crypto6sha256") => {
            Some(Entry::Arithmetic(Arithmetic::Hash))
        }
        _ if name.contains("15revm_precompile")
            && name.ends_with("8identity19identity_precompile") =>
        {
            Some(Entry::Target(CallKind::Precompile, 4))
        }
        _ if name.contains("17ExecutableTxParts")
            && name.contains("10into_parts")
            && name.ends_with("9jeth_core") =>
        {
            Some(Entry::Transaction)
        }
        _ if name.ends_with("9jeth_core10validation24validate_recovered_pertx") => {
            Some(Entry::ValidateBlock)
        }
        _ if name.contains("13ark_bls12_381")
            && name.contains("8FqConfig")
            && name.contains("15sum_of_products") =>
        {
            Some(Entry::Arithmetic(Arithmetic::SumOfProducts))
        }
        _ if name.contains("13ark_bls12_3816curves")
            && name.contains("10AffineRepr10mul_bigint") =>
        {
            Some(Entry::Arithmetic(Arithmetic::GroupScalar))
        }
        _ if name.contains("20aurora_engine_modexp")
            && (name.ends_with("6monpro") || name.ends_with("5monsq")) =>
        {
            Some(Entry::Arithmetic(Arithmetic::ModexpMultiply))
        }
        _ if name.contains("20aurora_engine_modexp")
            && (name.ends_with("17modpow_montgomery")
                || name.ends_with("24modpow_with_power_of_two")) =>
        {
            Some(Entry::Arithmetic(Arithmetic::ModexpExponentiation))
        }
        _ if name.contains("20aurora_engine_modexp") && name.ends_with("16sub_to_same_size") => {
            Some(Entry::Arithmetic(Arithmetic::ModexpReduction))
        }
        _ if name.contains("15revm_precompile")
            && (name.ends_with("25read_g1_no_subgroup_check")
                || name.ends_with("25read_g2_no_subgroup_check")
                || name.ends_with("19parse_g1_compressed")
                || name.ends_with("21read_scalar_canonical")
                || name.ends_with("7read_fp")
                || name.ends_with("7read_g1")) =>
        {
            Some(Entry::Arithmetic(Arithmetic::Validation))
        }
        _ => None,
    })
}

#[cfg_attr(test, derive(Default))]
pub(super) struct Input {
    result: u64,
    pub forwarded_gas: u64,
    sha256: String,
    pub modexp: Option<Modexp>,
}

impl Input {
    pub fn capture(
        kind: CallKind,
        address: u64,
        a: [u64; 6],
        ram: &Memory<'_>,
    ) -> Result<Self, CallerError> {
        let [result, a1, a2, a3, _, s7] = a;
        let (input, forwarded_gas) = match kind {
            CallKind::Precompile => (ram.read(a1, a2)?, a3),
            CallKind::Sender => {
                // The jeth recover iterator keeps the supplied SEC1 key in s7
                // and calls alloy's recovery helper with the signature and hash.
                let mut input = ram.read(s7, 65)?;
                let scalars = ram.read(a1, 64)?;
                input.extend(scalars[..32].iter().rev());
                input.extend(scalars[32..].iter().rev());
                input.extend(ram.read(a2, 32)?);
                (input, 0)
            }
            CallKind::Authorization => {
                let value = ram.read(a1, AUTHORIZATION_BYTES)?;
                // Authorization stores U256 chain ID, r and s in little-endian limbs.
                // Hash the fields in their canonical order, without Rust struct padding.
                let mut input = Vec::new();
                input.extend(value[0..32].iter().rev());
                input.extend_from_slice(&value[40..60]);
                input.extend(value[32..40].iter().rev());
                input.extend(value[64..96].iter().rev());
                input.extend(value[96..128].iter().rev());
                input.extend_from_slice(&value[128..129]);
                (input, 0)
            }
        };
        let modexp = (kind == CallKind::Precompile && address == 5)
            .then(|| Modexp::from_input(&input))
            .transpose()?;
        Ok(Self {
            result,
            forwarded_gas,
            sha256: digest(&input),
            modexp,
        })
    }

    pub fn finish(
        &self,
        call: CallKind,
        tx: usize,
        ordinal: usize,
        address: u64,
        ram: &Memory<'_>,
    ) -> Result<Identity, CallerError> {
        let (outcome, gas_used, bytes) = match call {
            CallKind::Precompile => {
                let result = ram.read(self.result, 88)?;
                let tag = read_word(&result, 0)?;
                match tag {
                    SUCCESS_TAG..=0x8000_0000_0000_0024 => {
                        let bytes = ram.read(read_word(&result, 32)?, read_word(&result, 40)?)?;
                        let used = read_word(&result, 56)?;
                        let success = tag == SUCCESS_TAG;
                        (if success { "success" } else { "failure" }, used, bytes)
                    }
                    0x8000_0000_0000_0000..=0x8000_0000_0000_0022 => {
                        ("failure", self.forwarded_gas, Vec::new())
                    }
                    _ => return Err(CallerError::ResultLayout(tag)),
                }
            }
            CallKind::Sender | CallKind::Authorization => {
                let (outcome, bytes) = recovery_result(&ram.read(self.result, 21)?)?;
                (outcome, 0, bytes)
            }
        };
        if gas_used > self.forwarded_gas {
            return Err(CallerError::ResultLayout(gas_used));
        }
        Ok(Identity {
            tx,
            call: ordinal,
            address,
            kind: call,
            forwarded_gas: self.forwarded_gas,
            input_sha256: self.sha256.clone(),
            outcome: outcome.to_owned(),
            gas_used,
            return_len: bytes.len(),
            return_sha256: digest(&bytes),
        })
    }
}

fn recovery_result(result: &[u8]) -> Result<(&'static str, Vec<u8>), CallerError> {
    let [tag, address @ ..] = result
        .first_chunk::<21>()
        .ok_or(CallerError::ResultLayout(u64::MAX))?;
    match tag {
        0 => Ok(("success", address.to_vec())),
        1 => Ok(("failure", Vec::new())),
        _ => Err(CallerError::ResultLayout(u64::from(*tag))),
    }
}

fn read_word(result: &[u8], offset: usize) -> Result<u64, CallerError> {
    let word = result
        .get(offset..)
        .and_then(|tail| tail.first_chunk())
        .ok_or(CallerError::ResultLayout(offset as u64))?;
    Ok(u64::from_le_bytes(*word))
}

// keep: (b) the high-s authorization path leaves stale address bytes after the failure tag.
#[test]
fn observed_calls_decodes_the_authorization_loop_result() -> Result<(), CallerError> {
    let mut result = [0x9d; 21];
    result[0] = 1;
    assert_eq!(recovery_result(&result)?, ("failure", Vec::new()));
    result[0] = 0;
    assert_eq!(recovery_result(&result)?, ("success", vec![0x9d; 20]));
    result[0] = 2;
    assert!(matches!(
        recovery_result(&result),
        Err(CallerError::ResultLayout(2))
    ));
    Ok(())
}

// keep: (b) the qualified ELF's sender symbol reaches caller dispatch.
#[test]
fn observed_calls_resolves_sender_and_bls_group_scalar_symbols() -> Result<(), CallerError> {
    let sender =
        "_RNvNtNtCs1tkhCPIvH8J_15alloy_consensus6crypto9secp256k124recover_signer_unchecked";
    let g1_mul = concat!(
        "_RINvXs5_NtNtNtCscm5G8LxFx07_6ark_ec6models17short_weierstrass6affineINtB6_6Affine",
        "NtNtNtCsf0SdsTEy8I4_13ark_bls12_3816curves2g16ConfigENtBc_10AffineRepr10mul_bigint",
        "INtNtCsfdZl6PaHbeX_6ark_ff10biginteger6BigIntKj4_EECs19LZLXEa5Ez_20ethereum_block_guest",
    );
    assert!(matches!(
        classify_entry(sender)?,
        Some(Entry::Target(CallKind::Sender, 0))
    ));
    assert!(matches!(
        classify_entry(g1_mul)?,
        Some(Entry::Arithmetic(Arithmetic::GroupScalar))
    ));
    Ok(())
}
