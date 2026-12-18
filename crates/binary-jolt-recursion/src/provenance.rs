//! Authenticate the census ELF and its complete compiler-trap inventory.

use binary_jolt_isa::{DecodeMode, Stride, INSTRUCTION_BYTES};
use jolt_riscv::EBREAK_WORD;
use object::{File as ObjectFile, Object, ObjectSection, SectionKind};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{error::Error, fmt::Write};

const UNIMP_WORD: u32 = 0xc000_1073;

pub fn sha256(bytes: &[u8]) -> String {
    let mut output = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        let _ = write!(output, "{byte:02x}");
    }
    output
}

pub fn guest_provenance(
    elf: &[u8],
    decoded_pcs: &[u64],
    mode: DecodeMode,
    trap_manifest: &str,
) -> Result<Vec<u64>, Box<dyn Error>> {
    let object = ObjectFile::parse(elf)?;
    let mut text = object
        .sections()
        .filter(|section| section.kind() == SectionKind::Text);
    let section = text.next().ok_or("census guest has no text section")?;
    if text.next().is_some()
        || !Stride::FULL.is_text_pc(section.address())
        || !section.size().is_multiple_of(INSTRUCTION_BYTES)
    {
        return Err(
            "maintained census guest must have one aligned, complete text-slot inventory".into(),
        );
    }
    let data = section.data()?;
    if data.len() as u64 != section.size() {
        return Err("incomplete census text bytes".into());
    }
    let mut holes = Vec::new();
    let mut traps = Vec::new();
    for (index, bytes) in data.as_chunks::<4>().0.iter().enumerate() {
        let pc = section.address() + INSTRUCTION_BYTES * index as u64;
        let word = u32::from_le_bytes(*bytes);
        if decoded_pcs.binary_search(&pc).is_err() {
            if word != UNIMP_WORD {
                return Err(format!(
                    "unexpected omitted census instruction at {pc:#x}: {word:#010x}"
                )
                .into());
            }
            holes.push(pc);
            traps.push((pc, word));
        } else if word == EBREAK_WORD {
            traps.push((pc, word));
        }
    }
    if mode == DecodeMode::DataHoles {
        let manifest: Value = serde_json::from_str(trap_manifest)?;
        let expected_hash = manifest["elf_sha256"]
            .as_str()
            .ok_or("missing frozen census ELF hash")?;
        // The legacy census manifest records only omitted UNIMP words. The
        // release inventory also records EBREAK, which the decoder admits as a halt.
        let legacy_word = if manifest["schema"].as_u64() == Some(1) {
            traps.retain(|&(_, word)| word == UNIMP_WORD);
            Some(&manifest["omitted_word"])
        } else {
            None
        };
        let expected = manifest["sites"]
            .as_array()
            .ok_or("missing frozen census trap inventory")?
            .iter()
            .map(|site| {
                let address = site["address"]
                    .as_u64()
                    .ok_or("invalid frozen trap address")?;
                let word = legacy_word
                    .unwrap_or(&site["word"])
                    .as_str()
                    .and_then(|word| word.strip_prefix("0x"))
                    .and_then(|hex| u32::from_str_radix(hex, 16).ok())
                    .ok_or("invalid frozen trap word")?;
                Ok::<_, &str>((address, word))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if sha256(elf) != expected_hash || traps != expected {
            return Err(
                "census guest differs from the frozen ELF and exact compiler trap inventory".into(),
            );
        }
    } else if !holes.is_empty() {
        return Err("strict census guest contains omitted instructions".into());
    }
    Ok(holes)
}
