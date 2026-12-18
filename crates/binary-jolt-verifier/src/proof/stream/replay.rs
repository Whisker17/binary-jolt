//! Record one accepted execution outside the timer. Replay performs the original
//! checked reads, without transcript work or a timer per payload.

use super::{wire, GrindBits, ProofDecodeError, Read, Source, Stream};
use crate::bitz::piop::{self, IntegerLayout};
use binary_jolt_integer::{Modulus, ProofPrime, Residue};
use jolt_transcript::FieldTranscript;
use std::{
    cell::{Cell, RefCell},
    hint::black_box,
    ops::Range,
};

pub(super) enum Kind {
    Take,
    Digest,
    Rows(usize),
    Siblings,
    Word,
    Nonce(Option<GrindBits>),
    Round(usize, Option<GrindBits>),
    ResidueRound(Box<Modulus>, Option<GrindBits>),
    Raw,
    Residues(Box<Modulus>),
    Vector,
    Values(fn(&mut Stream<'_>) -> Read<()>),
}

/// The verifier section that consumed a recorded payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadSection {
    Body,
    Keccak,
    MainOpening,
    AuxiliaryOpening,
    AdviceOpening,
}

struct Entry {
    section: ReadSection,
    at: usize,
    length: usize,
    alignment: usize,
    kind: Kind,
}

#[derive(Default)]
pub struct ProofReads(Vec<Entry>);

thread_local! {
    static SECTION: Cell<ReadSection> = const { Cell::new(ReadSection::Body) };
    static RECORDING: RefCell<Option<ProofReads>> = const { RefCell::new(None) };
}

#[inline]
pub(super) fn record<'a>(
    stream: &Stream<'a, impl Source<'a>>,
    length: usize,
    kind: impl FnOnce() -> Kind,
) {
    RECORDING.with_borrow_mut(|log| {
        if let Some(log) = log {
            log.push(Entry {
                section: SECTION.get(),
                at: stream.at,
                length,
                alignment: stream.body.bytes().as_ptr().addr() % 8,
                kind: kind(),
            });
        }
    });
}

pub(super) fn values<const N: usize>(stream: &mut Stream<'_>) -> Read<()> {
    let _ = black_box(stream.values::<N>()?);
    Ok(())
}

impl Stream<'_> {
    /// Replay the admitted integer PIOP under a test transcript.
    pub fn replay_integer_piop<'q>(
        &mut self,
        fq: &ProofPrime<'q>,
        layout: &IntegerLayout,
        transcript: &mut impl FieldTranscript<Residue<'q>>,
    ) -> Read<()> {
        piop::verify_stream(fq, layout, self, transcript).map(drop)
    }
}

impl ProofReads {
    #[cold]
    fn push(&mut self, entry: Entry) {
        self.0.push(entry);
    }

    /// A level root precedes overflow and samples. A join root has no overflow.
    pub fn main_opening_sample(&self) -> Option<usize> {
        self.0.windows(3).find_map(|items| {
            let [root, first, next] = items else {
                return None;
            };
            if root.section != ReadSection::MainOpening
                || !matches!(root.kind, Kind::Digest)
                || !matches!(first.kind, Kind::Vector)
            {
                return None;
            }
            let samples = if matches!(next.kind, Kind::Vector) {
                next
            } else {
                first
            };
            (samples.length != 0).then_some(samples.at)
        })
    }

    /// Read ranges of intermediate auxiliary WHIR roots and their sample answers.
    pub fn auxiliary_samples(&self) -> impl Iterator<Item = (Range<usize>, usize)> + '_ {
        self.0.windows(3).filter_map(|items| {
            let [root, overflow, samples] = items else {
                return None;
            };
            (root.section == ReadSection::AuxiliaryOpening
                && matches!(root.kind, Kind::Digest)
                && matches!(overflow.kind, Kind::Vector)
                && matches!(samples.kind, Kind::Vector))
            .then_some((root.at..root.at + root.length, samples.length / 16))
        })
    }

    pub(crate) fn enter(section: ReadSection) -> impl Drop {
        struct Restore(ReadSection);
        impl Drop for Restore {
            fn drop(&mut self) {
                SECTION.set(self.0);
            }
        }
        Restore(SECTION.replace(section))
    }

    /// Field payloads outside rounds, including fixed-width arrays.
    pub fn field_spans(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        self.0
            .iter()
            .filter(|entry| matches!(entry.kind, Kind::Vector | Kind::Values(_)))
            .map(|entry| entry.at..entry.at + entry.length)
    }

    /// First coefficient of each binary-field round.
    pub fn round_offsets(&self) -> impl Iterator<Item = usize> + '_ {
        self.0
            .iter()
            .filter(|entry| matches!(entry.kind, Kind::Round(..)))
            .map(|entry| entry.at)
    }

    /// First coefficient of each prime-field round.
    pub fn residue_round_offsets(&self) -> impl Iterator<Item = usize> + '_ {
        self.0
            .iter()
            .filter(|entry| matches!(entry.kind, Kind::ResidueRound(..)))
            .map(|entry| entry.at)
    }

    /// Absolute start of the first read in this section.
    pub fn section_start(&self, section: ReadSection) -> Option<usize> {
        self.0
            .iter()
            .find(|entry| entry.section == section)
            .map(|entry| entry.at)
    }

    /// Physical Keccak message fields, excluding nonce words and routed claims.
    pub fn keccak_fields(&self) -> usize {
        self.0
            .iter()
            .filter_map(|entry| match (&entry.section, &entry.kind) {
                (ReadSection::Keccak, Kind::Round(width, _)) => Some(*width),
                _ => None,
            })
            .sum()
    }

    /// Absolute byte offsets and difficulties of all transmitted nonce words.
    pub fn nonce_offsets(&self) -> impl Iterator<Item = (usize, GrindBits)> + '_ {
        self.nonce_sites().map(|(_, at, bits)| (at, bits))
    }

    /// The nonce is the final word in a grind or a protected round.
    pub fn nonce_sites(&self) -> impl Iterator<Item = (ReadSection, usize, GrindBits)> + '_ {
        self.0.iter().filter_map(|entry| {
            let bits = match &entry.kind {
                Kind::Nonce(bits) | Kind::Round(_, bits) | Kind::ResidueRound(_, bits) => (*bits)?,
                Kind::Take
                | Kind::Digest
                | Kind::Rows(_)
                | Kind::Siblings
                | Kind::Word
                | Kind::Raw
                | Kind::Residues(_)
                | Kind::Vector
                | Kind::Values(_) => return None,
            };
            Some((entry.section, entry.at + entry.length - 8, bits))
        })
    }

    /// Captures a successful byte verification on the current thread.
    pub fn capture(verify: impl FnOnce() -> Read<()>) -> Read<Self> {
        struct Restore(Option<ProofReads>);
        impl Drop for Restore {
            fn drop(&mut self) {
                RECORDING.set(self.0.take());
            }
        }
        let _section = Self::enter(ReadSection::Body);
        let _restore = Restore(RECORDING.replace(Some(Self::default())));
        verify()?;
        let reads = RECORDING
            .take()
            .ok_or_else(|| wire(0, ProofDecodeError::ProofShape))?;
        let mut cursor = reads
            .0
            .first()
            .ok_or_else(|| wire(0, ProofDecodeError::ProofShape))?
            .at;
        for entry in &reads.0 {
            if entry.at != cursor {
                return Err(wire(cursor, ProofDecodeError::ProofShape));
            }
            cursor = cursor
                .checked_add(entry.length)
                .ok_or_else(|| wire(cursor, ProofDecodeError::Length))?;
        }
        Ok(reads)
    }

    /// Recheck the bounded header and its padding before the first body read.
    pub fn replay(&self, bytes: &[u8], header: impl FnOnce() -> Read<usize>) -> Read<()> {
        let start = header()?;
        let body = bytes
            .get(start..)
            .ok_or_else(|| wire(start, ProofDecodeError::Truncated))?;
        let mut stream = Stream::new(body, start);
        for entry in &self.0 {
            if entry.at != stream.at || entry.alignment != stream.body.as_ptr().addr() % 8 {
                return Err(stream.error(ProofDecodeError::ProofShape));
            }
            let count = entry.length / 16;
            match &entry.kind {
                Kind::Take => {
                    let _ = black_box(stream.take(entry.length)?);
                }
                Kind::Digest => {
                    let _ = black_box(stream.digest()?);
                }
                Kind::Rows(width) => {
                    let _ = black_box(stream.rows(entry.length / width, *width)?);
                }
                Kind::Siblings => {
                    let _ = black_box(stream.siblings(entry.length / 32)?);
                }
                Kind::Word => {
                    let _ = black_box(stream.word()?);
                }
                Kind::Nonce(bits) => {
                    let _ = black_box(stream.nonce(*bits)?);
                }
                Kind::Round(width, bits) => {
                    let _ = black_box(stream.round(*width, *bits)?);
                }
                Kind::ResidueRound(modulus, bits) => modulus.with_proof_prime(|fq| {
                    stream.residue_round(&fq, *bits).map(|values| {
                        let _ = black_box(values);
                    })
                })?,
                Kind::Raw => drop(black_box(stream.raw_u128(count)?)),
                Kind::Residues(modulus) => modulus.with_proof_prime(|fq| {
                    stream
                        .residues(&fq, count)
                        .map(|values| drop(black_box(values)))
                })?,
                Kind::Vector => drop(black_box(stream.vector(count)?)),
                Kind::Values(run) => run(&mut stream)?,
            }
        }
        stream.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::BinaryJoltVerifierError;
    use binary_jolt_integer::MIN_MODULUS;

    // keep: (e) a replay must apply the recorded prime and grind bounds and check exact completion
    #[test]
    #[expect(clippy::unwrap_used, reason = "fixed replay offsets and valid fixture")]
    fn replay_checks_live_inputs() {
        let mut bytes = [0u8; 120];
        let modulus = Modulus::new(MIN_MODULUS | 1).unwrap();
        let bits = GrindBits::new(1).unwrap();
        let reads = ProofReads::capture(|| {
            let mut stream = Stream::new(bytes.get(8..112).ok_or(ProofDecodeError::Length)?, 8);
            modulus.with_proof_prime(|fq| stream.residues(&fq, 1).map(drop))?;
            let _ = stream.round(1, Some(bits))?;
            let _ = stream.nonce(None)?;
            let _ = stream.values::<1>()?;
            let _ = stream.word()?;
            modulus.with_proof_prime(|fq| stream.residue_round(&fq, Some(bits)).map(|_| ()))?;
            stream.finish()
        })
        .unwrap();
        assert_eq!(reads.round_offsets().collect::<Vec<_>>(), [24]);
        assert_eq!(reads.field_spans().next(), Some(48..64));
        assert_eq!(
            reads.nonce_offsets().collect::<Vec<_>>(),
            [(40, bits), (104, bits)]
        );
        let replay = |bytes: &[u8]| {
            reads.replay(bytes.get(..112).ok_or(ProofDecodeError::Length)?, || Ok(8))
        };
        replay(&bytes).unwrap();
        assert!(matches!(
            reads.replay(&bytes, || Ok(8)),
            Err(BinaryJoltVerifierError::Wire {
                at: 112,
                error: ProofDecodeError::TrailingBytes
            })
        ));
        bytes
            .get_mut(88..104)
            .unwrap()
            .copy_from_slice(&modulus.value().to_le_bytes());
        assert!(matches!(
            replay(&bytes),
            Err(BinaryJoltVerifierError::Wire { at: 88, .. })
        ));
        bytes
            .get_mut(40..48)
            .unwrap()
            .copy_from_slice(&bits.nonce_bound().to_le_bytes());
        assert!(matches!(
            replay(&bytes),
            Err(BinaryJoltVerifierError::Wire { at: 40, .. })
        ));
        bytes
            .get_mut(8..24)
            .unwrap()
            .copy_from_slice(&modulus.value().to_le_bytes());
        assert!(matches!(
            replay(&bytes),
            Err(BinaryJoltVerifierError::Wire { at: 8, .. })
        ));
    }
}
