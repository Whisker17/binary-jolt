//! Indexed recursion requests for every chunk of a verified advised continuation run.
//!
//! An export directory holds, for every chunk `i`, `chunk-{i}/context.bin` (the authenticated
//! context a P image embeds), `chunk-{i}/accepted.bin` (the guest transport, which frames the
//! context, the proof and the incoming certificate) and, for `i > 0`, the same incoming
//! certificate alone in `chunk-{i}/certificate.bin`. `index.json` locates the chunks and
//! authenticates nothing. `first/`, `middle/` and `last/` repeat the selected chunks' files:
//! chunk 0, the Middle with the most M records (absent for two chunks) and the Last chunk.

pub use super::chunk_directory;
use super::request::{encode, EncodeRequest, Incoming, Predecessor};
use binary_jolt_arith::Configuration;
use binary_jolt_verifier::{
    advice::CheckedAdvisedExecution,
    join::ChunkProof,
    preprocessing::VerifierPreprocessing,
    proof::{inspect, Header},
    statement::Statement,
    verifier::VerifiedChunk,
    whir::WhirBits,
};
use serde::{Deserialize, Serialize};
use std::{error::Error, fs, path::Path};

type ExportResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

pub const ALIASES: [&str; 3] = ["first", "middle", "last"];
pub const CERTIFICATE: &str = "certificate.bin";
pub const INDEX: &str = "index.json";

#[derive(Serialize, Deserialize)]
pub struct Index {
    pub chunks: Vec<IndexEntry>,
    pub first: usize,
    pub middle: Option<usize>,
    pub last: usize,
}

#[derive(Serialize, Deserialize)]
#[expect(
    non_snake_case,
    reason = "the index keys use the protocol's exponent names"
)]
pub struct IndexEntry {
    pub index: usize,
    pub role: String,
    pub log_T: u8,
    pub log_K_ram: u8,
    pub m_records: u64,
    pub proof_bytes: usize,
    pub certificate_bytes: usize,
    pub request_bytes: usize,
}

/// Counts the M records bound by the chunk header.
pub fn m_records(header: &Header<'_>) -> u64 {
    header
        .counts()
        .map_or(0, |counts| counts.integer_counts.iter().sum())
}

/// The chunks of one verified advised execution and the receipts of their single verification.
pub struct Run<'a> {
    pub configuration: Configuration,
    pub key: &'a [u8],
    pub genesis: &'a Statement,
    pub advice: &'a CheckedAdvisedExecution,
    pub preprocessing: &'a VerifierPreprocessing<WhirBits>,
    pub chunks: &'a [ChunkProof],
    pub receipts: &'a [VerifiedChunk],
}

impl Run<'_> {
    /// Writes every chunk's request under `directory` using its incoming certificate.
    /// A Single execution has no continuation request, so nothing is written for it.
    pub fn export(
        &self,
        directory: &Path,
        mut certificate_for: impl FnMut(usize) -> ExportResult<Option<Vec<u8>>>,
    ) -> ExportResult<()> {
        let [_, middle @ .., _] = self.chunks else {
            return Ok(());
        };
        if self.receipts.len() != self.chunks.len() {
            return Err("every exported chunk needs its verification receipt".into());
        }
        let chunk_count = u32::try_from(self.chunks.len())?;
        fs::create_dir_all(directory)?;
        let mut entries: Vec<IndexEntry> = Vec::with_capacity(self.chunks.len());
        for (index, chunk) in self.chunks.iter().enumerate() {
            let certificate = certificate_for(index)?;
            let proof = &chunk.proof;
            let header = inspect(proof, self.preprocessing, &chunk.statement)?;
            let log_ram = header.log_K_ram();
            let incoming =
                index
                    .checked_sub(1)
                    .zip(certificate.as_deref())
                    .map(|(previous, certificate)| Incoming {
                        predecessor: Predecessor {
                            statement: &self.chunks[previous].statement,
                            log_ram: entries[previous].log_K_ram,
                            receipt: &self.receipts[previous],
                        },
                        certificate,
                    });
            let (context, request) = encode(EncodeRequest {
                configuration: self.configuration,
                key: self.key,
                genesis: self.genesis,
                genesis_log_ram: entries.first().map_or(log_ram, |first| first.log_K_ram),
                chunk: &chunk.statement,
                chunk_count,
                advice: self.advice,
                proof,
                incoming,
            })
            .map_err(|code| format!("cannot encode chunk {index} recursion request ({code})"))?;
            let target = directory.join(chunk_directory(index));
            fs::create_dir_all(&target)?;
            fs::write(target.join("context.bin"), &context)?;
            fs::write(target.join("accepted.bin"), &request)?;
            if let Some(certificate) = &certificate {
                fs::write(target.join(CERTIFICATE), certificate)?;
            }
            entries.push(IndexEntry {
                index,
                role: format!(
                    "{:?}",
                    chunk
                        .statement
                        .continuation
                        .as_ref()
                        .ok_or("missing continuation")?
                        .role()
                ),
                log_T: header.log_T().get(),
                log_K_ram: log_ram,
                m_records: m_records(&header),
                proof_bytes: proof.len(),
                certificate_bytes: certificate.as_ref().map_or(0, Vec::len),
                request_bytes: request.len(),
            });
        }
        let mut heaviest: Option<&IndexEntry> = None;
        for entry in entries.iter().skip(1).take(middle.len()) {
            if heaviest.is_none_or(|best| entry.m_records > best.m_records) {
                heaviest = Some(entry);
            }
        }
        let index = Index {
            first: 0,
            middle: heaviest.map(|entry| entry.index),
            last: entries.len() - 1,
            chunks: entries,
        };
        for (alias, selected) in
            ALIASES
                .into_iter()
                .zip([Some(index.first), index.middle, Some(index.last)])
        {
            let Some(selected) = selected else {
                continue;
            };
            let source = directory.join(chunk_directory(selected));
            let target = directory.join(alias);
            fs::create_dir_all(&target)?;
            for file in ["context.bin", "accepted.bin", CERTIFICATE] {
                if source.join(file).exists() {
                    let _ = fs::copy(source.join(file), target.join(file))?;
                }
            }
        }
        fs::write(directory.join(INDEX), serde_json::to_vec_pretty(&index)?)?;
        Ok(())
    }
}
