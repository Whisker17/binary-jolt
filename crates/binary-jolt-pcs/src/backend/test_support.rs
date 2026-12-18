#![expect(clippy::unwrap_used, reason = "test backends hold valid commit shapes")]
//! Reference commit backends: the definition encoder and a retained oracle over it.

use super::{
    BackendCommitCommands, BackendCommitOutput, CommitBackend, CommitBinding, CommitCommands,
    EncodeCommitRequest, GrindSearch, HostOracle, LevelZeroFold, LevelZeroFolds, LevelZeroOracle,
    LevelZeroQueries, OracleBinding, OwnedCommitInput, PcsExecutionError,
};
use crate::merkle::MerkleTree;
use crate::open::test_support::packed_rows;
use crate::opening_search::GrindSite;
use crate::query::{LevelZeroQueryRequest, QueryReadback};
use crate::rounds::RoundState;
use binary_jolt_transcript::PreparedPow;
use binary_jolt_verifier::whir::{
    code::encode_by_definition,
    merkle::{digest_lanes, hash_leaf, hash_node, Digest},
};
use jolt_field::{Zero, F128};
use std::sync::{Arc, Mutex, Weak};
use thiserror::Error;

#[derive(Debug, PartialEq, Eq, Error)]
#[error("{0}")]
pub(crate) struct Fault(pub(super) &'static str);

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum Effect {
    #[default]
    None,
    ShortCodeword,
    ShortNodes,
    EncodeFails,
    CleanupFails,
}

/// Encodes by direct polynomial evaluation and hashes with the scalar BV
/// leaf and node functions, independently of the encoder and Merkle builder.
#[derive(Default)]
pub(crate) struct Definition {
    pub(super) effect: Effect,
    pub(super) binding: Option<CommitBinding>,
    pub(super) requests: usize,
}

impl CommitBackend for Definition {
    type Error = Fault;
    type Commands = Self;

    fn with_commit<R>(
        &mut self,
        input: OwnedCommitInput,
        finish: impl FnOnce(&mut Self, OwnedCommitInput) -> Result<R, PcsExecutionError<Fault>>,
    ) -> Result<R, PcsExecutionError<Fault>> {
        self.binding = Some(input.binding());
        let result = finish(self, input);
        if self.effect != Effect::CleanupFails {
            return result;
        }
        let cleanup = Fault("cleanup");
        Err(match result {
            Ok(_) => PcsExecutionError::Backend(cleanup),
            Err(original) => PcsExecutionError::Cleanup {
                original: Box::new(original),
                cleanup,
            },
        })
    }
}

impl CommitCommands for Definition {
    type Error = Fault;

    fn encode_commit(
        &mut self,
        request: EncodeCommitRequest,
    ) -> Result<HostOracle, PcsExecutionError<Fault>> {
        let (codeword, nodes) = self.encode(&request, request.rows()?)?;
        Ok(HostOracle::new(codeword, nodes))
    }
}

impl Definition {
    /// The bound request's codeword and flat tree, with this backend's effect.
    fn encode(
        &mut self,
        request: &EncodeCommitRequest,
        rows: &[[u64; 4]],
    ) -> Result<(Vec<F128>, Vec<Digest>), PcsExecutionError<Fault>> {
        assert!(request.is_for(self.binding.as_ref().unwrap()));
        self.requests += 1;
        if matches!(self.effect, Effect::EncodeFails | Effect::CleanupFails) {
            return Err(PcsExecutionError::Backend(Fault("encode")));
        }
        let plan = request.plan();
        let mut codeword = encode_by_definition(
            &packed_rows(rows),
            plan.message_log(),
            plan.code_log(),
            plan.lanes(),
        )?;
        let mut nodes: Vec<Digest> = codeword
            .chunks_exact(plan.lanes())
            .map(|leaf| {
                let bytes = leaf.iter().flat_map(|value| value.to_raw().to_le_bytes());
                hash_leaf(plan.hash_suite(), &bytes.collect::<Vec<_>>())
            })
            .collect();
        let (mut start, mut width) = (0, nodes.len());
        while width > 1 {
            for pair in start..start + width / 2 {
                let left = start + 2 * (pair - start);
                nodes.push(hash_node(plan.hash_suite(), &nodes[left], &nodes[left + 1]));
            }
            start += width;
            width /= 2;
        }
        match self.effect {
            Effect::ShortCodeword => {
                let _ = codeword.pop();
            }
            Effect::ShortNodes => {
                let _ = nodes.pop();
            }
            _ => {}
        }
        Ok((codeword, nodes))
    }
}

/// How a retained oracle answers its query.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum Gather {
    #[default]
    Exact,
    Fails,
    Short,
    /// The backend encoding answers with another commit's request.
    Foreign,
}

/// What the retained oracle's scope saw: each query's counts, and whether
/// each opening scope ended with the banks already released.
#[derive(Default)]
pub(super) struct ScopeLog {
    pub(super) requests: Vec<(usize, usize)>,
    pub(super) closed: Vec<(bool, bool)>,
    pub(super) searches: Vec<GrindSite>,
}

/// The definition backend's codeword and tree, standing in for retained
/// device banks; the opening's one query retires them.
pub(super) struct Banks {
    codeword: Vec<F128>,
    nodes: Vec<Digest>,
}

/// A backend retaining the oracle over [`Definition`]: it keeps the codeword and tree,
/// returns the last node as the root and answers the query by reading them.
#[derive(Default)]
pub(super) struct BackendOracle {
    pub(super) definition: Definition,
    pub(super) gather: Gather,
    /// Whether the retained oracle answers grinds itself.
    pub(super) search: bool,
    /// Rows held by the backend alone, whose level 0 it folds with scalar rounds.
    pub(super) scalar_rows: Option<Arc<[[u64; 4]]>>,
    pub(super) banks: Weak<Banks>,
    pub(super) log: Arc<Mutex<ScopeLog>>,
}

impl CommitBackend for BackendOracle {
    type Error = Fault;
    type Commands = Self;

    fn with_commit<R>(
        &mut self,
        input: OwnedCommitInput,
        finish: impl FnOnce(&mut Self, OwnedCommitInput) -> Result<R, PcsExecutionError<Fault>>,
    ) -> Result<R, PcsExecutionError<Fault>> {
        self.definition.binding = Some(input.binding());
        finish(self, input)
    }
}

impl CommitCommands for BackendOracle {
    type Error = Fault;

    fn encode_commit(
        &mut self,
        request: EncodeCommitRequest,
    ) -> Result<HostOracle, PcsExecutionError<Fault>> {
        self.definition.encode_commit(request)
    }
}

impl BackendCommitCommands for BackendOracle {
    type Oracle = Retained;

    fn encode_commit_backend_oracle(
        &mut self,
        request: EncodeCommitRequest,
    ) -> Result<BackendCommitOutput<Retained>, PcsExecutionError<Fault>> {
        let plan = request.plan();
        // The definition encoder is quadratic, so large geometries use the regular one.
        let (codeword, nodes) = if plan.geometry().log_rows >= 16 {
            let codeword = request.encoder()?.encode_rows(request.rows()?)?;
            let tree = MerkleTree::build_canonical(plan.hash_suite(), &codeword, plan.lanes())?;
            (codeword, tree.into_nodes())
        } else {
            let rows = match &self.scalar_rows {
                Some(rows) => rows,
                None => request.rows()?,
            };
            self.definition.encode(&request, rows)?
        };
        let oracle_binding = self.definition.binding.take().unwrap().oracle_binding();
        let root = *nodes.last().unwrap();
        let banks = Arc::new(Banks { codeword, nodes });
        self.banks = Arc::downgrade(&banks);
        let oracle = Retained {
            banks: Some(banks),
            oracle_binding,
            gather: self.gather,
            search: self.search,
            scalar_rows: self.scalar_rows.clone(),
            scalar_fold: None,
            log: Arc::clone(&self.log),
        };
        if self.gather != Gather::Foreign {
            return Ok(BackendCommitOutput::new(&request, root, oracle));
        }
        let other = OwnedCommitInput::new(request.plan().clone(), request.checked.rows.host()?)?;
        Ok(BackendCommitOutput::new(&other.issue().0, root, oracle))
    }
}

/// The retained banks and the compact identity of the commit they encode,
/// which the backend keeps in place of the commit's row-retaining binding.
pub(super) struct Retained {
    banks: Option<Arc<Banks>>,
    oracle_binding: OracleBinding,
    gather: Gather,
    search: bool,
    scalar_rows: Option<Arc<[[u64; 4]]>>,
    scalar_fold: Option<(RoundState<F128>, usize)>,
    log: Arc<Mutex<ScopeLog>>,
}

impl LevelZeroOracle for Retained {
    type Error = Fault;
    type Commands = Self;

    fn with_open<R>(
        mut self,
        finish: impl FnOnce(&mut Self) -> Result<R, PcsExecutionError<Fault>>,
    ) -> Result<R, PcsExecutionError<Fault>> {
        let banks = Arc::downgrade(self.banks.as_ref().unwrap());
        let log = Arc::clone(&self.log);
        let result = finish(&mut self);
        drop(self);
        let released = banks.upgrade().is_none();
        log.lock().unwrap().closed.push((result.is_ok(), released));
        result
    }
}

impl LevelZeroQueries for Retained {
    type Error = Fault;

    fn folds_level_zero_scalar(&self) -> bool {
        self.scalar_rows.is_some()
    }

    fn begin_level_zero_scalar(
        &mut self,
        request: LevelZeroFold,
    ) -> Result<Option<[F128; 2]>, PcsExecutionError<Fault>> {
        assert!(request.is_for(&self.oracle_binding));
        assert!(request.samples().is_empty());
        let rows = self.scalar_rows.take().unwrap();
        let mut weight = Vec::new();
        for i in 0..rows.len() {
            let low = request.low();
            let e = low[i % low.len()] * request.high()[i / low.len()];
            let [delta, odd] = (0..128).filter(|bit| (e.to_raw() >> bit) & 1 != 0).fold(
                [F128::zero(); 2],
                |[delta, odd], bit| {
                    let [d, w] = request.phi_columns()[bit];
                    [delta + d, odd + w]
                },
            );
            weight.extend([delta + odd, odd]);
        }
        let state = RoundState::new(packed_rows(&rows), weight)?;
        let rounds = request.rounds();
        let record = (rounds != 0).then(|| state.coefficients()).transpose()?;
        self.scalar_fold = Some((state, rounds));
        Ok(record)
    }

    fn bind_level_zero_scalar(
        &mut self,
        challenge: F128,
    ) -> Result<Option<[F128; 2]>, PcsExecutionError<Fault>> {
        let (state, rounds) = self.scalar_fold.as_mut().unwrap();
        state.fold(challenge, false)?;
        *rounds -= 1;
        Ok((*rounds != 0).then(|| state.coefficients()).transpose()?)
    }

    fn finish_level_zero(&mut self) -> Result<LevelZeroFolds, PcsExecutionError<Fault>> {
        let (state, rounds) = self.scalar_fold.take().unwrap();
        assert_eq!(rounds, 0);
        Ok(LevelZeroFolds {
            message: state.message,
            weight: state.weight,
            overflow: Vec::new(),
        })
    }

    fn searches_grinds(&self) -> bool {
        self.search
    }

    /// Answers with the canonical host search, as a device grind would.
    fn search_grind(
        &mut self,
        site: GrindSite,
        snapshot: &PreparedPow,
    ) -> Result<GrindSearch, PcsExecutionError<Fault>> {
        self.log.lock().unwrap().searches.push(site);
        let nonce = snapshot
            .search(u32::from(site.bits.get()))
            .map_err(|_| PcsExecutionError::Backend(Fault("search")))?;
        Ok(GrindSearch::Answered(
            nonce.map(|nonce| u32::try_from(nonce).unwrap()),
        ))
    }

    fn gather(
        &mut self,
        request: LevelZeroQueryRequest,
    ) -> Result<QueryReadback, PcsExecutionError<Fault>> {
        self.log
            .lock()
            .unwrap()
            .requests
            .push((request.queries(), request.siblings()));
        if !request.is_for(&self.oracle_binding) {
            return Err(PcsExecutionError::Backend(Fault("foreign query")));
        }
        if self.gather == Gather::Fails {
            return Err(PcsExecutionError::Backend(Fault("gather")));
        }
        let banks = self
            .banks
            .take()
            .ok_or(PcsExecutionError::Backend(Fault("second gather")))?;
        let width = request.leaf_words() / 2;
        let (positions, nodes) = request.indices().split_at(request.queries());
        let mut words = Vec::with_capacity(request.output_words());
        for &position in positions {
            let start = position as usize * width;
            for value in &banks.codeword[start..start + width] {
                let raw = value.to_raw();
                words.extend([raw as u64, (raw >> 64) as u64]);
            }
        }
        for &node in nodes {
            words.extend(digest_lanes(&banks.nodes[node as usize]));
        }
        if self.gather == Gather::Short {
            let _ = words.pop();
        }
        Ok(QueryReadback::new(words))
    }
}

/// Forwards the non-`Clone` input and the commit callback to `B`.
pub(super) struct Forward<B>(pub(super) B);

impl<B: CommitBackend> CommitBackend for Forward<B> {
    type Error = B::Error;
    type Commands = B::Commands;

    fn with_commit<R>(
        &mut self,
        input: OwnedCommitInput,
        finish: impl FnOnce(
            &mut B::Commands,
            OwnedCommitInput,
        ) -> Result<R, PcsExecutionError<B::Error>>,
    ) -> Result<R, PcsExecutionError<B::Error>> {
        self.0.with_commit(input, finish)
    }
}
