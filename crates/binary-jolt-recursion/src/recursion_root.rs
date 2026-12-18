//! Native verification of the root of a continuation recursion tree.
//!
//! The trusted inputs are one chunk request of the execution (its context names
//! the program key, public I/O, chunk count and advice identity) and the
//! recursive program keys. The verifier derives the root context from these inputs.

use crate::{
    aggregator::admit_chunk_child,
    continuation::{KeyRoute, Request},
    envelope::FrameError,
    guest::ScopedFrameInput,
    recursion_union::{Child, Status},
};
use binary_jolt_verifier::admission::{AdmissionError, ContinuationPolicy, DescriptorPolicy};
use binary_jolt_verifier::join::{compose, union::RootRequest, NoObserver};
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, RegistrationDescriptor},
        Admission,
    },
    advice::{AdvicePolicy, CheckedAdvisedExecution},
    join::group::{AuthenticatedNode, ContextKeys, GroupContext, NodeKind, Port, VerifiedInterval},
    key::ProgramKey,
    whir::WhirBits,
};
use serde::{Deserialize, Serialize};
use std::{
    error::Error,
    fmt::{Display, Formatter, Result as FmtResult},
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RecursionPolicy {
    #[default]
    Disabled,
    Experimental,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RootPin {
    pub base_key_digest: String,
}

impl RootPin {
    pub fn for_key(key: &ProgramKey<WhirBits>) -> Self {
        Self {
            base_key_digest: hex::encode(key.digest()),
        }
    }

    pub(crate) fn matches(&self, key: &ProgramKey<WhirBits>) -> bool {
        *self == Self::for_key(key)
    }
}

/// The application's trusted Node key and base key pin, and the data naming the
/// execution to verify. The first chunk's context binds its public I/O and advice.
pub struct RootVerification<'a> {
    pub chunk_context: &'a [u8],
    pub chunk_request: &'a [u8],
    pub base_descriptor: &'a [u8],
    pub node_key: &'a [u8],
    pub pin: &'a RootPin,
}

pub fn verify_root(
    verification: &RootVerification<'_>,
    root: &[u8],
    continuation_policy: ContinuationPolicy,
    recursion_policy: RecursionPolicy,
) -> Result<VerifiedRoot, RootError> {
    verify_root_with_replay(
        verification,
        root,
        continuation_policy,
        recursion_policy,
        None,
    )
}

pub(crate) fn verify_root_with_replay(
    verification: &RootVerification<'_>,
    root: &[u8],
    continuation_policy: ContinuationPolicy,
    recursion_policy: RecursionPolicy,
    replay: Option<ScopedFrameInput<'_>>,
) -> Result<VerifiedRoot, RootError> {
    let _span = tracing::info_span!("recursion.root.verify").entered();
    if recursion_policy == RecursionPolicy::Disabled {
        return Err(RootError::Disabled);
    }
    let policy = DescriptorPolicy {
        continuation: continuation_policy,
        ..DescriptorPolicy::release()
    };
    let admission = admit_chunk_child(policy, verification.base_descriptor)
        .map_err(RootError::BaseAdmission)?;
    let request = Request::parse(verification.chunk_request, verification.chunk_context)
        .map_err(RootError::Request)?;
    let row = rows::node().map_err(|_| RootError::Key(NodeKind::Upper))?;
    let (root, receipt) = Child::parse_with_receipt(root).map_err(RootError::Frame)?;
    if (receipt.start, receipt.end) != (0, request.chunk_count) {
        return Err(RootError::Incomplete);
    }
    let interval = verify_node(
        &request,
        root,
        &row,
        verification.node_key,
        KeyRoute::Framed(&admission),
        Some(verification.pin),
        replay,
    )?;
    finish(&request, interval)
}

fn verify_node(
    request: &Request<'_>,
    root: Child<'_>,
    row: &RegistrationDescriptor,
    key: &[u8],
    route: KeyRoute<'_>,
    pin: Option<&RootPin>,
    replay: Option<ScopedFrameInput<'_>>,
) -> Result<VerifiedInterval<AuthenticatedNode>, RootError> {
    let (digest, admission) =
        admit_key(key, row, DescriptorPolicy::release()).ok_or(RootError::Key(NodeKind::Upper))?;
    with_group_context_on(
        request,
        ContextKeys::Node(&digest),
        route,
        |group, common, parameters| {
            if let Some(pin) = pin {
                let key = group.preprocessing.key().ok_or(RootError::BaseKey)?;
                if !pin.matches(key) {
                    return Err(RootError::BaseKey);
                }
            }
            let gamma = group
                .canonical_context(parameters, Some(common))
                .map_err(|_| RootError::Context)?;
            root.with_node_using(
                &admission,
                |pp| match replay {
                    Some(replay) => replay.preprocessing(pp),
                    None => pp,
                },
                |proof| {
                    if let Some(replay) = replay {
                        replay
                            .check(&proof, Some(&digest))
                            .map_err(|_| Status::Context as u64)?;
                    }
                    compose(
                        RootRequest {
                            context: group,
                            expected_gamma: &gamma,
                            keys: digest,
                            proof,
                        },
                        NoObserver,
                    )
                    .map_err(|_| Status::Verification as u64)
                },
            )
            .map_err(RootError::Verify)
        },
    )
}

pub struct VerifiedRoot {
    pub interval: VerifiedInterval<AuthenticatedNode>,
    pub chunk_count: u32,
    pub final_pc: u64,
}

/// Why a root was refused. The codes are the census guest and loader codes.
#[derive(Debug, PartialEq, Eq)]
pub enum RootError {
    Disabled,
    BaseAdmission(AdmissionError),
    BaseKey,
    Request(u64),
    Admission(u64),
    Key(NodeKind),
    Frame(FrameError),
    Context,
    Verify(u64),
    Incomplete,
}

impl Display for RootError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Disabled => f.write_str("recursive roots are disabled"),
            Self::BaseAdmission(error) => write!(f, "base descriptor admission: {error}"),
            Self::BaseKey => f.write_str("base key does not match the root pin"),
            Self::Request(code) => write!(f, "trusted chunk request ({code})"),
            Self::Admission(code) => write!(f, "trusted execution admission ({code})"),
            Self::Key(kind) => write!(f, "trusted {kind:?} key"),
            Self::Frame(error) => write!(f, "root frame ({error:?})"),
            Self::Context => f.write_str("root context"),
            Self::Verify(code) => write!(f, "root verification ({code})"),
            Self::Incomplete => f.write_str("root is not complete"),
        }
    }
}

impl Error for RootError {}

fn finish(
    request: &Request<'_>,
    interval: VerifiedInterval<AuthenticatedNode>,
) -> Result<VerifiedRoot, RootError> {
    let final_pc = match interval.receipt().right {
        Port::Completion { final_pc } => final_pc,
        Port::Genesis { .. } | Port::Interior(_) => return Err(RootError::Incomplete),
    };
    Ok(VerifiedRoot {
        interval,
        chunk_count: request.chunk_count,
        final_pc,
    })
}

pub(crate) fn with_group_context_on<T>(
    request: &Request<'_>,
    keys: ContextKeys<'_>,
    route: KeyRoute<'_>,
    run: impl FnOnce(&GroupContext<'_, WhirBits>, &CheckedAdvisedExecution, u8) -> Result<T, RootError>,
) -> Result<T, RootError> {
    request
        .with_parameters(
            route,
            |_| Ok(()),
            |(), preprocessing, common, parameter_set| {
                let group = GroupContext {
                    preprocessing: &preprocessing,
                    execution: common.execution(),
                    chunk_count: request.chunk_count,
                    genesis_log_T: request.log_T,
                    genesis_log_ram: request.genesis_log_ram,
                    keys,
                    policy: AdvicePolicy::Require,
                    expected_halt_pc: None,
                };
                run(&group, common, parameter_set)
            },
        )
        .map_err(RootError::Admission)?
}

fn admit_key(
    bytes: &[u8],
    row: &RegistrationDescriptor,
    policy: DescriptorPolicy,
) -> Option<([u8; 32], Admission)> {
    let admission = Admission::admit(policy, &row.encode()).ok()?;
    let key =
        ProgramKey::<WhirBits>::from_bytes_descriptor(&(), row.digest(), bytes, &admission).ok()?;
    Some((*key.digest(), admission))
}

#[cfg(feature = "test-utils")]
pub use legacy::{verify, with_group_context, RootInputs, RootKeys};

#[cfg(feature = "test-utils")]
mod legacy {
    use super::{admit_key, finish, verify_node, with_group_context_on, RootError, VerifiedRoot};
    use crate::{
        continuation::{KeyRoute, Request},
        memory::CONFIGURATION as UNION_CONFIGURATION,
        recursion_union::{node_descriptor, node_row, Child, Status},
    };
    use binary_jolt_verifier::{
        admission::{descriptor::rows::RV64IM_ALL_XBIGINT, DescriptorPolicy},
        advice::CheckedAdvisedExecution,
        join::{
            compose,
            group::{AuthenticatedNode, ContextKeys, GroupContext, NodeKind, VerifiedInterval},
            union::{RecursiveKeys, RootRequest},
            NoObserver,
        },
        whir::WhirBits,
    };
    /// Bytes the root verifier trusts, plus the untrusted root frame.
    pub struct RootInputs<'a> {
        pub context: &'a [u8],
        pub request: &'a [u8],
        pub keys: RootKeys<'a>,
        pub root: &'a [u8],
    }

    #[derive(Clone, Copy)]
    pub enum RootKeys<'a> {
        GroupAndUnion { group: &'a [u8], upper: &'a [u8] },
        Node { key: &'a [u8] },
    }

    impl RootKeys<'_> {
        fn verify(
            self,
            request: &Request<'_>,
            root: Child<'_>,
        ) -> Result<VerifiedInterval<AuthenticatedNode>, RootError> {
            match self {
                Self::GroupAndUnion { group, upper } => {
                    let digest = |kind, bytes: &[u8]| {
                        let row = node_row(kind).map_err(|_| RootError::Key(kind))?;
                        admit_key(bytes, &row, DescriptorPolicy::experimental())
                            .map(|(digest, _)| digest)
                            .ok_or(RootError::Key(kind))
                    };
                    let keys = RecursiveKeys {
                        group: digest(NodeKind::Group, group)?,
                        upper: digest(NodeKind::Upper, upper)?,
                    };
                    with_group_context(
                        request,
                        ContextKeys::Legacy(&keys.as_array()),
                        |group, common, parameter_set| {
                            let gamma = group
                                .canonical_context(parameter_set, Some(common))
                                .map_err(|_| RootError::Context)?;
                            root.with_node(|proof| {
                                compose(
                                    RootRequest {
                                        context: group,
                                        expected_gamma: &gamma,
                                        keys,
                                        proof,
                                    },
                                    NoObserver,
                                )
                                .map_err(|_| Status::Verification as u64)
                            })
                            .map_err(RootError::Verify)
                        },
                    )
                }
                Self::Node { key } => {
                    let row = node_descriptor().map_err(|_| RootError::Key(NodeKind::Upper))?;
                    verify_node(request, root, &row, key, benchmark(), None, None)
                }
            }
        }
    }

    fn benchmark() -> KeyRoute<'static> {
        KeyRoute::Benchmark(DescriptorPolicy::experimental())
    }

    pub fn verify(inputs: &RootInputs<'_>) -> Result<VerifiedRoot, RootError> {
        let configuration = match inputs.keys {
            RootKeys::GroupAndUnion { .. } => UNION_CONFIGURATION,
            RootKeys::Node { .. } => RV64IM_ALL_XBIGINT,
        };
        let root =
            Child::parse_for_verification(inputs.root, configuration).map_err(RootError::Frame)?;
        let request = Request::parse(inputs.request, inputs.context).map_err(RootError::Request)?;
        finish(&request, inputs.keys.verify(&request, root)?)
    }

    pub fn with_group_context<T>(
        request: &Request<'_>,
        keys: ContextKeys<'_>,
        run: impl FnOnce(
            &GroupContext<'_, WhirBits>,
            &CheckedAdvisedExecution,
            u8,
        ) -> Result<T, RootError>,
    ) -> Result<T, RootError> {
        with_group_context_on(request, keys, benchmark(), run)
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "the root pin JSON is a fixed vector")]
mod tests {
    use super::{verify_root, RecursionPolicy, RootError, RootPin, RootVerification};
    use binary_jolt_arith::Addon;
    use binary_jolt_verifier::admission::{descriptor::rows, AdmissionError, ContinuationPolicy};

    fn root_inputs(row: &[u8]) -> RootVerification<'_> {
        RootVerification {
            chunk_context: &[],
            chunk_request: &[],
            base_descriptor: row,
            node_key: &[],
            pin: &EMPTY_PIN,
        }
    }

    static EMPTY_PIN: RootPin = RootPin {
        base_key_digest: String::new(),
    };

    // keep: (e) root verification requires an independent recursion opt-in
    #[test]
    fn root_requires_recursion_opt_in() {
        assert!(matches!(
            verify_root(
                &root_inputs(&[]),
                &[],
                ContinuationPolicy::RequireCertified,
                RecursionPolicy::default()
            ),
            Err(RootError::Disabled)
        ));
    }

    // keep: (e) opting into recursion alone does not admit uncertified continuation rows
    #[test]
    fn root_requires_continuation_opt_in() {
        let configuration = rows::RV64IM_ZICCLSM_XKECCAK.with(Addon::Xbigint);
        let row = rows::continuation_advice_benchmark(configuration)
            .unwrap()
            .encode();
        assert!(matches!(
            verify_root(
                &root_inputs(&row),
                &[],
                ContinuationPolicy::RequireCertified,
                RecursionPolicy::Experimental
            ),
            Err(RootError::BaseAdmission(
                AdmissionError::ContinuationNotCertified
            ))
        ));
    }

    // keep: (d) the root pin has a single canonical JSON field
    #[test]
    fn root_pin_json() {
        let json = r#"{"base_key_digest":"bb"}"#;
        let pin: RootPin = serde_json::from_str(json).unwrap();
        assert_eq!(pin.base_key_digest, "bb");
        assert_eq!(serde_json::to_string(&pin).unwrap(), json);
        assert!(
            serde_json::from_str::<RootPin>(r#"{"base_key_digest":"bb","key_digest":"aa"}"#)
                .is_err()
        );
        assert!(serde_json::from_str::<RootPin>("{}").is_err());
    }
}
