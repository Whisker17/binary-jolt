use super::*;

/// Level-zero commit geometry after the schedule and initial-lane checks.
#[derive(Clone, Debug)]
pub struct CommitPlan {
    statics: Option<StaticGeometry>,
    geometry: BitsGeometry,
    context: Arc<OracleContext>,
    hash_suite: HashSuite,
    message_log: usize,
    code_log: usize,
    lanes: usize,
    leaf_bytes: usize,
    commit_samples: usize,
}

impl CommitPlan {
    pub(crate) fn snapshot(geometry: BitsGeometry) -> Result<Self, WhirError> {
        Self::new(
            geometry,
            OracleContext::Geometry(Schedule::snapshot(geometry.log_rows)?),
        )
    }

    pub(crate) fn new(geometry: BitsGeometry, context: OracleContext) -> Result<Self, WhirError> {
        let schedule = context.schedule();
        let first = schedule.validate_geometry(geometry)?;
        let lanes = first.initial_lanes()?;
        Ok(Self {
            geometry,
            statics: None,
            message_log: first.c,
            code_log: first.d,
            lanes,
            leaf_bytes: first.leaf_bytes,
            commit_samples: schedule.commit_samples(),
            context: Arc::new(context),
            hash_suite: HashSuite::default(),
        })
    }

    /// The same plan, hashing its Merkle tree and every later oracle of its
    /// opening under `suite`. Plans default to SHA3-256.
    pub fn with_hash_suite(self, hash_suite: HashSuite) -> Self {
        Self { hash_suite, ..self }
    }

    /// The suite of this commitment's Merkle trees.
    pub fn hash_suite(&self) -> HashSuite {
        self.hash_suite
    }

    /// The canonical trace plan, validated without rows, of a commitment
    /// `opening` opens ([`TraceContext::for_opening`]): it draws and answers
    /// the commit samples of that opening's level 0.
    pub fn trace(
        geometry: BitsGeometry,
        parameters: ParameterSet,
        opening: TraceOpening,
    ) -> Result<Self, WhirError> {
        let mut plan = Self::new(
            geometry,
            OracleContext::Trace(TraceContext::for_opening(geometry, parameters, opening)?),
        )?;
        if let TraceOpening::Committed { statics } = opening {
            plan.statics = Some(statics);
        }
        Ok(plan)
    }

    pub fn static_geometry(&self) -> Option<StaticGeometry> {
        self.statics
    }

    /// An explicit-schedule plan; such plans carry no trace parameter set.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn with_schedule(geometry: BitsGeometry, schedule: Schedule) -> Result<Self, WhirError> {
        Self::new(geometry, OracleContext::Geometry(schedule))
    }

    pub(crate) fn check_rows(&self, len: usize) -> Result<(), WhirError> {
        let count = power(WhirPart::Rows, self.geometry.log_rows)?;
        if len != count {
            return Err(WhirError::Shape {
                part: WhirPart::Rows,
                expected: count,
                actual: len,
            });
        }
        Ok(())
    }

    /// Builds the domain constants and checks that they cover every level.
    pub(crate) fn domain(&self) -> Result<DomainTable, WhirError> {
        let table = DomainTable::new(self.message_log, self.code_log)?;
        for level in self.context.schedule().levels() {
            table.validate_dimensions(level.c, level.d)?;
        }
        Ok(table)
    }

    /// The level-zero encoder over a table this plan's [`Self::domain`] built.
    pub(crate) fn encoder<'a>(
        &self,
        table: &'a DomainTable,
    ) -> Result<Encoder<'a, F128>, WhirError> {
        Ok(
            Encoder::new(table, self.message_log, self.code_log, self.lanes)?
                .with_hash_suite(self.hash_suite),
        )
    }

    /// The opening context this commitment is made for.
    pub fn context(&self) -> &OracleContext {
        &self.context
    }

    /// The schedule this commitment is opened on.
    pub fn schedule(&self) -> &Schedule {
        self.context.schedule()
    }

    pub fn geometry(&self) -> BitsGeometry {
        self.geometry
    }

    /// `None` for explicit and static schedules.
    pub fn trace_parameter_set(&self) -> Option<ParameterSet> {
        match self.context() {
            OracleContext::Trace(_) => Some(self.context.parameters()),
            OracleContext::Geometry(_) => None,
        }
    }

    /// `c`: the message has `2^c` positions per lane.
    pub fn message_log(&self) -> usize {
        self.message_log
    }

    /// `d`: the codeword has `2^d` positions per lane.
    pub fn code_log(&self) -> usize {
        self.code_log
    }

    pub fn lanes(&self) -> usize {
        self.lanes
    }

    pub fn leaf_bytes(&self) -> usize {
        self.leaf_bytes
    }

    pub fn commit_samples(&self) -> usize {
        self.commit_samples
    }

    /// Bounds on the opening's level-zero query of this plan's oracle. Its
    /// `2^d` leaves are only representable once the domain covers `d`, so a
    /// commit computes it after [`Self::domain`].
    pub(crate) fn query_capacity(&self) -> Result<LevelZeroQueryCapacity, WhirError> {
        let first = self.context.schedule().validate_geometry(self.geometry)?;
        let mut first = first.clone();
        if let (Some(parameters), Queries::Count(count)) =
            (self.trace_parameter_set(), first.queries)
        {
            // A committed-mode opening reads level 0 at its source's query
            // count or at a join's common positions, either of which can
            // exceed this schedule's.
            let bound = Selection::level_zero_query_bound(self.geometry, parameters)?;
            let bound = u32::try_from(bound).map_err(|_| WhirError::LengthOverflow {
                part: WhirPart::Leaves,
            })?;
            first.queries = Queries::Count(count.max(bound));
        }
        LevelZeroQueryCapacity::new(&first)
    }
}

/// Canonical commit geometry, domain constants and output sizes, checked without
/// allocating rows. Clones share the domain; each row attachment receives a
/// fresh commit identity.
#[derive(Clone)]
pub struct CheckedCommitShape {
    pub(crate) plan: CommitPlan,
    domain: Arc<DomainTable>,
    codeword_len: usize,
    node_count: usize,
    leaves: usize,
    capacity: LevelZeroQueryCapacity,
}

impl CheckedCommitShape {
    /// The immutable table determines the encoder. The opening and any
    /// common join positions determine the capacity of its query buffers.
    pub fn static_oracle(geometry: StaticGeometry, queries: usize) -> Result<Self, WhirError> {
        let table = Schedule::static_table(geometry)?;
        let opening = Schedule::static_opening(geometry)?;
        let committed = table.validate_geometry(geometry.table())?;
        let first = opening.validate_geometry(geometry.table())?;
        if (first.k, first.c, first.d, first.kind)
            != (committed.k, committed.c, committed.d, committed.kind)
        {
            return Err(WhirError::JoinFormatMismatch);
        }
        let mut bound = queries;
        for level in opening.levels() {
            bound = bound.max(LevelZeroQueryCapacity::new(level)?.queries());
        }
        let capacity = LevelZeroQueryCapacity::selected(first, bound)?;
        let mut shape = Self::new(CommitPlan::new(
            geometry.table(),
            OracleContext::Geometry(opening),
        )?)?;
        shape.capacity = capacity;
        Ok(shape)
    }

    pub fn layer_bases(&self) -> Result<Vec<Vec<F128>>, WhirError> {
        self.plan.encoder(&self.domain)?.layer_bases()
    }

    pub fn opening_binding(&self) -> OracleBinding {
        OracleBinding::later(0, self.leaves, self.capacity)
    }

    /// Checks the canonical snapshot schedule before the backend supplies the rows.
    pub fn snapshot(geometry: BitsGeometry) -> Result<Self, WhirError> {
        Self::new(CommitPlan::snapshot(geometry)?)
    }

    pub(super) fn new(plan: CommitPlan) -> Result<Self, WhirError> {
        let domain = Arc::new(plan.domain()?);
        let encoder = plan.encoder(&domain)?;
        let codeword_len = encoder.code_len();
        let leaves = encoder.code_positions();
        let node_count = MerkleTree::node_count(leaves)?;
        let capacity = plan.query_capacity()?;
        Ok(Self {
            plan,
            domain,
            codeword_len,
            node_count,
            leaves,
            capacity,
        })
    }

    /// Performs the trace commit's canonical domain, encoder and query checks
    /// before trace storage exists.
    pub fn trace(
        geometry: BitsGeometry,
        parameters: ParameterSet,
        opening: TraceOpening,
    ) -> Result<Self, WhirError> {
        Self::new(CommitPlan::trace(geometry, parameters, opening)?)
    }

    /// Selects the Merkle digest suite while keeping every geometry check.
    pub fn with_hash_suite(self, hash_suite: HashSuite) -> Self {
        Self {
            plan: self.plan.with_hash_suite(hash_suite),
            ..self
        }
    }

    /// Attaches exactly the admitted row count without changing the plan. The
    /// caller retains ownership of its row allocation.
    pub fn attach_rows(self, rows: &Arc<[[u64; 4]]>) -> Result<OwnedCommitInput, WhirError> {
        self.plan.check_rows(rows.len())?;
        let oracle = OracleBinding(Arc::new(OracleShape {
            level: 0,
            leaves: self.leaves,
            capacity: self.capacity,
        }));
        Ok(OwnedCommitInput {
            checked: Arc::new(CheckedCommit {
                shape: self,
                rows: CommitRows::Host(Arc::clone(rows)),
                oracle,
            }),
        })
    }

    /// Attaches an existing backend producer's immutable row identity. The
    /// backend then answers any commit samples from its rows.
    pub fn attach_backend_oracle(
        self,
        rows: usize,
        source: Arc<()>,
    ) -> Result<OwnedCommitInput, WhirError> {
        self.plan.check_rows(rows)?;
        let oracle = OracleBinding(Arc::new(OracleShape {
            level: 0,
            leaves: self.leaves,
            capacity: self.capacity,
        }));
        Ok(OwnedCommitInput {
            checked: Arc::new(CheckedCommit {
                shape: self,
                rows: CommitRows::BackendOracle { rows, source },
                oracle,
            }),
        })
    }

    pub fn plan(&self) -> &CommitPlan {
        &self.plan
    }
    pub fn codeword_len(&self) -> usize {
        self.codeword_len
    }
    pub fn node_count(&self) -> usize {
        self.node_count
    }
    pub fn query_capacity(&self) -> LevelZeroQueryCapacity {
        self.capacity
    }

    pub(crate) fn encoder(&self) -> Result<Encoder<'_, F128>, WhirError> {
        self.plan.encoder(&self.domain)
    }
}

#[derive(Clone)]
pub(crate) enum CommitRows {
    Host(Arc<[[u64; 4]]>),
    BackendOracle { rows: usize, source: Arc<()> },
}
impl CommitRows {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Host(rows) => rows.len(),
            Self::BackendOracle { rows, .. } => *rows,
        }
    }
    pub(crate) fn host(&self) -> Result<&Arc<[[u64; 4]]>, WhirError> {
        match self {
            Self::Host(rows) => Ok(rows),
            Self::BackendOracle { .. } => Err(WhirError::InvalidSchedule { level: 0 }),
        }
    }
}

/// The row allocation attached to a canonical checked shape.
pub(crate) struct CheckedCommit {
    shape: CheckedCommitShape,
    pub(crate) rows: CommitRows,
    pub(crate) oracle: OracleBinding,
}

impl Deref for CheckedCommit {
    type Target = CheckedCommitShape;
    fn deref(&self) -> &Self::Target {
        &self.shape
    }
}

/// The validated plan and the caller's row allocation. Not `Clone`: the
/// continuation consumes it to issue the single encode request.
pub struct OwnedCommitInput {
    pub(super) checked: Arc<CheckedCommit>,
}

impl OwnedCommitInput {
    /// Every canonical check a commit makes before encoding: the row count,
    /// then the domain and its coverage of every level, then the encoder shape.
    pub(crate) fn new(plan: CommitPlan, rows: &Arc<[[u64; 4]]>) -> Result<Self, WhirError> {
        plan.check_rows(rows.len())?;
        CheckedCommitShape::new(plan)?.attach_rows(rows)
    }

    /// [`Self::new`] of the canonical trace plan of `geometry` and `parameters`:
    /// every check the trace commit makes before its backend sees the input,
    /// for a caller that prices the input before committing it.
    pub fn trace(
        geometry: BitsGeometry,
        parameters: ParameterSet,
        opening: TraceOpening,
        rows: &Arc<[[u64; 4]]>,
    ) -> Result<Self, WhirError> {
        Self::new(CommitPlan::trace(geometry, parameters, opening)?, rows)
    }

    /// Whether the checked request owns this exact immutable row allocation.
    pub fn matches_rows(&self, rows: &Arc<[[u64; 4]]>) -> bool {
        matches!(&self.checked.rows, CommitRows::Host(host) if Arc::ptr_eq(host, rows))
    }

    pub fn matches_backend_oracle(&self, source: &Arc<()>) -> bool {
        matches!(&self.checked.rows, CommitRows::BackendOracle { source: actual, .. } if Arc::ptr_eq(actual, source))
    }

    pub fn shape(&self) -> &CheckedCommitShape {
        &self.checked.shape
    }

    pub fn plan(&self) -> &CommitPlan {
        &self.checked.plan
    }

    /// Shares the checked input without copying rows.
    pub fn binding(&self) -> CommitBinding {
        CommitBinding {
            checked: Arc::clone(&self.checked),
        }
    }

    /// Field elements in the position-major codeword.
    pub fn codeword_len(&self) -> usize {
        self.checked.codeword_len
    }

    /// Retained Merkle digests, leaf layer first and root last.
    pub fn node_count(&self) -> usize {
        self.checked.node_count
    }

    /// Bounds on the opening's level-zero query of the checked oracle, which a
    /// backend retaining the oracle reserves room for at admission.
    pub fn query_capacity(&self) -> LevelZeroQueryCapacity {
        self.checked.oracle.capacity()
    }

    pub(crate) fn issue(self) -> (EncodeCommitRequest, Arc<CheckedCommit>) {
        let request = EncodeCommitRequest {
            checked: Arc::clone(&self.checked),
        };
        (request, self.checked)
    }
}

/// Identity of one checked commit input, held by the backend's commands.
#[derive(Clone)]
pub struct CommitBinding {
    pub(super) checked: Arc<CheckedCommit>,
}

impl CommitBinding {
    pub fn plan(&self) -> &CommitPlan {
        &self.checked.plan
    }

    /// The compact identity of the checked input's level-zero oracle, which a
    /// backend retaining the oracle keeps in place of this binding once it has encoded.
    pub fn oracle_binding(&self) -> OracleBinding {
        self.checked.oracle.clone()
    }
}

/// The single encode request of one commit; not `Clone`.
pub struct EncodeCommitRequest {
    pub(super) checked: Arc<CheckedCommit>,
}

impl EncodeCommitRequest {
    pub fn plan(&self) -> &CommitPlan {
        &self.checked.plan
    }

    /// Packed rows; message element `s` is word pair `2(s mod 2)` of row `s/2`.
    pub fn rows(&self) -> Result<&[[u64; 4]], WhirError> {
        Ok(self.checked.rows.host()?.as_ref())
    }
    pub fn row_count(&self) -> usize {
        self.checked.rows.len()
    }

    /// Field elements in the position-major codeword.
    pub fn codeword_len(&self) -> usize {
        self.checked.codeword_len
    }

    /// Retained Merkle digests, leaf layer first and root last.
    pub fn node_count(&self) -> usize {
        self.checked.node_count
    }

    pub(crate) fn encoder(&self) -> Result<Encoder<'_, F128>, WhirError> {
        self.checked.encoder()
    }

    pub fn is_for(&self, binding: &CommitBinding) -> bool {
        Arc::ptr_eq(&self.checked, &binding.checked)
    }

    /// Transform constants from this request's checked [`Encoder::layer_bases`].
    pub fn layer_bases(&self) -> Result<Vec<Vec<F128>>, WhirError> {
        self.encoder()?.layer_bases()
    }
}

/// The identity and shape of one commit's level-zero oracle, shared without
/// its rows, domain constants or any backend storage. Issued once per checked
/// input; equal shapes from another input are a different binding.
#[derive(Clone, Debug)]
pub struct OracleBinding(Arc<OracleShape>);

#[derive(Debug)]
struct OracleShape {
    level: usize,
    leaves: usize,
    capacity: LevelZeroQueryCapacity,
}

impl OracleBinding {
    /// A fresh binding for the oracle of later level `level`.
    pub(crate) fn later(level: usize, leaves: usize, capacity: LevelZeroQueryCapacity) -> Self {
        Self(Arc::new(OracleShape {
            level,
            leaves,
            capacity,
        }))
    }

    pub fn is(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// The schedule level of the bound oracle: 0 for a commit's.
    pub fn level(&self) -> usize {
        self.0.level
    }

    /// Leaves of the level-zero tree, a power of two.
    pub(crate) fn leaves(&self) -> usize {
        self.0.leaves
    }

    pub(crate) fn capacity(&self) -> LevelZeroQueryCapacity {
        self.0.capacity
    }
}

/// A backend encoding reply: the root it read back and the backend's handle
/// to the codeword and tree it retains, bound to the request it answered.
pub struct BackendCommitOutput<O> {
    pub(super) oracle_binding: OracleBinding,
    root: Digest,
    pub(super) oracle: O,
}

impl<O> BackendCommitOutput<O> {
    pub fn new(request: &EncodeCommitRequest, root: Digest, oracle: O) -> Self {
        Self {
            oracle_binding: request.checked.oracle.clone(),
            root,
            oracle,
        }
    }

    /// The root and handle, when they answer `checked`. A reply for another
    /// commit's request could not authenticate this commit's level-zero
    /// leaves, so it is refused as that authentication failure.
    pub(crate) fn checked(
        self,
        checked: &CheckedCommit,
    ) -> Result<(Digest, (O, OracleBinding)), WhirError> {
        if !self.oracle_binding.is(&checked.oracle) {
            return Err(WhirError::MerkleAuthentication { level: 0 });
        }
        Ok((self.root, (self.oracle, self.oracle_binding)))
    }
}

/// A backend's whole codeword and tree, checked against the plan by PCS.
pub struct HostOracle {
    codeword: Vec<F128>,
    nodes: Vec<Digest>,
}

impl HostOracle {
    pub fn new(codeword: Vec<F128>, nodes: Vec<Digest>) -> Self {
        Self { codeword, nodes }
    }

    pub(crate) fn checked(
        self,
        checked: &CheckedCommit,
    ) -> Result<(Vec<F128>, MerkleTree), WhirError> {
        if self.codeword.len() != checked.codeword_len {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: checked.codeword_len,
                actual: self.codeword.len(),
            });
        }
        let tree = MerkleTree::from_nodes(self.nodes, checked.encoder()?.code_positions())?;
        Ok((self.codeword, tree))
    }
}
