//! The Lean declarations behind the base path: the `Tables` definitions of each polynomial id,
//! the `Semantics` value of each derived id, and the constraint entries of
//! `Protocol/Constraints.lean` (`LaneRowsHold` … `ColumnClaimsCorrect`) with their batch
//! grouping.
//!
//! `grouping` records these names in `Names`, and `Tests/Protocol/Catalogue.lean` `#check`s each
//! one, so no table here can name a declaration that does not exist. The polynomial and
//! derived-id tables are exhaustive `match`es on the Rust id enums, so a new Rust variant does
//! not compile until it is mapped.

use binary_jolt_verifier::ids::{
    CommittedPolynomial, DerivedId, PolynomialId, StaticPolynomial, VirtualPolynomial,
};

/// Lean names, fully qualified, without repeats, in first-use order.
#[derive(Default)]
pub(crate) struct Names(Vec<String>);

impl Names {
    /// Records `name`, which is relative to `BinaryJoltQed` when it starts with `Lane.` or
    /// `Rv64i.` and to `BinaryJoltQed.Protocol` otherwise.
    pub(crate) fn cite(&mut self, name: &str) {
        let namespace = if name.starts_with("Lane.") || name.starts_with("Rv64i.") {
            "BinaryJoltQed"
        } else {
            "BinaryJoltQed.Protocol"
        };
        let full = format!("{namespace}.{name}");
        if !self.0.contains(&full) {
            self.0.push(full);
        }
    }

    /// Records each of `names` in order.
    pub(crate) fn cite_all(&mut self, names: &[&str]) {
        for name in names {
            self.cite(name);
        }
    }

    /// The recorded names.
    pub(crate) fn into_list(self) -> Vec<String> {
        self.0
    }
}

/// The `Tables` definitions (or `EvalContext` fields) from which `Protocol/Catalogue/Semantics.lean`
/// builds the table of `polynomial`, relative to `BinaryJoltQed.Protocol`; empty for an id
/// outside the base path, which `Semantics` maps to `none`.
pub(crate) fn polynomial_definitions(polynomial: PolynomialId) -> &'static [&'static str] {
    match polynomial {
        PolynomialId::Committed(p) => match p {
            CommittedPolynomial::VariantBits => &["Tables.variantBits"],
            CommittedPolynomial::PosRa0 | CommittedPolynomial::PosRa1 => &["Tables.posTable"],
            CommittedPolynomial::ShouldBranch => &["Tables.sbTable"],
            CommittedPolynomial::Inc => &["Tables.incTable"],
            CommittedPolynomial::Column(_) => &["Tables.column"],
            CommittedPolynomial::BridgeColumns => &[],
        },
        PolynomialId::Virtual(p) => match p {
            VirtualPolynomial::Az => &["Tables.laneA", "Tables.routedWitness"],
            VirtualPolynomial::Bz => &["Tables.laneB", "Tables.routedWitness"],
            VirtualPolynomial::Cz => &["Tables.laneC", "Tables.routedWitness"],
            VirtualPolynomial::RouterFold(_) => &["Tables.routerFold"],
            VirtualPolynomial::Rs1Value => &["Tables.rs1"],
            VirtualPolynomial::Rs2Value => &["Tables.rs2"],
            VirtualPolynomial::RdPreValue => &["Tables.rdPre"],
            VirtualPolynomial::RamReadValue => &["Tables.ramRead"],
            VirtualPolynomial::NextPC => &["Tables.nextPC"],
            VirtualPolynomial::PC => &["Tables.pc"],
            VirtualPolynomial::Imm => &["Tables.imm"],
            VirtualPolynomial::FallThroughPC => &["Tables.ft"],
            VirtualPolynomial::PCPlusImm => &["Tables.pcImm"],
            VirtualPolynomial::Variant => &["Tables.variant"],
            VirtualPolynomial::ShiftKind => &["Tables.shiftKind"],
            VirtualPolynomial::AccessKind => &["Tables.accessKind"],
            VirtualPolynomial::KeyKind => &["Tables.keyKind"],
            VirtualPolynomial::Branch => &["Tables.branch"],
            VirtualPolynomial::Store => &["Tables.store"],
            VirtualPolynomial::Rs1Ra => &["Tables.rs1Ra"],
            VirtualPolynomial::Rs2Ra => &["Tables.rs2Ra"],
            VirtualPolynomial::RdWa => &["Tables.rdWa"],
            VirtualPolynomial::RegistersVal => &["Tables.regVal"],
            VirtualPolynomial::RamVal => &["Tables.protectedRamVal"],
            VirtualPolynomial::RamFinal => &["Tables.ramFinal"],
            VirtualPolynomial::RamRa => &["Tables.ramRa"],
            VirtualPolynomial::BytecodeAddressClaim => {
                &["Tables.bytecodeAddressClaim", "EvalContext.bytecodeFolds"]
            }
            VirtualPolynomial::BytecodeRaChunk(_) => &["Tables.bytecodeRaChunk"],
            VirtualPolynomial::RamRaChunk(_) => &["Tables.ramRaChunk"],
            VirtualPolynomial::RamInitialImage => &["Tables.wordBit", "EvalContext.inputRam"],
            VirtualPolynomial::MirrorChunk(_) => &["Tables.mirrorChunk"],
            VirtualPolynomial::MirrorFlip(_) => &["Tables.mirrorFlip"],
            VirtualPolynomial::Rs1HiValue
            | VirtualPolynomial::Rs2HiValue
            | VirtualPolynomial::RdHiPreValue
            | VirtualPolynomial::Exit
            | VirtualPolynomial::Capture
            | VirtualPolynomial::RamAddress
            | VirtualPolynomial::Advice
            | VirtualPolynomial::LinkWeight(_)
            | VirtualPolynomial::LinkCount
            | VirtualPolynomial::LinkTable
            | VirtualPolynomial::Tag
            | VirtualPolynomial::RamPortRa(_)
            | VirtualPolynomial::RamPortWa(_)
            | VirtualPolynomial::StraddleCount(_) => &[],
        },
        PolynomialId::Static(p) => match p {
            StaticPolynomial::BytecodeColumn(_) => &["packedSheet"],
            StaticPolynomial::ImageColumn(_) => &[],
        },
    }
}

/// The `Semantics` function that gives the value of `derived`, relative to
/// `BinaryJoltQed.Protocol`; `None` for a relation outside the base path, whose ids
/// `DerivedId.value` sends to zero.
pub(crate) fn derived_definition(derived: DerivedId) -> Option<&'static str> {
    match derived {
        DerivedId::SpartanOuter(_) => Some("OuterDerived.value"),
        DerivedId::RouterShort(_) => Some("RouterShortDerived.value"),
        DerivedId::RouterCycle(_, _) => Some("RouterCycleDerived.value"),
        DerivedId::RegistersReadChecking(_) | DerivedId::RamReadChecking(_) => {
            Some("ReadCheckingDerived.value")
        }
        DerivedId::RamOutputCheck(_) => Some("OutputCheckDerived.value"),
        DerivedId::RegistersValEvaluation(_) => Some("ValEvaluationDerived.value"),
        DerivedId::RamValEvaluation(_) => Some("RamValEvaluationDerived.value"),
        DerivedId::BytecodeReadAddress(_) => Some("BytecodeAddressDerived.value"),
        DerivedId::BytecodeReadCycle(_) => Some("BytecodeCycleDerived.value"),
        DerivedId::RamRaProduct(_) => Some("RamRaProductDerived.value"),
        DerivedId::BitsReduction(_) => Some("BitsReductionDerived.value"),
        DerivedId::ChunkMirror(_) => Some("ChunkMirrorDerived.value"),
        DerivedId::ImageInitEval(_) | DerivedId::LinkCycleGf(_) | DerivedId::LinkCycleCl(_) => None,
    }
}

/// One batch structure of `ConstraintEquations`.
pub(crate) struct BatchStructure {
    /// The batch name that the verifier reports.
    pub(crate) batch: &'static str,
    /// The Lean structure that holds the entries first associated with the batch.
    pub(crate) structure: &'static str,
    /// The field of `ConstraintEquations` that holds the structure.
    pub(crate) field: &'static str,
    /// The constraint entries associated with the batch. The first batch that lists an entry
    /// identifies the entry's Lean structure.
    pub(crate) entries: &'static [&'static str],
}

/// The batch structures in wire order.
pub(crate) const BATCH_STRUCTURES: [BatchStructure; 7] = [
    BatchStructure {
        batch: "spartan.outer",
        structure: "SpartanOuterEntries",
        field: "spartanOuter",
        entries: &["LaneRowsHold"],
    },
    BatchStructure {
        batch: "router.slots",
        structure: "RouterSlotsEntries",
        field: "routerSlots",
        entries: &["RoutedWitnessMatches"],
    },
    BatchStructure {
        batch: "router.cycles",
        structure: "RouterCyclesEntries",
        field: "routerCycles",
        entries: &[
            "RoutedWitnessMatches",
            "PositionSelected",
            "BytecodeRowSelected",
            "RegisterReads",
            "RegisterWrite",
            "RamAccess",
            "PcSuccessor",
            "ColumnClaimsCorrect",
        ],
    },
    BatchStructure {
        batch: "memory.read",
        structure: "MemoryReadEntries",
        field: "memoryRead",
        entries: &["RegisterReads", "RamAccess", "OutputsAgree"],
    },
    BatchStructure {
        batch: "memory.value",
        structure: "MemoryValueEntries",
        field: "memoryValue",
        entries: &[
            "RegisterReads",
            "RegisterWrite",
            "RamAccess",
            "OutputsAgree",
            "InitialMemory",
        ],
    },
    BatchStructure {
        batch: "memory.bytecode",
        structure: "MemoryBytecodeEntries",
        field: "memoryBytecode",
        entries: &["RegisterReads", "RegisterWrite", "EntryPc", "FinalRowHalts"],
    },
    BatchStructure {
        batch: "reduce.cycles",
        structure: "ReduceCyclesEntries",
        field: "reduceCycles",
        entries: &[
            "ChunksOneHot",
            "RamWordSelected",
            "RamAccess",
            "EntryPc",
            "FinalRowHalts",
        ],
    },
];

/// One constraint entry and its Lean declarations in `Protocol/Constraints.lean`.
pub(crate) struct Entry {
    /// The name of the entry's Lean `Prop`, which also names the entry.
    pub(crate) name: &'static str,
    /// The field that holds the entry, relative to `BinaryJoltQed.Protocol`: a field of the
    /// structure of the first associated batch, or of `ConstraintEquations` for `BitsBoolean`.
    pub(crate) field: &'static str,
    /// The field of `IdealTrace` that holds the entry, if any.
    pub(crate) ideal: Option<&'static str>,
    /// The Lean declaration of a property that follows only in the replay argument, from the
    /// entry together with other entries and the public statement.
    pub(crate) replay: Option<&'static str>,
    /// Theorems about the entry.
    pub(crate) facts: &'static [&'static str],
    /// The related Rust files under `crates/binary-jolt-verifier/src/`.
    pub(crate) rust: &'static [&'static str],
}

/// The sixteen constraint entries, in the order of `Protocol/Constraints.lean`.
pub(crate) const ENTRIES: [Entry; 16] = [
    Entry {
        name: "LaneRowsHold",
        field: "SpartanOuterEntries.laneRows",
        ideal: Some("IdealTrace.rows"),
        replay: None,
        facts: &["laneWitness_placeholders"],
        rust: &[
            "stages/spartan/lane/spartan_outer.rs",
            "claims/spartan_outer.rs",
            "stages/router/slots/lane.rs",
            "claims/router_short_lane.rs",
        ],
    },
    Entry {
        name: "RoutedWitnessMatches",
        field: "RouterSlotsEntries.routedWitness",
        ideal: None,
        replay: None,
        facts: &[],
        rust: &[
            "claims/router_short_lane.rs",
            "claims/router_cycle.rs",
            "stages/router/cycles/verify.rs",
            "public/routes.rs",
        ],
    },
    Entry {
        name: "ChunksOneHot",
        field: "ReduceCyclesEntries.chunksOneHot",
        ideal: Some("IdealTrace.oneHot"),
        replay: None,
        facts: &["chunksOneHot_iff_mirrorResidual"],
        rust: &[
            "claims/chunk_mirror.rs",
            "stages/reduce/cycles/chunk_mirror.rs",
        ],
    },
    Entry {
        name: "PositionSelected",
        field: "RouterCyclesEntries.position",
        ideal: None,
        replay: None,
        facts: &[],
        rust: &["claims/router_cycle.rs", "claims/chunk_mirror.rs"],
    },
    Entry {
        name: "RamWordSelected",
        field: "ReduceCyclesEntries.ramWord",
        ideal: None,
        replay: None,
        facts: &["Tables.ramRa_oneHot", "ramWordSelected_ramIndex"],
        rust: &["claims/chunk_mirror.rs", "claims/ram/ra_product.rs"],
    },
    Entry {
        name: "BytecodeRowSelected",
        field: "RouterCyclesEntries.bytecodeRow",
        ideal: None,
        replay: None,
        facts: &["Tables.bcRa_oneHot", "bytecodeRowSelected_bytecodeIndex"],
        rust: &[
            "claims/bytecode_read.rs",
            "stages/memory/bytecode/verify.rs",
            "public/bytecode.rs",
            "stages/reduce/cycles/bytecode_read_cycle.rs",
        ],
    },
    Entry {
        name: "RegisterReads",
        field: "RouterCyclesEntries.registerReads",
        ideal: None,
        replay: None,
        facts: &["registerReads_iff_oneHot"],
        rust: &[
            "claims/registers_read_checking.rs",
            "claims/val_evaluation.rs",
            "stages/memory/read/registers_read_checking.rs",
            "stages/memory/value/val_evaluation.rs",
        ],
    },
    Entry {
        name: "RegisterWrite",
        field: "RouterCyclesEntries.registerWrite",
        ideal: None,
        replay: None,
        facts: &["Tables.regVal_succ"],
        rust: &[
            "claims/router_cycle.rs",
            "claims/val_evaluation.rs",
            "claims/bytecode_read.rs",
        ],
    },
    Entry {
        name: "RamAccess",
        field: "RouterCyclesEntries.ramAccess",
        ideal: None,
        replay: Some("Rv64i.Window.locate"),
        facts: &[],
        rust: &[
            "claims/ram/read_checking.rs",
            "claims/val_evaluation.rs",
            "claims/ram/ra_product.rs",
        ],
    },
    Entry {
        name: "PcSuccessor",
        field: "RouterCyclesEntries.pcSuccessor",
        ideal: None,
        replay: None,
        facts: &["pcSuccessor_holds"],
        rust: &[
            "claims/bytecode_read.rs",
            "stages/memory/bytecode/verify.rs",
            "stages/reduce/cycles/bytecode_read_cycle.rs",
        ],
    },
    Entry {
        name: "EntryPc",
        field: "MemoryBytecodeEntries.entryPc",
        ideal: Some("IdealTrace.entry"),
        replay: None,
        facts: &[],
        rust: &[
            "claims/bytecode_read.rs",
            "stages/reduce/cycles/bytecode_read_cycle.rs",
        ],
    },
    Entry {
        name: "FinalRowHalts",
        field: "MemoryBytecodeEntries.finalRow",
        ideal: None,
        replay: None,
        facts: &["Tables.PublicRows.pc_finalRow"],
        rust: &[
            "stages/memory/bytecode/verify.rs",
            "claims/bytecode_read.rs",
            "statement.rs",
        ],
    },
    Entry {
        name: "OutputsAgree",
        field: "MemoryReadEntries.outputs",
        ideal: Some("IdealTrace.outputs"),
        replay: None,
        facts: &[],
        rust: &["claims/ram/output_check.rs", "claims/val_evaluation.rs"],
    },
    Entry {
        name: "InitialMemory",
        field: "MemoryValueEntries.initialMemory",
        ideal: None,
        replay: None,
        facts: &["initialMemory_holds"],
        rust: &[
            "claims/val_evaluation.rs",
            "stages/memory/value/verify.rs",
            "public/ram_init.rs",
        ],
    },
    Entry {
        name: "BitsBoolean",
        field: "ConstraintEquations.commitment",
        ideal: None,
        replay: None,
        facts: &[],
        rust: &["commitment.rs", "whir"],
    },
    Entry {
        name: "ColumnClaimsCorrect",
        field: "RouterCyclesEntries.columnClaims",
        ideal: None,
        replay: None,
        facts: &[],
        rust: &[
            "claims/bits_reduction.rs",
            "stages/reduce/cycles/bits_reduction.rs",
            "stages/reduce/cycles/mod.rs",
            "verifier.rs",
            "whir/bridge.rs",
        ],
    },
];
