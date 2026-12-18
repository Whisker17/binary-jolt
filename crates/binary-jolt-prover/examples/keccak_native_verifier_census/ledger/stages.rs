use super::ledger_runtime::{Routine, RuntimeRows};
use super::{sha256, Count, Histogram, Opcode, Opcodes, PHASES};
use binary_jolt_isa::INSTRUCTION_BYTES;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fs,
    path::Path,
};

const EXPECTED_STAGES: [&str; 17] = [
    "verification setup",
    "family setup",
    "spartan.outer",
    "router.slots",
    "router.cycles",
    "memory.read",
    "memory.image",
    "memory.value",
    "memory.bytecode",
    "reduce.cycles",
    "open.columns",
    "wire read",
    "hash and grind",
    "WHIR opening",
    "auxiliary opening and finish",
    "BitZ schedule",
    "integer proof binding",
];

const PLANNING_STAGES: [&str; 3] = [
    "BitZ plan setup",
    "BitZ frontier construction",
    "BitZ scoring",
];

#[derive(Clone, Copy)]
struct Frame {
    return_pc: u64,
    caller_stage: Option<usize>,
}

#[derive(Clone, Copy)]
pub(super) struct Site {
    index: usize,
    direct: bool,
}

#[derive(Clone, Copy)]
enum Cost {
    BitzSchedule,
    DecodeAndAdmission,
    MainWhir,
    RouterAndGrowth,
    Other,
}

impl Cost {
    const NAMES: [&str; 5] = [
        "BitZ schedule build and scoring",
        "wire decode and remaining admission",
        "main WHIR opening",
        "router and growth columns",
        "everything else",
    ];

    fn at_stage(stage: &str) -> Self {
        match stage {
            "BitZ schedule" => Self::BitzSchedule,
            "integer proof binding" | "wire read" => Self::DecodeAndAdmission,
            "WHIR opening" => Self::MainWhir,
            "router.slots" | "router.cycles" | "open.columns" => Self::RouterAndGrowth,
            _ => Self::Other,
        }
    }

    fn in_phase(self, phase: usize) -> Self {
        match (phase, self) {
            (_, Self::BitzSchedule) => self,
            (1, _) => Self::DecodeAndAdmission,
            (2, _) => self,
            _ => Self::Other,
        }
    }
}

/// Propagates a stage label from a caller to unlabelled instructions in its callees.
/// The site file contains uncompressed RV64 instruction addresses and stage names.
pub(super) struct Stages {
    pub(super) map_sha256: String,
    sites: BTreeMap<u64, Site>,
    names: Vec<String>,
    costs: Vec<Cost>,
    histograms: Vec<[Histogram; PHASES.len()]>,
    runtime: Vec<[RuntimeRows; PHASES.len()]>,
    partition: [[Count; PHASES.len()]; Cost::NAMES.len()],
    frames: Vec<Frame>,
    current: Option<usize>,
    wire: Option<usize>,
    compute: Option<usize>,
    planning: bool,
}

impl Stages {
    pub(super) fn read(path: &Path, elf_digest: &str) -> Result<Self, Box<dyn Error>> {
        Self::parse(&fs::read_to_string(path)?, elf_digest)
    }

    pub(super) fn read_planning(
        path: &Path,
        elf_digest: &str,
    ) -> Result<Option<Self>, Box<dyn Error>> {
        Self::parse_planning(&fs::read_to_string(path)?, elf_digest)
    }

    fn parse_planning(contents: &str, elf_digest: &str) -> Result<Option<Self>, Box<dyn Error>> {
        let present = contents.lines().any(|line| {
            line.rsplit('\t')
                .next()
                .is_some_and(|stage| PLANNING_STAGES.contains(&stage))
        });
        if present {
            Self::parse_scope(contents, elf_digest, true).map(Some)
        } else {
            Self::parse(contents, elf_digest).map(|_| None)
        }
    }

    fn parse(contents: &str, elf_digest: &str) -> Result<Self, Box<dyn Error>> {
        Self::parse_scope(contents, elf_digest, false)
    }

    fn parse_scope(
        contents: &str,
        elf_digest: &str,
        planning: bool,
    ) -> Result<Self, Box<dyn Error>> {
        let expected = if planning {
            PLANNING_STAGES.as_slice()
        } else {
            EXPECTED_STAGES.as_slice()
        };
        let (header, body) = contents.split_once('\n').unwrap_or((contents, ""));
        let mut fields = header.split('\t');
        let tag = fields.next();
        let map_elf = if tag == Some("# sha256") {
            fields.next().unwrap_or("<missing>")
        } else {
            "<missing>"
        };
        if tag != Some("# sha256") || map_elf != elf_digest {
            return Err(format!(
                "site map ELF SHA-256 {map_elf}; executed ELF SHA-256 {elf_digest}"
            )
            .into());
        }
        let map_digest = fields.next().unwrap_or("<missing>");
        let actual_digest = sha256(body.as_bytes());
        if map_digest != actual_digest || fields.next().is_some() {
            return Err(
                format!("site map SHA-256 {map_digest}; actual SHA-256 {actual_digest}").into(),
            );
        }
        let mut sites = BTreeMap::new();
        let mut names = vec![String::from("unattributed")];
        let mut absent = BTreeSet::new();
        for line in body.lines() {
            if let Some(stage) = line.strip_prefix("# absent\t") {
                if !EXPECTED_STAGES.contains(&stage) && !PLANNING_STAGES.contains(&stage) {
                    return Err(format!("invalid absent stage {stage}").into());
                }
                if PLANNING_STAGES.contains(&stage) != planning {
                    continue;
                }
                if !absent.insert(stage) {
                    return Err(format!("invalid absent stage {stage}").into());
                }
                continue;
            }
            let (pc, rest) = line
                .split_once('\t')
                .ok_or("stage site requires PC and label")?;
            let (priority, stage) = rest
                .split_once('\t')
                .ok_or("stage site requires priority and name")?;
            let direct = match priority {
                "direct" => true,
                "fallback" => false,
                _ => return Err(format!("unknown stage priority {priority}").into()),
            };
            if !EXPECTED_STAGES.contains(&stage) && !PLANNING_STAGES.contains(&stage) {
                return Err(format!("unknown stage label {stage}").into());
            }
            if PLANNING_STAGES.contains(&stage) != planning {
                continue;
            }
            let pc = u64::from_str_radix(pc.trim_start_matches("0x"), 16)?;
            let index = names
                .iter()
                .position(|name| name == stage)
                .unwrap_or_else(|| {
                    names.push(stage.to_owned());
                    names.len() - 1
                });
            if sites.insert(pc, Site { index, direct }).is_some() {
                return Err(format!("duplicate stage site {pc:#x}").into());
            }
        }
        for &stage in expected {
            let present = names.iter().any(|name| name == stage);
            if present && absent.contains(stage) {
                return Err(format!("stage {stage} is both present and explicitly absent").into());
            }
            if !present {
                if !absent.contains(stage) {
                    return Err(format!("missing stage label {stage}").into());
                }
                names.push(format!("explicitly absent: {stage}"));
            }
        }
        Ok(Self {
            map_sha256: actual_digest,
            sites,
            histograms: (0..names.len()).map(|_| Default::default()).collect(),
            runtime: (0..names.len()).map(|_| Default::default()).collect(),
            costs: names.iter().map(|name| Cost::at_stage(name)).collect(),
            partition: Default::default(),
            wire: names.iter().position(|name| name == "wire read"),
            compute: names.iter().position(|name| name == "hash and grind"),
            names,
            frames: Vec::new(),
            current: None,
            planning,
        })
    }

    pub(super) fn site(&self, pc: u64) -> Option<Site> {
        self.sites.get(&pc).copied()
    }

    pub(super) fn observe(
        &mut self,
        pc: u64,
        origin: bool,
        call: bool,
        site: Option<Site>,
        phase: usize,
        opcode: Opcode,
    ) {
        if origin {
            if self
                .frames
                .last()
                .is_some_and(|frame| frame.return_pc == pc)
            {
                let _ = self.frames.pop();
            }
            let caller = self.frames.last().and_then(|frame| frame.caller_stage);
            self.current = match site {
                Some(site)
                    if site.direct || (caller == self.wire && Some(site.index) == self.compute) =>
                {
                    Some(site.index)
                }
                Some(site) => caller.or(Some(site.index)),
                None => caller,
            };
            if call {
                self.frames.push(Frame {
                    return_pc: pc + INSTRUCTION_BYTES,
                    caller_stage: self.current,
                });
            }
        }
        let index = self.current.unwrap_or(0);
        let cost = self.costs[index].in_phase(phase);
        self.partition[cost as usize][phase].observe(origin);
        self.histograms[index][phase].observe(opcode, origin);
    }

    pub(super) fn observe_routine(&mut self, phase: usize, routine: Routine) {
        self.runtime[self.current.unwrap_or(0)][phase].observe(routine);
    }

    pub(super) fn runtime_rows(&self) -> BTreeMap<&str, Value> {
        self.names
            .iter()
            .zip(&self.runtime)
            .filter_map(|(name, counts)| {
                let phases: BTreeMap<_, _> = PHASES
                    .into_iter()
                    .zip(
                        counts
                            .iter()
                            .map(|rows| rows.rows().collect::<BTreeMap<_, _>>()),
                    )
                    .filter(|(_, rows)| !rows.is_empty())
                    .collect();
                (!phases.is_empty()).then(|| (name.as_str(), json!(phases)))
            })
            .collect()
    }

    pub(super) fn reconcile(&self, phases: [Count; PHASES.len()]) -> bool {
        phases.into_iter().enumerate().all(|(phase, expected)| {
            let mut by_cost = Count::default();
            for counts in &self.partition {
                by_cost.add(counts[phase]);
            }
            let mut by_stage = Count::default();
            for histograms in &self.histograms {
                by_stage.add(histograms[phase].total());
            }
            by_cost == expected && by_stage == expected
        })
    }

    pub(super) fn verifier_stages(&self) -> BTreeMap<String, Value> {
        self.names
            .iter()
            .cloned()
            .zip(self.histograms.iter().map(|histograms| {
                if self.planning {
                    let mut total = Count::default();
                    for histogram in histograms {
                        total.add(histogram.total());
                    }
                    total.json()
                } else {
                    histograms[2].total().json()
                }
            }))
            .collect()
    }

    pub(super) fn opcodes(&self, opcodes: &Opcodes) -> BTreeMap<&str, Value> {
        self.names
            .iter()
            .zip(&self.histograms)
            .map(|(name, histograms)| {
                let phases: BTreeMap<_, _> = PHASES
                    .into_iter()
                    .zip(histograms.iter().map(|histogram| histogram.json(opcodes)))
                    .collect();
                (name.as_str(), json!(phases))
            })
            .collect()
    }

    pub(super) fn partition(&self) -> BTreeMap<String, Value> {
        let mut partition: BTreeMap<String, Value> = Cost::NAMES
            .into_iter()
            .map(str::to_owned)
            .zip(self.partition.iter().map(|&counts| {
                let mut total = Count::default();
                let by_phase = PHASES
                    .into_iter()
                    .zip(counts.map(|count| {
                        total.add(count);
                        count.json()
                    }))
                    .collect::<BTreeMap<_, _>>();
                json!({"total": total.json(), "phases": by_phase})
            }))
            .collect();
        for name in &self.names {
            if name.starts_with("explicitly absent: ") {
                let phases = PHASES
                    .into_iter()
                    .map(|phase| (phase, Count::default().json()))
                    .collect::<BTreeMap<_, _>>();
                let _ = partition.insert(
                    name.clone(),
                    json!({"total": Count::default().json(), "phases": phases, "absent": true}),
                );
            }
        }
        partition
    }
}

#[cfg(test)]
mod tests {
    use super::{sha256, Cost, Count, Opcodes, Stages, EXPECTED_STAGES, PHASES, PLANNING_STAGES};
    use crate::ledger::Operation;
    use jolt_riscv::{SourceInlineKey, SourceInstructionKind as Kind};
    use serde_json::json;
    use std::error::Error;

    fn parse(body: &str) -> Result<Stages, Box<dyn Error>> {
        Stages::parse(
            &format!("# sha256\telf\t{}\n{body}", sha256(body.as_bytes())),
            "elf",
        )
    }

    #[test]
    fn rejects_wrong_digests() {
        let body = "";
        let map = format!("# sha256\tother\t{}\n{body}", sha256(body.as_bytes()));
        let error = Stages::parse(&map, "elf").err().unwrap().to_string();
        assert!(error.contains("other") && error.contains("elf"));
        let error = Stages::parse("", "elf").err().unwrap().to_string();
        assert!(error.contains("<missing>") && error.contains("elf"));
        let error = Stages::parse("# sha256\telf\twrong\nbody", "elf")
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("site map SHA-256 wrong"));
    }

    // keep: (c) hash callees of a reader must not inflate the decode comparison
    #[test]
    fn wire_attribution_counts_only_verify_phase_reads() -> Result<(), Box<dyn Error>> {
        let mut map = String::from("100\tdirect\twire read\n200\tfallback\thash and grind\n");
        for stage in EXPECTED_STAGES {
            if !matches!(stage, "wire read" | "hash and grind") {
                map.push_str(&format!("# absent\t{stage}\n"));
            }
        }
        let mut stages = parse(&map)?;
        let opcode = Opcodes::new().opcode(Kind::ADDI, Operation::Other);
        for (pc, phase, call) in [(0x100, 1, false), (0x100, 2, true), (0x200, 2, false)] {
            stages.observe(pc, true, call, stages.site(pc), phase, opcode);
        }
        let counts = stages.verifier_stages();
        assert_eq!(counts["wire read"]["rows"], 1);
        assert_eq!(counts["hash and grind"]["rows"], 1);
        assert_eq!(
            stages.partition[Cost::DecodeAndAdmission as usize][2].rows,
            1
        );
        Ok(())
    }

    #[test]
    fn rejects_missing_and_contradictory_labels() {
        let mut map = String::new();
        for stage in EXPECTED_STAGES {
            map.push_str(&format!("# absent\t{stage}\n"));
        }
        let partition = parse(&map).unwrap().partition();
        let absent = &partition["explicitly absent: BitZ schedule"];
        assert_eq!(absent["absent"], true);
        assert_eq!(absent["total"], Count::default().json());
        for phase in PHASES {
            assert_eq!(absent["phases"][phase], Count::default().json());
        }
        assert!(partition
            .values()
            .all(|entry| entry["total"]["rows"].is_number()));
        assert!(parse(&map.replace("# absent\tBitZ schedule\n", ""))
            .err()
            .unwrap()
            .to_string()
            .contains("missing stage label BitZ schedule"));
        map.push_str("100\tdirect\tBitZ schedule\n");
        assert!(parse(&map)
            .err()
            .unwrap()
            .to_string()
            .contains("both present and explicitly absent"));
    }

    #[test]
    fn planning_scope_counts_all_phases_and_keeps_the_verifier_scope_separate(
    ) -> Result<(), Box<dyn Error>> {
        let mut body = String::from("100\tdirect\tBitZ scoring\n100\tdirect\tBitZ schedule\n");
        for stage in EXPECTED_STAGES.into_iter().chain(PLANNING_STAGES) {
            if stage != "BitZ scoring" && stage != "BitZ schedule" {
                body.push_str(&format!("# absent\t{stage}\n"));
            }
        }
        let contents = format!("# sha256\telf\t{}\n{body}", sha256(body.as_bytes()));
        let mut planning = Stages::parse_scope(&contents, "elf", true)?;
        let mut verifier = Stages::parse(&contents, "elf")?;
        let opcodes = Opcodes::new();
        let opcode = opcodes.opcode(Kind::ADDI, Operation::Other);
        for (pc, origin, call, phase) in [
            (0x100, true, true, 1),
            (0x300, true, false, 1),
            (0x301, false, false, 1),
            (0x104, true, false, 1),
            (0x300, true, false, 2),
        ] {
            planning.observe(pc, origin, call, planning.site(pc), phase, opcode);
            verifier.observe(pc, origin, call, verifier.site(pc), phase, opcode);
        }
        let planning_counts = planning.verifier_stages();
        assert_eq!(planning_counts["BitZ scoring"]["rows"], 3);
        assert_eq!(planning_counts["unattributed"]["rows"], 2);
        let verifier_counts = verifier.verifier_stages();
        assert_eq!(verifier_counts["BitZ schedule"]["rows"], 0);
        assert_eq!(verifier_counts["unattributed"]["rows"], 1);
        let totals = [
            Count::default(),
            Count {
                instructions: 3,
                rows: 4,
            },
            Count {
                instructions: 1,
                rows: 1,
            },
            Count::default(),
        ];
        assert!(planning.reconcile(totals));
        assert!(verifier.reconcile(totals));
        Ok(())
    }

    #[test]
    fn accepts_old_maps_and_rejects_incomplete_planning_labels() {
        let mut body = EXPECTED_STAGES
            .iter()
            .map(|stage| format!("# absent\t{stage}\n"))
            .collect::<String>();
        let contents = format!("# sha256\telf\t{}\n{body}", sha256(body.as_bytes()));
        assert!(Stages::parse_planning(&contents, "elf").unwrap().is_none());
        body.push_str("100\tdirect\tBitZ scoring\n");
        let contents = format!("# sha256\telf\t{}\n{body}", sha256(body.as_bytes()));
        assert!(Stages::parse_planning(&contents, "elf")
            .err()
            .unwrap()
            .to_string()
            .contains("missing stage label BitZ plan setup"));
    }

    #[test]
    fn attributes_shared_callees_and_expanded_rows_to_the_current_stage(
    ) -> Result<(), Box<dyn Error>> {
        let mut map = String::from("100\tdirect\tBitZ schedule\n200\tdirect\tWHIR opening\n");
        for stage in EXPECTED_STAGES {
            if stage != "BitZ schedule" && stage != "WHIR opening" {
                map.push_str(&format!("# absent\t{stage}\n"));
            }
        }
        let mut stages = parse(&map)?;
        let opcodes = Opcodes::new();
        let jump = opcodes.opcode(Kind::JAL, Operation::Other);
        let mulhu = opcodes.opcode(Kind::MULHU, Operation::WordMultiply);
        let inline = SourceInlineKey {
            opcode: 0x0b,
            funct3: 1,
            funct7: 0x60,
        };
        let fmacc = opcodes.opcode(Kind::Inline, Operation::decode(Kind::Inline, Some(inline)));
        for (pc, origin, call, phase, opcode) in [
            (0x100, true, true, 1, jump),
            (0x300, true, false, 1, fmacc),
            (0x301, false, false, 1, fmacc),
            (0x104, true, false, 1, mulhu),
            (0x200, true, true, 2, jump),
            (0x300, true, false, 2, fmacc),
            (0x301, false, false, 2, fmacc),
            (0x204, true, false, 2, mulhu),
        ] {
            stages.observe(pc, origin, call, stages.site(pc), phase, opcode);
        }
        let breakdown = stages.opcodes(&opcodes);
        let fused = Count {
            instructions: 1,
            rows: 2,
        }
        .json();
        let single = Count {
            instructions: 1,
            rows: 1,
        }
        .json();
        assert_eq!(breakdown["BitZ schedule"]["decode"]["fmacc128"], fused);
        assert_eq!(breakdown["WHIR opening"]["verify"]["fmacc128"], fused);
        assert_eq!(breakdown["WHIR opening"]["verify"]["jal"], single);
        assert_eq!(breakdown["unattributed"]["verify"]["mulhu"], single);
        assert_eq!(breakdown["BitZ schedule"]["verify"], json!({}));
        let attributed = Count {
            instructions: 2,
            rows: 3,
        };
        let remaining = Count {
            instructions: 1,
            rows: 1,
        };
        assert_eq!(stages.partition[Cost::BitzSchedule as usize][1], attributed);
        assert_eq!(stages.partition[Cost::MainWhir as usize][2], attributed);
        assert_eq!(
            stages.partition[Cost::DecodeAndAdmission as usize][1],
            remaining
        );
        assert_eq!(stages.partition[Cost::Other as usize][2], remaining);
        let phase_total = Count {
            instructions: 3,
            rows: 4,
        };
        assert!(stages.reconcile([Count::default(), phase_total, phase_total, Count::default()]));
        let instruction_mismatch = Count {
            instructions: 4,
            rows: 4,
        };
        assert!(!stages.reconcile([
            Count::default(),
            instruction_mismatch,
            phase_total,
            Count::default()
        ]));
        let shifted_out = Count {
            instructions: 2,
            rows: 3,
        };
        let shifted_in = Count {
            instructions: 1,
            rows: 1,
        };
        assert!(!stages.reconcile([shifted_in, shifted_out, phase_total, Count::default()]));
        Ok(())
    }
}
