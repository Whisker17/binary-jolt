//! Physical substitutions for the T26, RAM25 schedule. Only the lowered
//! operators appear here. Hooks and fused interpreter spans have no extra ID.

use super::{Budget, Dependencies, Error, Front, HashSet, Id, Kind, Role};

pub(crate) const GF_READ_SLICE_MAX: u16 = 8;
pub(crate) const GF_VALUE_SLICE_MAX: u16 = 5;
pub(crate) const GF_READ_HISTORICAL_SLOTS: u16 = 67;
pub(crate) const GF_VALUE_HISTORICAL_SLOTS: u16 = 53;

pub(crate) fn gf_read_slots(slices: u16) -> Option<u16> {
    (1..=GF_READ_SLICE_MAX)
        .contains(&slices)
        .then(|| 69 + slices)
}

pub(crate) fn gf_value_slots(slices: u16) -> Option<u16> {
    (1..=GF_VALUE_SLICE_MAX)
        .contains(&slices)
        .then(|| 52 + slices)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Binary {
    ClOnly,
    Gf { replaced_static: [bool; 2] },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Keccak {
    Standalone,
    Shared,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Joint {
    pub role: Role,
    pub read: u16,
    pub value: u16,
    pub slices: u16,
    pub extra_sheets: u16,
    pub binary: Option<Binary>,
    pub m: bool,
    pub x: bool,
    pub k: Option<Keccak>,
    pub ports: bool,
}

impl Id {
    /// Reserve names across all routes, including absent and fused operations.
    /// The ordered projection then checks the selected occurrences exactly.
    pub(super) fn check_kind(self, kind: &Kind) -> Result<(), Error> {
        let valid = match self.op {
            name if name == Self::WEIGHTS_CLEAR.op => {
                self == Self::WEIGHTS_CLEAR && matches!(kind, Kind::Memset)
            }
            "binary.bytecode_bind"
            | "binary.bytecode_terminal"
            | "binary.close"
            | "binary.finish"
            | "binary.last_bind"
            | "binary.produce"
            | "binary.producer0"
            | "binary.replay"
            | "binary.scan"
            | "binary.scatter"
            | "binary.setup"
            | "binary.setup0"
            | "binary.setup1"
            | "binary.terminal"
            | "binary.validate"
            | "bytecode.coefficients"
            | "bytecode.driver"
            | "bytecode.equality"
            | "bytecode.project"
            | "bytecode.scatter"
            | "bytecode.terminal"
            | "cycles.configure"
            | "cycles.endpoint"
            | "cycles.finish"
            | "cycles.prepare"
            | "cycles.produce"
            | "cycles.terminal"
            | "gf.claims"
            | "gf.finish"
            | "gf.point"
            | "gf.prepare"
            | "gf.read_copy"
            | "gf.static"
            | "gf.value"
            | "gf.value_copy"
            | "k.draws"
            | "k.driver"
            | "k.endpoint"
            | "k.head"
            | "k.shares"
            | "k.tail"
            | "m.endpoint"
            | "m.packet"
            | "output.point"
            | "output.terminal"
            | "output.words"
            | "ports.close"
            | "ports.driver"
            | "ports.layout"
            | "ports.projection"
            | "ports.reduce"
            | "ports.send"
            | "ram.blocks"
            | "ram.checkpoints"
            | "ram.compare"
            | "ram.deltas"
            | "ram.driver"
            | "ram.histogram"
            | "ram.pack"
            | "ram.scan"
            | "ram.scatter"
            | "ram.virtual"
            | "register.claims"
            | "register.finish"
            | "register.point"
            | "register.prepare"
            | "register.read_copy"
            | "register.sources"
            | "register.value"
            | "register.value_copy"
            | "replay.active"
            | "sheet.growth"
            | "value.driver"
            | "value.suffix"
            | "x.registration" => matches!(kind, Kind::JointKernel),
            _ => !matches!(kind, Kind::JointKernel),
        };
        if !valid {
            return Err(Error::Operation(self));
        }
        Ok(())
    }
}

impl Joint {
    pub(super) fn validate(self) -> Result<(), Error> {
        if gf_read_slots(self.read).is_none()
            || gf_value_slots(self.value).is_none()
            || self.slices > 7
            || (self.x && !self.ports)
            || (self.k == Some(Keccak::Shared) && !(self.m || self.x))
        {
            return Err(Error::Shape);
        }
        Ok(())
    }

    /// One legal topological ordering. The enclosing submission supplies
    /// stream/graph edges and any independent work between these IDs.
    pub fn jobs(self) -> Result<Vec<Id>, Error> {
        self.validate()?;
        let mut jobs = Vec::new();
        let mut add = |op, count| jobs.extend((0..count).map(|i| Id::new(op, i)));
        let binary = self.binary.is_some();
        let mixed = self.m || self.x;
        let gf = matches!(self.binary, Some(Binary::Gf { .. }));
        if binary {
            add("binary.scan", 3);
            add("binary.replay", 1);
            add("binary.validate", 2);
            add("binary.scatter", 1);
        } else {
            add("replay.active", 1);
        }
        // These are existing K launches. Only X registration adds a grid.
        if self.x && self.k != Some(Keccak::Shared) {
            add("x.registration", 1);
        }
        if let Some(k) = self.k {
            add("k.head", 1);
            jobs.push(Id::new("k.tail", 6));
            if self.x && k == Keccak::Shared {
                jobs.push(Id::new("x.registration", 0));
            }
            jobs.push(Id::new("k.tail", 7));
        }
        let mut add = |op, count| jobs.extend((0..count).map(|i| Id::new(op, i)));
        add("cycles.prepare", 1);
        if binary {
            add("binary.setup0", 1);
            add("binary.producer0", 1);
            add("binary.setup1", 1);
        }
        add("cycles.configure", 1);
        for round in 0..26 {
            jobs.push(Id::new("cycles.produce", round));
            if binary {
                if round != 0 {
                    jobs.push(Id::new("binary.produce", round));
                }
                if !mixed {
                    jobs.push(Id::new("binary.finish", round));
                }
            }
            jobs.push(Id::new("cycles.finish", round));
        }
        let mut add = |op, count| jobs.extend((0..count).map(|i| Id::new(op, i)));
        if binary {
            add("binary.last_bind", 1);
            add("binary.terminal", 1);
        }
        add("cycles.endpoint", 3);
        add("cycles.terminal", self.slices);
        add("ram.pack", 1);
        if self.ports {
            add("ram.compare", 1);
            add("ram.virtual", 1);
        }
        add("register.sources", 3);
        add(if gf { "gf.prepare" } else { "register.prepare" }, 2);
        let mut digit = 0;
        for phase in 0..3 {
            for _ in 0..if phase == 0 { 2 } else { 1 } {
                for op in ["ram.histogram", "ram.scan", "ram.scatter"] {
                    jobs.push(Id::new(op, digit));
                }
                digit += 1;
            }
            for op in ["ram.blocks", "ram.deltas", "ram.checkpoints", "ram.driver"] {
                jobs.push(Id::new(op, phase));
            }
        }
        let mut add = |op, count| jobs.extend((0..count).map(|i| Id::new(op, i)));
        add(if gf { "gf.point" } else { "register.point" }, 1);
        add(if gf { "gf.claims" } else { "register.claims" }, 1);
        add(if gf { "gf.finish" } else { "register.finish" }, 1);
        add(
            if gf {
                "gf.read_copy"
            } else {
                "register.read_copy"
            },
            self.read - 1,
        );
        if !self.role.has_output() {
            for op in ["output.point", "output.words", "output.terminal"] {
                add(op, 1);
            }
        }
        add("value.suffix", 1);
        add("value.driver", 1);
        add(if gf { "gf.value" } else { "register.value" }, 1);
        add(
            if gf {
                "gf.value_copy"
            } else {
                "register.value_copy"
            },
            self.value - 1,
        );
        if let Some(Binary::Gf { replaced_static }) = self.binary {
            for (replaced, op) in replaced_static
                .into_iter()
                .zip(["bytecode.coefficients", "bytecode.project"])
            {
                if !replaced {
                    add(op, 1);
                }
            }
            add("gf.static", 2);
        } else {
            add("bytecode.coefficients", 1);
            add("bytecode.project", 1);
        }
        if self.k.is_some() {
            add("k.shares", 1);
            add("k.draws", 1);
        }
        if binary {
            add("binary.setup", 1);
        }
        if self.m {
            add("m.packet", 1);
        }
        if self.ports {
            add("ports.layout", 1);
            add("ports.projection", 1);
        }
        add("bytecode.equality", 1);
        add("bytecode.scatter", 1);
        add(self.bytecode_driver(), 1);
        if binary {
            add("binary.bytecode_bind", 1);
            add("binary.bytecode_terminal", 1);
        }
        if self.m {
            add("m.endpoint", 1);
        }
        if self.k.is_some() {
            add("k.endpoint", 1);
        }
        add("bytecode.terminal", 2);
        if self.ports {
            add("ports.reduce", 1);
            add("ports.send", 1);
            add("ports.close", 2);
        }
        if binary {
            add("binary.close", 2);
        }
        add(
            "sheet.growth",
            self.extra_sheets.checked_mul(5).ok_or(Error::Shape)?,
        );
        Ok(jobs)
    }

    /// Compare the projected sequence of joint physical producers. A fused
    /// callback cannot claim an independent completion or a second finish.
    pub fn verify(self, ordered: &[Id]) -> Result<(), Error> {
        if self.jobs()? != ordered {
            return Err(Error::Mismatch);
        }
        Ok(())
    }

    pub(super) fn check_edges(self, jobs: &[Id], deps: &Dependencies) -> Result<(), Error> {
        let chain = |start: Id, ops: &[&str]| {
            jobs.iter()
                .copied()
                .filter(|job| ops.contains(&job.op))
                .try_fold(start, |prior, job| {
                    deps.require(prior, job)?;
                    Ok::<_, Error>(job)
                })
        };
        let configure = Id::new("cycles.configure", 0);
        let replay = if self.binary.is_some() {
            let replay = Id::new("binary.replay", 0);
            for i in 0..3 {
                deps.require(Id::new("binary.scan", i), replay)?;
            }
            chain(replay, &["binary.validate", "binary.scatter"])?
        } else {
            Id::new("replay.active", 0)
        };
        let attached = chain(replay, &["k.head", "k.tail", "x.registration"])?;
        deps.require(attached, configure)?;
        deps.require(Id::new("cycles.prepare", 0), configure)?;
        if self.binary.is_some() {
            let setup = Id::new("binary.setup0", 0);
            let producer = Id::new("binary.producer0", 0);
            let claims = Id::new("binary.setup1", 0);
            deps.require(replay, setup)?;
            deps.require(setup, producer)?;
            deps.require(producer, claims)?;
            deps.require(claims, configure)?;
        }
        let mut draw = configure;
        for round in 0..26 {
            let native = Id::new("cycles.produce", round);
            let finish = Id::new("cycles.finish", round);
            deps.require(draw, native)?;
            deps.require(native, finish)?;
            if self.binary.is_some() {
                let partial = if round == 0 {
                    Id::new("binary.setup1", 0)
                } else {
                    Id::new("binary.produce", round)
                };
                if round > 0 {
                    deps.require(draw, partial)?;
                }
                if self.m || self.x {
                    deps.require(partial, finish)?;
                } else {
                    let side = Id::new("binary.finish", round);
                    deps.require(partial, side)?;
                    deps.require(side, finish)?;
                }
            }
            draw = finish;
        }
        let terminal = chain(draw, &["binary.last_bind", "binary.terminal"])?;
        deps.require(terminal, Id::new("ram.pack", 0))?;
        for &job in jobs.iter().filter(|id| {
            id.op.starts_with("cycles.endpoint")
                || id.op == "cycles.terminal"
                || id.op.starts_with("ram.")
        }) {
            deps.require(draw, job)?;
            draw = job;
        }
        let registers = if matches!(self.binary, Some(Binary::Gf { .. })) {
            "gf.prepare"
        } else {
            "register.prepare"
        };
        let first = Id::new("ram.driver", 0);
        for i in 0..3 {
            let source = Id::new("register.sources", i);
            deps.require(
                Id::new(
                    if self.ports {
                        "ram.virtual"
                    } else {
                        "ram.pack"
                    },
                    0,
                ),
                source,
            )?;
            for j in 0..2 {
                let prepared = Id::new(registers, j);
                deps.require(source, prepared)?;
                deps.require(prepared, first)?;
            }
        }
        let suffix = Id::new("value.suffix", 0);
        let value = Id::new("value.driver", 0);
        let register_end = chain(
            draw,
            &[
                "register.point",
                "register.claims",
                "register.finish",
                "register.read_copy",
                "gf.point",
                "gf.claims",
                "gf.finish",
                "gf.read_copy",
            ],
        )?;
        let output_end = chain(draw, &["output.point", "output.words", "output.terminal"])?;
        deps.require(register_end, suffix)?;
        deps.require(output_end, suffix)?;
        deps.require(suffix, value)?;
        let values = chain(
            value,
            &[
                "register.value",
                "register.value_copy",
                "gf.value",
                "gf.value_copy",
            ],
        )?;
        let driver = Id::new(self.bytecode_driver(), 0);
        let scatter = Id::new("bytecode.scatter", 0);
        // Bytecode reuses Inc and sources after the final Value copy. Equality
        // also consumes r_5. Scatter reads equality and XORs into cleared weights.
        for input in [Id::new("bytecode.equality", 0), Id::WEIGHTS_CLEAR] {
            deps.require(values, input)?;
            deps.require(input, scatter)?;
        }
        deps.require(scatter, driver)?;
        let static_end = chain(
            values,
            &["bytecode.coefficients", "bytecode.project", "gf.static"],
        )?;
        let _ = chain(
            static_end,
            &[
                "k.shares",
                "k.draws",
                "binary.setup",
                "m.packet",
                "ports.layout",
                "ports.projection",
            ],
        )?;
        let _ = chain(
            driver,
            &["binary.bytecode_bind", "binary.bytecode_terminal"],
        )?;
        let sent = chain(driver, &["ports.reduce", "ports.send"])?;
        let closed = chain(sent, &["ports.close", "binary.close"])?;
        let _ = chain(closed, &["sheet.growth"])?;
        for &job in jobs {
            match job.op {
                "k.shares"
                | "k.draws"
                | "m.packet"
                | "binary.setup"
                | "ports.layout"
                | "ports.projection"
                | "bytecode.coefficients"
                | "bytecode.project"
                | "gf.static" => deps.require(job, driver)?,
                "bytecode.terminal" | "binary.bytecode_terminal" | "m.endpoint" | "k.endpoint" => {
                    deps.require(driver, job)?;
                    if self.ports || self.binary.is_some() {
                        deps.require(
                            job,
                            Id::new(
                                if self.ports {
                                    "ports.close"
                                } else {
                                    "binary.close"
                                },
                                0,
                            ),
                        )?;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// One-sheet K/X/M envelope of the shared Keccak schedule. Other schedules
    /// require their own physical list.
    pub fn cap(self, layers: u8) -> Result<usize, Error> {
        self.validate()?;
        if !(self.k == Some(Keccak::Shared) && self.x && self.m && self.ports)
            || self.binary.is_some()
            || self.extra_sheets != 0
        {
            return Err(Error::Shape);
        }
        let budget = Budget::advised(self.role, Front::Shared { layers, lone: 0 })?;
        let image = 64 * usize::from(self.role.has_input());
        let output = 3 * usize::from(!self.role.has_output());
        let native = usize::from(57 + self.slices + 7 + self.read + self.value + 6) + output;
        Ok(budget.kernels - 101 - (110 - 20) - 4 * 64 + native - image - (8 - 3))
    }

    /// U/V/W have 126 fused Reduce jobs within the 128 reserved slots.
    pub fn fused_budget(self, layers: u8) -> Result<Budget, Error> {
        let kernels = self.cap(layers)? - (128 - 126);
        let budget = Budget::advised(self.role, Front::Shared { layers, lone: 0 })?;
        Ok(Budget { kernels, ..budget })
    }

    /// Legacy unfused reservation only. Displacements reference the original
    /// register and static lists, never a nominal pool or a RAM operator.
    pub fn legacy_extra(self, displaced: &[Id]) -> Result<usize, Error> {
        self.validate()?;
        let Some(binary) = self.binary else {
            return Err(Error::Shape);
        };
        let gf = matches!(binary, Binary::Gf { .. });
        let mut seen = HashSet::new();
        for &id in displaced {
            let count = match id.op {
                "read" if gf => GF_READ_HISTORICAL_SLOTS,
                "value" if gf => GF_VALUE_HISTORICAL_SLOTS,
                "static" if gf => 2,
                _ => return Err(Error::Operation(id)),
            };
            if id.occurrence >= count || !seen.insert(id) {
                return Err(Error::Operation(id));
            }
        }
        let link = if self.m || self.x { 30 } else { 56 };
        let registers = if gf {
            usize::from(
                gf_read_slots(self.read).ok_or(Error::Shape)?
                    + gf_value_slots(self.value).ok_or(Error::Shape)?
                    + 2,
            )
        } else {
            0
        };
        Ok(6 + link + 55 + 2 + registers - seen.len() + 5 * usize::from(self.extra_sheets))
    }
}
