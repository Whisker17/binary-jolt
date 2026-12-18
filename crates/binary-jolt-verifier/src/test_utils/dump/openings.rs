use super::{Recorder, Value};
use crate::stages::memory::read::Output as ReadOutput;
use crate::{
    ids::{OpeningId, RelationId, VirtualPolynomial},
    stages::{
        memory::{bytecode::*, read::*, value::*},
        reduce::cycles::*,
        router::{cycles::*, slots::*},
        spartan::lane::*,
    },
};
use binary_jolt_arith::Configuration;
use jolt_field::F128;
use jolt_protocol_traits::claims::OutputClaims;

pub(crate) trait Openings {
    type Points;
    fn record(&self, points: &Self::Points, dump: &mut Recorder);
}

impl Recorder {
    pub(crate) fn openings<C: Openings>(&mut self, values: &C, points: &C::Points) {
        values.record(points, self);
    }

    fn member<'a>(
        &mut self,
        values: &impl OutputClaims<F128, OpeningId>,
        points: impl IntoIterator<Item = &'a Vec<F128>>,
    ) {
        let mut points = points.into_iter();
        for (id, value) in values
            .canonical_order()
            .into_iter()
            .zip(values.opening_values())
        {
            let point = points.next().cloned();
            assert!(point.is_some(), "missing point for {id:?}");
            self.put(
                "opening",
                Value::Opening {
                    id,
                    value,
                    point: point.unwrap_or_default(),
                },
            );
        }
    }

    pub(crate) fn read_points(&mut self, output: &ReadOutput, address: &[F128]) {
        self.fields("a_ram", address);
        for (name, point) in [
            ("a_reg", output.a_reg(Configuration::RV64I)),
            ("final_point", output.final_point()),
            ("r_4", output.r_4()),
        ] {
            if let Ok(point) = point {
                self.fields(name, point);
            }
        }
    }

    pub(crate) fn image(&mut self, value: F128, point: &[F128]) {
        let id = OpeningId::virtual_polynomial(
            VirtualPolynomial::RamInitialImage,
            RelationId::ImageInitEval,
        );
        self.put(
            "opening",
            Value::Opening {
                id,
                value,
                point: point.to_vec(),
            },
        );
    }
}

macro_rules! batch {
    ($values:ident, $points:ident, |$v:ident,$p:ident,$d:ident| $body:block) => {
        impl Openings for $values<F128> {
            type Points = $points<F128>;
            fn record(&$v, $p: &Self::Points, $d: &mut Recorder) $body
        }
    };
}
macro_rules! cells {
    ($d:ident,$v:ident,$p:ident,$member:ident, $($field:ident),+) => {
        $d.member(&$v.$member, [$(&$p.$member.$field),+])
    };
}

batch!(
    SpartanLaneBatchOutputClaims,
    SpartanLaneBatchOutputPoints,
    |self, p, d| {
        cells!(d, self, p, spartan_outer, az, bz, cz);
        let (rho, r) = p.spartan_outer.az.split_at(LANE_ROW_VARIABLES);
        d.fields("rho_1", rho);
        d.fields("r_1", r);
    }
);

batch!(
    RouterSlotsBatchOutputClaims,
    RouterSlotsBatchOutputPoints,
    |self, p, d| {
        cells!(
            d,
            self,
            p,
            router_short,
            variant,
            shift,
            memory,
            compare,
            branch
        );
    }
);

batch!(
    RouterCyclesBatchOutputClaims,
    RouterCyclesBatchOutputPoints,
    |self, p, d| {
        cells!(
            d,
            self,
            p,
            variant,
            rs1_value,
            rs2_value,
            rd_pre_value,
            imm,
            fall_through_pc,
            pc_plus_imm,
            pc,
            next_pc,
            variant_bits,
            variant
        );
        cells!(d, self, p, shift, rs2_value, shift_kind, pos_ra_0, pos_ra_1);
        cells!(
            d,
            self,
            p,
            memory,
            ram_read_value,
            rd_pre_value,
            access_kind,
            pos_ra_0
        );
        cells!(d, self, p, compare, rs1_value, rs2_value, imm, key_kind, pos_ra_0, pos_ra_1);
        cells!(
            d,
            self,
            p,
            branch,
            fall_through_pc,
            pc_plus_imm,
            branch,
            should_branch
        );
        d.fields("r_3", &p.branch.branch);
    }
);

batch!(
    MemoryReadBatchOutputClaims,
    MemoryReadBatchOutputPoints,
    |self, p, d| {
        cells!(
            d,
            self,
            p,
            registers_read_checking,
            rs1_ra,
            rs2_ra,
            rd_wa,
            registers_val
        );
        cells!(d, self, p, ram_read_checking, ram_ra, ram_val);
        if let Some((value, point)) = self
            .ram_output_check
            .as_ref()
            .zip(p.ram_output_check.as_ref())
        {
            d.member(value, [&point.ram_final]);
        }
    }
);

batch!(
    MemoryValueBatchOutputClaims,
    MemoryValueBatchOutputPoints,
    |self, p, d| {
        cells!(d, self, p, registers_val_evaluation, rd_wa, store, inc);
        cells!(d, self, p, ram_val_evaluation, ram_ra, store, inc);
        d.fields("r_5", &p.registers_val_evaluation.store);
    }
);

batch!(
    MemoryBytecodeBatchOutputClaims,
    MemoryBytecodeBatchOutputPoints,
    |self, p, d| {
        let address = &p.bytecode_read_address.address_claim;
        d.member(&self.bytecode_read_address, std::iter::repeat(address));
        d.fields("a_bc", address);
    }
);

batch!(
    ReduceCyclesBatchOutputClaims,
    ReduceCyclesBatchOutputPoints,
    |self, p, d| {
        d.member(&self.bytecode_read_cycle, &p.bytecode_read_cycle.chunks);
        d.member(&self.ram_ra_product, &p.ram_ra_product.chunks);
        if let Some(point) = p.bits_reduction.columns.first() {
            d.member(&self.bits_reduction, std::iter::repeat(point));
            d.fields("r_6", point);
        }
        d.member(
            &self.chunk_mirror,
            p.chunk_mirror.chunks.iter().chain(&p.chunk_mirror.flips),
        );
    }
);

impl Recorder {
    pub(crate) fn ram_val(&mut self, c: &RamValEvaluationChallenges<F128>) {
        self.fields("gamma.ram_val", &[c.val_coefficient, c.final_coefficient]);
    }

    pub(crate) fn bytecode(&mut self, c: &BytecodeReadAddressChallenges<F128>) {
        self.fields(
            "gamma.bytecode",
            &[
                c.imm,
                c.fall_through_pc,
                c.pc_plus_imm,
                c.pc,
                c.variant,
                c.shift_kind,
                c.access_kind,
                c.key_kind,
                c.branch,
                c.rs1_ra,
                c.rs2_ra,
                c.rd_wa_read,
                c.rd_wa_write,
                c.store,
                c.entry,
                c.next,
                c.kappa,
            ],
        );
    }

    pub(crate) fn reduce(&mut self, c: &ReduceCyclesBatchChallenges<F128>) {
        self.fields(
            "gamma.ram_ra",
            &[c.ram_ra_product.read, c.ram_ra_product.val],
        );
        let b = &c.bits_reduction;
        self.fields(
            "delta",
            &[
                b.variant_bits,
                b.pos_ra_0,
                b.pos_ra_1,
                b.should_branch,
                b.inc,
            ],
        );
        self.fields("mu", &c.chunk_mirror.mu);
    }
}
