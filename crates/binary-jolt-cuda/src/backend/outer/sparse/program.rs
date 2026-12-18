use super::*;

pub(super) struct Program {
    pub(super) descriptor: [u64; 7],
    pub(super) metadata: Vec<u64>,
    pub(super) fields: Vec<F128>,
}

impl Program {
    pub(super) fn new(member: &SparseMember) -> Result<Self, BitzError> {
        let opcode = member.opcode();
        let width = opcode.width().bits();
        let mut metadata = Vec::new();
        let mut fields = Vec::new();
        match member.kind() {
            MemberKind::Comparison(relation) => {
                let mut common = [[F128::default(); 64]; 3];
                fields.reserve_exact(relation.tau.len() + 3 * 64);
                fields.extend_from_slice(&relation.tau);
                // Body and output depend only on the bit, position_zero only on position.
                let [body, output, position_zero] = &mut common;
                for (index, value) in body.iter_mut().enumerate() {
                    let vertex: [F128; 6] =
                        std::array::from_fn(|bit| F128::from_raw(((index >> bit) & 1) as u128));
                    let factors = relation
                        .bind_bits(&vertex, &vertex)
                        .map_err(|_| BitzError::Shape)?
                        .factors();
                    *value = factors.body;
                    output[index] = factors.output;
                    position_zero[index] = factors.position_zero;
                }
                fields.extend(common.into_iter().flatten());
            }
            MemberKind::Decoder(weights) => {
                (metadata, fields) = Self::decoder(u64::from(width), weights)?;
            }
        }
        Ok(Self {
            descriptor: descriptor(member.shape())?,
            metadata,
            fields,
        })
    }

    pub(super) fn decoder(
        width: u64,
        weights: &DecoderWeights,
    ) -> Result<(Vec<u64>, Vec<F128>), BitzError> {
        let mut metadata = Vec::new();
        let mut fields = Vec::new();
        let rows = weights.bit_rows().map_err(|_| BitzError::Shape)?;
        let factors = rows.record_supports();
        let groups = rows.coefficient_groups();
        metadata.extend([width, factors.len() as u64, groups.len() as u64]);
        for factor in factors {
            metadata.extend([
                factor.start as u64,
                factor.low_log as u64,
                factor.point.len() as u64,
                fields.len() as u64,
            ]);
            fields.extend_from_slice(factor.point);
        }
        for group in groups {
            let offset = fields.len() as u64;
            metadata.extend([
                group.factor as u64,
                u64::from(group.source == DecoderSource::Gap),
                offset,
                offset + 1,
            ]);
            fields.push(group.coefficient);
            fields.extend_from_slice(group.rows.as_flattened());
        }
        Ok((metadata, fields))
    }

    pub(super) fn lengths(&self) -> [usize; TABLES] {
        Self::sizes(self.descriptor, self.metadata.len(), self.fields.len())
    }

    pub(super) fn sizes(descriptor: [u64; 7], metadata: usize, fields: usize) -> [usize; TABLES] {
        let [kind, _, log, live, ..] = descriptor;
        let live = live as usize;
        let history = if kind == 2 {
            128 * 64
        } else {
            3 * 64 * 16 * 16 + 64 * 8
        };
        let bank = if log == 0 {
            1
        } else if kind == 2 {
            4 * live
        } else {
            8 * live.div_ceil(2)
        };
        [
            (live * 5).div_ceil(2),
            metadata.div_ceil(2).max(1),
            fields.max(1),
            1,
            history,
            bank,
            NODES * live.div_ceil(THREADS),
            NODES,
        ]
    }

    pub(super) fn inputs(
        &self,
        spec: SparseSpec<'_>,
        resident: bool,
    ) -> Result<[Vec<F128>; 3], OuterError> {
        let mut raw = Vec::new();
        let live = if resident {
            0
        } else {
            spec.member.block().records as usize
        };
        let mut records = [Record::default(); 256];
        for start in (0..live).step_by(records.len()) {
            let len = records.len().min(live - start);
            spec.records(start, &mut records[..len])
                .map_err(|_| OuterError::Relation)?;
            for &record in &records[..len] {
                if record.position >= 64 {
                    return Err(OuterError::Relation);
                }
                raw.extend(raw_record(record));
            }
        }
        Ok([pack(&raw), pack(&self.metadata), self.fields.clone()])
    }
}

pub(super) fn pack(words: &[u64]) -> Vec<F128> {
    words
        .chunks(2)
        .map(|pair| from_limbs([pair[0], pair.get(1).copied().unwrap_or(0)]))
        .collect()
}

pub(super) fn raw_record(r: Record) -> [u64; 5] {
    [
        r.rs1,
        r.rs2,
        r.rd,
        r.advice,
        u64::from(r.position)
            | (u64::from(r.zero_divisor) << 8)
            | (u64::from(r.overflow) << 9)
            | (u64::from(r.keys_differ) << 10),
    ]
}
