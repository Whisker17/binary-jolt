use binary_jolt_keccak::{gkr_schedule_with_ticks, nonce::GrindBits, Shape, WRAPPER_LABEL};
use binary_jolt_transcript::schedule::{
    Channel, FieldPredicate, FieldSource, Op, RoundEncoding, RoundForm, ValueRange,
};

use super::KeccakGkrError;

const ORDER: KeccakGkrError = KeccakGkrError::Order("resident schedule");

pub(super) struct Program {
    pub image: Vec<u8>,
    pub sites: Vec<GrindBits>,
    pub draws: u32,
    pub fields: u32,
}

fn label(dst: &mut [u8], bytes: &[u8]) -> Result<u64, KeccakGkrError> {
    let n = 2 + bytes.len().div_ceil(8);
    if n > 7 {
        return Err(ORDER);
    }
    dst[..8].copy_from_slice(&1u64.to_le_bytes());
    dst[8..16].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
    dst[16..16 + bytes.len()].copy_from_slice(bytes);
    Ok(n as u64)
}

impl Program {
    // A site delimits the complete preceding sequence of public field messages.
    // Frame-only boundaries (terminal before child draw) also flush explicitly.
    fn site(&mut self, count: u32, bits: u32, attempts: u32) {
        for word in [self.fields, count, bits, attempts] {
            self.image.extend_from_slice(&word.to_le_bytes());
        }
        self.image.extend_from_slice(&[0; 48]);
        self.draws += 1;
    }

    pub fn lower(shape: Shape, ticked: u32) -> Result<Self, KeccakGkrError> {
        let schedule = gkr_schedule_with_ticks(shape, ticked).map_err(|_| ORDER)?;
        let [Op::AbsorbWord(1), Op::AbsorbBytes(domain), body @ ..] = schedule.schedule().ops()
        else {
            return Err(ORDER);
        };
        let mut image = vec![0; 128];
        let wrapper = label(&mut image, WRAPPER_LABEL)?;
        let native = label(&mut image[56..], domain)?;
        image[112..120].copy_from_slice(&wrapper.to_le_bytes());
        image[120..128].copy_from_slice(&native.to_le_bytes());
        let mut plan = Self {
            image,
            sites: Vec::new(),
            draws: 0,
            fields: 0,
        };
        let mut initial = 0;
        let mut frame = false;
        let mut task = 0;
        let mut bits = 0;
        let mut slot = 27 + shape.n_log() as u32;
        let first_scalar = slot + 6;
        let mut pack = 31;
        let mut coordinate_index = 0;
        let y = shape.y_vars() as u32;
        let mut init_count = 0;
        let mut middle = false;
        let mut filtered = 0;
        for &op in body {
            match op {
                Op::AbsorbWord(2) if !frame => frame = true,
                Op::Absorb {
                    channel: Channel::Public,
                    values: ValueRange { start, len: 1 },
                    source,
                } if frame => {
                    frame = false;
                    match source {
                        FieldSource::Slots if start == initial && initial < 27 => initial += 1,
                        FieldSource::Computed if initial == 27 && start == slot => {
                            plan.fields += 1;
                            slot += 1;
                        }
                        _ => return Err(ORDER),
                    }
                }
                Op::AbsorbRound {
                    round,
                    form,
                    encoding: RoundEncoding::PublicWords { prefix: 2 },
                } if !frame && round == task => {
                    plan.fields += match form {
                        RoundForm::Plain { degree: 2 } => 2,
                        RoundForm::EqualityFactored { coordinate }
                            if coordinate == pack + coordinate_index =>
                        {
                            coordinate_index += 1;
                            if coordinate_index == y {
                                pack = slot + 1 - y;
                                coordinate_index = 0;
                            }
                            2
                        }
                        RoundForm::Plain { degree: 3 } => 3,
                        _ => return Err(ORDER),
                    };
                }
                Op::Grind { bits: b, nonce }
                    if !frame && bits == 0 && b <= 6 && nonce as usize == plan.sites.len() =>
                {
                    plan.sites.push(GrindBits::new(b).ok_or(ORDER)?);
                    bits = b;
                }
                Op::SqueezeFiltered {
                    predicate: FieldPredicate::OutsideSubfield64,
                    max_draws: 4,
                    into,
                } if !frame && bits != 0 && into == slot && filtered == init_count => {
                    filtered += 1;
                    slot += 1;
                    plan.site(1, bits, 4);
                    bits = 0;
                }
                Op::Squeeze { into }
                    if !frame
                        && into.start == slot
                        && matches!((bits, into.len), (0, 2) | (1..=6, 1 | 6)) =>
                {
                    slot += into.len;
                    plan.site(into.len, bits, 1);
                    bits = 0;
                }
                Op::Compute { task: id } if id == task && !frame && bits == 0 => task += 1,
                Op::InitClaim {
                    from,
                    source: FieldSource::Computed,
                } if !frame
                    && bits == 0
                    && from == slot
                    && (init_count < filtered || (middle && init_count == 12)) =>
                {
                    init_count += 1;
                    slot += 1;
                }
                Op::InitClaim {
                    from,
                    source: FieldSource::Slots,
                } if !frame && bits == 0 && !middle && filtered == 12 && from == first_scalar => {
                    middle = true;
                }
                _ => return Err(ORDER),
            }
        }
        if frame
            || bits != 0
            || initial != 27
            || coordinate_index != 0
            || !middle
            || init_count != 13
            || filtered != 12
            || plan.fields as usize != shape.proof_len_with_ticks(ticked)
            || plan.image.len() > 512 << 10
            || plan.draws > 1024
        {
            return Err(ORDER);
        }
        Ok(plan)
    }
}
