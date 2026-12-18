use std::fmt::Write;

use common::constants::RAM_START_ADDRESS;
use jolt_riscv::SourceInstructionKind as Kind;

use super::{literal, StraddleRows};

pub(super) fn width(kind: Kind) -> u64 {
    match kind {
        Kind::LB | Kind::LBU | Kind::SB => 1,
        Kind::LH | Kind::LHU | Kind::SH => 2,
        Kind::LW | Kind::LWU | Kind::SW => 4,
        _ => 8,
    }
}

fn load_cast(kind: Kind) -> &'static str {
    match kind {
        Kind::LB => "(uint64_t)(int64_t)(int8_t)",
        Kind::LH => "(uint64_t)(int64_t)(int16_t)",
        Kind::LW => "(uint64_t)(int64_t)(int32_t)",
        _ => "(uint64_t)",
    }
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
pub(super) fn node_access(output: &mut String, index: usize, kind: Kind, store: bool, imm: &str) {
    let ram = literal(RAM_START_ADDRESS);
    let floor = if store {
        "node->store_floor".to_owned()
    } else {
        ram
    };
    let width = width(kind);
    let within_word = format!("!(ea&{})", width - 1);
    writeln!(output,"ea=a+{imm};shift=(ea&7)*8;if(__builtin_expect(ea>={floor} && ea<node->ram_end && {within_word},1)){{").unwrap();
    word_body(output, kind, store);
    output.push_str("if(m.address<min_address)min_address=m.address;if(m.address>max_address)max_address=m.address;\n");
    writeln!(
        output,
        "}}else{{m=(Mem){{0}};if(memory(ctx,{index},a,b,&m))RETURN(4);ram=m.ram;}}"
    )
    .unwrap();
}

/// The RV64I trace-log access: an aligned access to fast RAM, outside text
/// and the canary's doublewords for a store, reads or writes its word directly; anything
/// else runs `miss`, which leaves `m` filled or returns. The expanded
/// translation emits this text unchanged for every access wider than a byte,
/// with a call to the out-of-line miss (`miss_helper`) as the miss.
#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
pub(super) fn word_access(
    output: &mut String,
    kind: Kind,
    store: bool,
    imm: &str,
    (text_start, text_last): (u64, u64),
    miss: &str,
) {
    let width = width(kind);
    let ram = literal(RAM_START_ADDRESS);
    let guard = if store {
        format!(
            "&& !(ea>={} && ea<={}) && !(ea>=canary_start && ea<canary_end)",
            literal(text_start),
            literal(text_last)
        )
    } else {
        String::new()
    };
    write!(output,"ea=a+{imm};shift=(ea&7)*8;if(__builtin_expect(ea>={ram} && ea<fast_end && !(ea&{}) {guard},1)){{",width-1).unwrap();
    word_body(output, kind, store);
    writeln!(output,"}}else{miss}le64(log+8*memcount++,m.pre);if(m.address==lowest)ram0=m.post;if(m.address<min_address)min_address=m.address;if(m.address>max_address)max_address=m.address;").unwrap();
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn word_body(output: &mut String, kind: Kind, store: bool) {
    let mask = literal(u64::MAX >> (64 - width(kind) * 8));
    let ram = literal(RAM_START_ADDRESS);
    writeln!(
        output,
        "word=ram[(ea-{ram})/8];m.pre=word;m.address=ea&~UINT64_C(7);"
    )
    .unwrap();
    if store {
        writeln!(
            output,
            "m.post=(word&~({mask}<<shift))|((b&{mask})<<shift);ram[(ea-{ram})/8]=m.post;"
        )
        .unwrap();
    } else {
        writeln!(
            output,
            "m.loaded={}((word>>shift)&{mask});m.post=word;",
            load_cast(kind)
        )
        .unwrap();
    }
}

/// One trace-log access counted in expanded rows. A byte access takes the word
/// fast path or the callback. A wider access keeps the RV64I text, whose
/// guard misses only on a misaligned address or a bound; its miss calls
/// `jolt_miss` where RV64I calls the callback. A straddle leaves that call as
/// a refusal would, and `finish` completes it (`straddle_completion`), so the
/// hot path holds no expanded state and no straddle code. `rd` is the load's
/// destination, 0 for a store or an x0 load.
#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
#[expect(
    clippy::too_many_arguments,
    reason = "one generated instruction's facts"
)]
pub(super) fn expanded_access(
    output: &mut String,
    straddles: &StraddleRows,
    index: usize,
    kind: Kind,
    store: bool,
    rd: u8,
    imm: &str,
    (text_start, text_last): (u64, u64),
) {
    let width = width(kind);
    if width == 1 {
        let mask = literal(u64::MAX >> 56);
        let ram = literal(RAM_START_ADDRESS);
        let guard = if store {
            format!(
                "&& !(ea>={} && ea<={}) && !(ea>=canary_start && ea<canary_end)",
                literal(text_start),
                literal(text_last)
            )
        } else {
            String::new()
        };
        let body = if store {
            format!("m.post=(word&~({mask}<<shift))|((b&{mask})<<shift);ram[(ea-{ram})/8]=m.post;")
        } else {
            format!(
                "m.loaded={}((word>>shift)&{mask});m.post=word;",
                load_cast(kind)
            )
        };
        writeln!(
            output,
            "ea=a+{imm};shift=(ea&7)*8;if(__builtin_expect(ea>={ram} && ea<fast_end {guard},1)){{word=ram[(ea-{ram})/8];m.pre=word;m.address=ea&~UINT64_C(7);{body}}}else{{m=(Mem){{0}};if(memory(ctx,{index},a,b,&m))RETURN(4);}}le64(log+8*memcount++,m.pre);{TAIL}"
        )
        .unwrap();
        return;
    }
    // The site word: instruction index, width, store, signed load, load
    // destination, and the extra rows of a straddle.
    let signed = matches!(kind, Kind::LH | Kind::LW);
    let x0 = !store && rd == 0;
    let site = index as u64
        | (width << 32)
        | (u64::from(store) << 40)
        | (u64::from(signed) << 41)
        | (u64::from(rd) << 42)
        | (u64::from(straddles.rows(store, x0, width)) << 48);
    let miss = format!(
        "{{if(jolt_miss(f,ctx,memory,{},a,b,ea,&m))RETURN(4);}}",
        literal(site)
    );
    word_access(output, kind, store, imm, (text_start, text_last), &miss);
}

/// The head of the expanded trace log's `finish`. `jolt_miss` returns a
/// straddle as a refusal with its site word in `m.second_post`, which nothing
/// else reads there; a refusal leaves it zero. This logs both old words,
/// counts the second word and the extra rows, writes the load's destination,
/// and resumes at the next instruction through `dispatch`, as the access's own
/// tail and successor edge would.
#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
pub(super) fn straddle_completion(output: &mut String) {
    output.push_str("if(status==4&&m.second_post){uint64_t site=m.second_post;m.second_post=0;status=0;le64(log+8*memcount,m.pre);le64(log+8*memcount+8,m.second_pre);memcount+=2;count+=(site>>48)+1;if(m.address==lowest)ram0=m.post;if(m.address<min_address)min_address=m.address;if(m.address+8>max_address)max_address=m.address+8;switch((site>>42)&31){");
    for r in 1..32 {
        write!(output, "case {r}:r{r}=m.loaded;break;").unwrap();
    }
    output.push_str("default:break;}r0=0;ip=next;goto dispatch;}\n");
}

const TAIL: &str = "if(m.address==lowest)ram0=m.post;if(m.address<min_address)min_address=m.address;if(m.address>max_address)max_address=m.address;";

/// The out-of-line miss of every wider expanded access, given its site word.
/// An in-word access, or a straddle whose bytes all lie in fast RAM (and, for
/// a store, outside text and the canary), runs natively; everything else goes
/// through the second-word callback, which owns every refusal. It returns 0
/// for an in-word access and 1 otherwise: a refusal leaves `m->second_post`
/// zero, and a straddle adds its rows to `f->added` and leaves its site word
/// there for `straddle_completion`. The
/// guards are byte-range tests, so they hold for any alignment of the canary,
/// text and fast-RAM bounds. The RV64I hot guard is byte-exact once those
/// bounds are word aligned, which the expanded caller arranges, so this sees
/// every access the hot path refuses.
pub(super) fn miss_helper((text_start, text_last): (u64, u64)) -> String {
    let ram = literal(RAM_START_ADDRESS);
    let (text_start, text_last) = (literal(text_start), literal(text_last));
    format!(
        "static __attribute__((cold,noinline)) int jolt_miss(FastRam*f,void*ctx,Memory memory,uint64_t site,uint64_t a,uint64_t b,uint64_t ea,Mem*m) {{\n\
uint64_t w=(site>>32)&15,last=w-1,mask=UINT64_MAX>>(64-8*w),shift=(ea&7)*8,v=0,word=0;int store=(site>>40)&1,straddle=(ea&7)>8-w;\n\
if(ea>={ram} && ea<f->fast_end-last && (!store || (!(ea+last>={text_start} && ea<={text_last}) && !(ea+last>=f->canary_start && ea<f->canary_end)))) {{\n\
word=f->ram[(ea-{ram})/8];m->pre=word;m->address=ea&~UINT64_C(7);\n\
// A straddle has 1 <= ea&7, so both shifts lie in 8..=56.\n\
if(straddle){{m->second_pre=f->ram[(ea-{ram})/8+1];\n\
if(store){{m->post=(word&~(mask<<shift))|((b&mask)<<shift);m->second_post=(m->second_pre&~(mask>>(64-shift)))|((b&mask)>>(64-shift));f->ram[(ea-{ram})/8]=m->post;f->ram[(ea-{ram})/8+1]=m->second_post;}}\n\
else{{v=((word>>shift)|(m->second_pre<<(64-shift)))&mask;m->post=word;m->second_post=m->second_pre;}}}}\n\
else if(store){{m->post=(word&~(mask<<shift))|((b&mask)<<shift);f->ram[(ea-{ram})/8]=m->post;}}\n\
else{{v=(word>>shift)&mask;m->post=word;}}\n\
if(!store)m->loaded=(site>>41)&1?(uint64_t)((int64_t)(v<<(64-8*w))>>(64-8*w)):v;}}\n\
else{{*m=(Mem){{0}};if(memory(ctx,(uint32_t)site,a,b,m)){{m->second_post=0;return 1;}}}}\n\
if(!straddle)return 0;\n\
f->added+=site>>48;m->second_post=site;return 1;\n}}\n"
    )
}
