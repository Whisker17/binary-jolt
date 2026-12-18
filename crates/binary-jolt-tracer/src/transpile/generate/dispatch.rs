use std::fmt::Write;

use super::{literal, BASE_REGION_SHIFT, REGION_PARAMETERS, TEXT_ALIGN_MASK};

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
pub(super) fn write_base_dispatch(output: &mut String, ids: &[u64], segment: bool) {
    writeln!(output, "typedef int (*Region)({REGION_PARAMETERS});").unwrap();
    match ids {
        [first, .., last] if last - first < 2 * ids.len() as u64 => {
            let width = last - first + 1;
            writeln!(output, "static Region const regions[{width}]={{").unwrap();
            for id in ids {
                writeln!(output, "[{}]=jolt_region_{id},", id - first).unwrap();
            }
            writeln!(
                output,
                "}};\nstatic Region find_region(uint64_t id){{\n\
                 uint64_t offset=id-{};\n\
                 return offset<{width}?regions[offset]:NULL;\n}}",
                literal(*first)
            )
            .unwrap();
        }
        [] => output.push_str("static Region find_region(uint64_t id){(void)id;return NULL;}\n"),
        _ => {
            output.push_str("static const struct { uint64_t id; Region run; } regions[]={\n");
            for id in ids {
                writeln!(output, "{{{},jolt_region_{id}}},", literal(*id)).unwrap();
            }
            output.push_str(
                "};\nstatic Region find_region(uint64_t id){\n\
                 size_t lo=0,hi=sizeof(regions)/sizeof(regions[0]);\n\
                 while(lo<hi){\n\
                 size_t mid=lo+(hi-lo)/2;\n\
                 if(id==regions[mid].id)return regions[mid].run;\n\
                 if(id<regions[mid].id)hi=mid;else lo=mid+1;\n}\n\
                 return NULL;\n}\n",
            );
        }
    }
    let aligned = if segment {
        format!("&& !(s->pc&{TEXT_ALIGN_MASK})")
    } else {
        String::new()
    };
    writeln!(
        output,
        "int jolt_execute({REGION_PARAMETERS}){{\n\
         uint64_t count=0;\n\
         for(;;){{\n\
         Region run=find_region(s->pc>>{BASE_REGION_SHIFT});\n\
         if(!run){{s->count=count;return count>=budget{aligned}?1:2;}}\n\
         int status=run(s,count<budget?budget-count:0,out,ctx,memory);\n\
         count+=s->count;\n\
         if(status!=5){{s->count=count;return status;}}\n}}\n}}"
    )
    .unwrap();
}
