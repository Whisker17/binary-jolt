int jolt_segment_port(BaseMemory *mem, uint64_t pc, uint64_t row,
                      const uint64_t *bases, unsigned call) {
    BaseLog *base = mem->log;
    SegmentLog *log = base->segment;
    SegmentPort port = {0};
    if (segment_fast_port(&base->common, bases, call, &port)) {
        for (size_t index = 0; index < 3; ++index) {
            const PortInput input = port.input[index];
            if (input.len) observe_ram(&base->common, input.address, input.address + 8 * (input.len - 1));
            const int store = index == port.writer;
            for (size_t lane = 0; lane < input.len; ++lane) {
                segment_word(base, input.address + 8 * lane, input.words[lane],
                             store ? port.post[lane] : 0, store);
            }
        }
        const PortInput output = port.input[port.writer];
        __builtin_memcpy(base->common.ram + (output.address - BASE_RAM_START) / 8,
                         port.post, output.len * sizeof(uint64_t));
    } else {
        if (log->port(mem->ctx, log->scratch, pc, row, bases, &port, &base->common.ram)) return 1;
        for (size_t index = 0; index < 3; ++index) {
            const PortInput input = port.input[index];
            if (input.len) observe_ram(&base->common, input.address, input.address + 8 * (input.len - 1));
            const int store = index == port.writer;
            for (size_t lane = 0; lane < input.len; ++lane) {
                segment_word(base, input.address + 8 * lane, input.words[lane],
                             store ? port.post[lane] : 0, store);
            }
        }
    }
    const uint64_t count = port.input[port.writer].len;
    *log->ports++ = (PortRecord){row, log->post_origin + (uint64_t)(log->post - log->post_start), count};
    __builtin_memcpy(log->post, port.post, count * sizeof(uint64_t));
    log->post += count;
    ++log->census->ports;
    return 0;
}
