#pragma once

namespace bjc_bitz {
// keep: (e) Swapping two live advice columns must fail before either projection runs.
extern "C" unsigned binary_jolt_bitz_catalogue_host(
    const U* geometry, const U* classes, const U* rectangles, const SplitWindow* windows,
    const bjc::F128* rows, const bjc::F128* columns, const bjc::F128* expected) {
  using namespace bjc_projection;
  const U bits = geometry[0], runs = geometry[1], count = geometry[2], jobs = geometry[3];
  if (bits < 8 || bits > 14 || jobs > 64 || count > 64 || !count || !jobs) return 1;
  Fixture fixture;
  if (fixture.run(true,false)) return 2;
  auto& a = fixture.a;
  auto& s = fixture.source;
  U native[128]{}, packed[128]{}, low = 1, zero = 0;
  for (auto& x : packed) x = 1;
  s.bits = {{U(native),U(classes),U(rectangles),U(packed)},runs,0,1};
  s.m.slab = U(native);
  s.m.advice = 512;
  native[64] = 1;
  for (auto& t : s.m.trace) t = U(&low);
  s.m.trace[3] = U(&zero);
  native[96] = 1;
  s.m.rows = U(native+96);
  s.catalogue = {windows,count,2};
  a.input.shape = {1,unsigned(bits),2,1,1,1,{8},128,{unsigned(bits)}};
  a.input.bits = s.bits;
  a.input.placed = s.m;
  a.input.catalogue = s.catalogue;
  const TensorTerm tensor{0,8,unsigned(bits)-8,rows,columns};
  a.tensors = &tensor;
  Piece pieces[64]{};
  Endpoint endpoints[64]{};
  Projected checked[64]{};
  F128 scratch[64]{}, reply[65]{}, total{};
  U left = jobs, right = jobs;
  for (U i = 0; i < count; ++i) {
    const auto& w = windows[i];
    if (w.piece >= jobs || w.rectangle >= runs) return 3;
    const auto dest = Destination(w.destination);
    if (dest == Destination::WideAdvice) {
      if (left == jobs) left = w.piece;
      else if (right == jobs) right = w.piece;
    }
    if (w.read == SourceLogical) {
      const U block = rectangles[5*w.rectangle];
      if (block >= 2 || classes[10*block] >= 256 || w.shift >= 2048) return 4;
      reinterpret_cast<uint8_t*>(native)[classes[10*block]+w.shift/8] |= 1u << (w.shift%8);
    }
    checked[w.piece].piece = pieces[w.piece] =
        {dest,dest == Destination::WideNative ? Weight::Offsets : Weight::Original,w.piece};
  }
  if (right >= jobs || bjc_tree::batch_equal(expected[left],{}) ||
      bjc_tree::batch_equal(expected[right],{}) || bjc_tree::batch_equal(expected[left],expected[right]))
    return 5;
  for (U i = 0; i < jobs; ++i) total = f128_add(total,expected[i]);
  Compiled claim{pieces,unsigned(jobs),total,{},endpoints,checked,64};
  a.step = Step::Splits;
  a.compiled = &claim;
  a.projected = checked;
  a.splits = reply;
  a.expected_jobs = jobs;
  a.split_capacity = 64;
  Args args{};
  args.jobs = jobs;
  args.tiles = 1;
  args.p[Scratch] = U(scratch);
  args.p[Reply] = U(reply);
  const auto original = pieces[left];
  pieces[left] = pieces[right];
  if (a.split(args,64*19,64) != Status::Stale || a.issued) return 7;
  pieces[left] = original;
  bjc_tree::ForestBank bank{};
  bjc_tree::ResidentNode worker{};
  worker.front = &a;
  worker.generation = s.id.generation;
  worker.banks = &bank;
  worker.op = bjc_tree::ResidentOp::Project;
  worker.projection = args;
  worker.descriptor_words = 64*19;
  worker.scratch_fields = 64;
  if (worker.run() || a.reduced(reply,jobs) != Status::Ok) return 12;
  for (U i = 0; i < jobs; ++i)
    if (!bjc_tree::batch_equal(reply[i],expected[i])) return 100+i;
  if (a.normalize(claim) != Status::Ok || fixture.fault) return 13;
  U k = 0;
  for (U dest = 0; dest < 6; ++dest)
    for (U i = 0; i < jobs; ++i)
      if (U(pieces[i].destination) == dest) {
        if (endpoints[k].piece != i || !bjc_tree::batch_equal(endpoints[k].value,expected[i]))
          return 14;
        ++k;
      }
  if (k != jobs) return 15;
  // keep: (b) Zero weights overwrite every live reply, including a reused M packet.
  F128 zeros[256]{};
  const TensorTerm empty{0,8,unsigned(bits)-8,zeros,columns};
  a.tensors = &empty;
  a.completed = a.issued = 0;
  const F128 poison{~U(0),~U(0)};
  for (U i = 0; i <= jobs; ++i) reply[i] = poison;
  a.split_capacity = jobs-1;
  if (!worker.run() || a.issued) return 16;
  a.split_capacity = jobs;
  if (worker.run() || a.reduced(reply,jobs) != Status::Ok || !bjc_tree::batch_equal(reply[jobs],poison)) return 17;
  for (U i = 0; i < jobs; ++i) if (!bjc_tree::batch_equal(reply[i],{})) return 18;
  return fixture.fault;
}
}

namespace bjc_bitz {
// keep: (b) The 64-term packet limit must not truncate the vector of replies.
inline bool split_packets() {
  using namespace bjc_projection;
  Fixture fixture;
  if (fixture.run(false,false)) return false;
  auto& a = fixture.a;
  auto& source = fixture.source;
  constexpr unsigned n = 105;
  U packed[n+1]{}, classes[10]{0,0,1,1,64*(n+1)}, rectangle[5]{0,0,13,13,0};
  SplitWindow windows[n+1];
  Piece pieces[n];
  Projected checked[n]{};
  Endpoint endpoints[n]{};
  F128 rows[4096]{}, reply[n+1]{}, scratch[64]{}, total{};
  const F128 column{0,1};
  const TensorTerm term{0,12,1,rows,&column};
  const F128 poison{~U(0),~U(0)};
  reply[n] = poison;
  for (unsigned i = 0; i < n; ++i) {
    packed[i] = 1;
    if (i < 64) rows[64*i] = {2*i+1,0};
    total = f128_add(total,term.weight(64*i));
    windows[i+(i >= 64)] = {i,2,0,SourcePacked,0,~U(0),64*i,0,64,1};
    checked[i].piece = pieces[i] = {Destination::WideAdvice,Weight::Original,i};
  }
  windows[64] = {63,2,0,SourcePacked,0,~U(0),64*n,0,64,1};
  a.input.bits = source.bits = {{U(packed),U(classes),U(rectangle),0},1,0,1};
  a.input.catalogue = source.catalogue = {windows,n+1,1};
  a.input.shape = {1,13,2,1,0,1,{12},n+1,{13}};
  Compiled claim{pieces,n,total,{},endpoints,checked,n};
  a.tensors = &term;
  a.compiled = &claim;
  a.projected = checked;
  a.step = Step::Splits;
  a.expected_jobs = n;
  a.splits = reply;
  Args args{};
  args.tiles = 1;
  args.jobs = 63;
  args.p[Scratch] = U(scratch);
  args.p[Reply] = U(reply);
  a.split_capacity = n-1;
  if (a.split(args,64*19,64) != Status::BadPlan || a.issued) return false;
  a.split_capacity = n;
  args.jobs = 64;
  if (a.split(args,64*19,64) != Status::BadPlan || a.issued) return false;
  SerialGroup group;
  for (unsigned first : {0u,63u}) {
    args.jobs = a.split_jobs();
    if (args.jobs != (first ? n-first : 63)) return false;
    args.p[Reply] = U(reply+first);
    if (a.split(args,64*19,64) != Status::Ok ||
        a.run_split(group) != Status::Ok || a.reduced(reply+first,args.jobs) != Status::Ok ||
        !bjc_tree::batch_equal(reply[n],poison)) return false;
  }
  if (a.normalize(claim) != Status::Ok) return false;
  for (unsigned i = 0; i < n; ++i)
    if (!bjc_tree::batch_equal(reply[i],term.weight(64*i)) || endpoints[i].piece != i ||
        !bjc_tree::batch_equal(endpoints[i].value,term.weight(64*i))) return false;
  return true;
}
}
