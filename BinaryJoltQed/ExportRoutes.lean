import BinaryJoltQed.Protocol.Routes

/-!
Writes the lane route tensors of `BinaryJoltQed.Protocol.Routes` for a list of layouts, for
`cargo run -p binary-jolt-lean-gen -- check-routes`, which compares them with Rust's
`RouteTensors::lane`. Run with `lake lean ExportRoutes.lean` after `lake build`.

The input file, named by `ROUTE_EXPORT_IN`, has one layout per line: the RAM chunk widths, the
bytecode chunk widths and the lowest RAM address in decimal, separated by spaces, each width
list separated by commas, for example `4,3 4,3 1431655760`. The output file, named by
`ROUTE_EXPORT_OUT`, holds little-endian 32-bit words: for each layout and each router in
`LaneRouter` order, the number of entries of `canonical`, then each entry's column, source and
selector. The export fails if an entry lies outside the index ranges of `Tables.RouteTensor`
(`Entry.inRange`), where `laneRoute` would not read it and a 32-bit word could truncate it.
-/

namespace BinaryJoltQed.ExportRoutes

open BinaryJoltQed.Protocol BinaryJoltQed.Protocol.Routes

/-- Appends `x` as a little-endian 32-bit word. -/
def pushWord (out : ByteArray) (x : Nat) : ByteArray :=
  (List.range 4).foldl (fun out k => out.push ((x >>> (8 * k)) % 256).toUInt8) out

/-- Parses a comma-separated list of chunk widths. -/
def parseWidths (s : String) : Except String (List Nat) :=
  (s.splitOn ",").mapM fun w => match w.toNat? with
    | some n => .ok n
    | none => .error s!"bad chunk width {w}"

/-- Parses one input line into chunk widths and a lowest address. -/
def parseLine (line : String) : Except String (Layout.ChunkWidths × Nat) :=
  match line.splitOn " " with
  | [ram, bytecode, lowestAddress] => do
    let some lowestAddress := lowestAddress.toNat? | .error s!"bad lowest address {lowestAddress}"
    return (⟨← parseWidths ram, ← parseWidths bytecode⟩, lowestAddress)
  | _ => .error s!"expected three fields: {line}"

/-- Appends the canonical entries of every router at one layout, or fails at an entry outside
the index ranges. -/
def pushLayout (out : ByteArray) (widths : Layout.ChunkWidths) (lowestAddress : Nat) :
    Except String ByteArray :=
  ([.variant, .shift, .memory, .compare, .branch] : List Tables.LaneRouter).foldlM
    (fun out r => do
      let es := canonical ⟨widths, lowestAddress⟩ r
      if let some e := es.find? (!·.inRange r) then
        throw s!"{repr r} entry {repr e} is outside the index ranges"
      return es.foldl (fun out e => pushWord (pushWord (pushWord out e.column) e.source) e.selector)
        (pushWord out es.length))
    out

def run : IO Unit := do
  let some input ← IO.getEnv "ROUTE_EXPORT_IN" | throw (.userError "ROUTE_EXPORT_IN is unset")
  let some output ← IO.getEnv "ROUTE_EXPORT_OUT" | throw (.userError "ROUTE_EXPORT_OUT is unset")
  let lines := ((← IO.FS.readFile input).splitOn "\n").filter (· ≠ "")
  let mut out := ByteArray.empty
  for line in lines do
    match parseLine line >>= fun (widths, lowestAddress) => pushLayout out widths lowestAddress with
    | .ok next => out := next
    | .error e => throw (.userError e)
  IO.FS.writeBinFile output out
  IO.println s!"wrote {lines.length} layouts, {out.size} bytes"

end BinaryJoltQed.ExportRoutes

#eval BinaryJoltQed.ExportRoutes.run
