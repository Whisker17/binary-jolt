import BinaryJoltQed.Tests.Verifier.Whir.WireCases

def main : IO Unit := do
  match BinaryJoltQed.Tests.Verifier.Whir.WireCases.run with
  | .error e => throw (IO.userError e)
  | .ok (checked, skipped, stream) =>
    IO.println s!"WHIR passed {checked} standalone codec cases ({skipped} frame and typed cases \
      skipped) and {stream} stream cases."
