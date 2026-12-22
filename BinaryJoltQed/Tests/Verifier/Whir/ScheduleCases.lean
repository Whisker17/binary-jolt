import BinaryJoltQed.Tests.Verifier.Whir.ScheduleCases

def main : IO Unit := do
  match BinaryJoltQed.Tests.Verifier.Whir.ScheduleCases.run with
  | .error e => throw (IO.userError e)
  | .ok () => IO.println "WHIR passed 192 schedules, 33 basis vectors and all registered RV64I geometries."
