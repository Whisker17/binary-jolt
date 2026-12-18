import BinaryJoltQed
import Lean.Compiler.ExternAttr
import Lean.Compiler.ImplementedByAttr
import Lean.Meta.Constructions.CtorIdx

/-!
Checks declarations retained from the `BinaryJoltQed` modules for nonstandard axioms and
compiler overrides. Lean discards the temporary environment for each anonymous `example`,
which puts those proofs outside this audit. Run with `lake lean CheckAxioms.lean` after `lake build`.

Lean 4.36's `Lean.mkCtorIdx` (`src/Lean/Meta/Constructions/CtorIdx.lean`) generates an
implementation named `I.ctorIdx._impl` for the constructor index of a multi-constructor
inductive `I`. It tags both generated declarations in the completion blacklist. Only that
pair is exempt from the implementation check.

The manifest names the declarations that own direct occurrences of `sorryAx`. Walk generated
proof, matcher and equation suffixes up to their enclosing declaration in the same module.
A declaration with its own source range keeps its name even if it looks like a helper.

`collectAxioms` reports the transitive axiom set. Check types and bodies separately to
distinguish a direct use from a dependency, then inspect the references of affected
declarations to catch any additional source of `sorryAx` outside the audited modules.
-/

open Lean Elab Command

private def moduleOf (env : Environment) (name : Name) : Name :=
  match env.getModuleIdxFor? name with
  | some idx => env.header.moduleNames[idx.toNat]!
  | none => env.mainModule

private partial def proofOwner (env : Environment) (name : Name) : CoreM Name := do
  if (← findDeclarationRangesCore? name).isSome then return name
  let .str base suffix := name | return name
  unless suffix.startsWith "_proof_" || suffix.startsWith "_aux" || suffix == "eq_def" ||
      (← Meta.isMatcher name) || (← Meta.isEqnThm name) do return name
  let parent := if env.contains base then base else privateToUserName base
  if env.contains parent && moduleOf env parent == moduleOf env name then
    proofOwner env parent
  else
    return name

#eval show CommandElabM Unit from do
  let readList : IO String := do
    try IO.FS.readFile "owed-proofs.txt"
    catch
      | .noFileOrDirectory .. => return ""
      | e => throw e
  let entries := (← readList).splitOn "\n" |>.map fun line =>
    (line.takeWhile (· != '#')).trimAscii.toString
  let entries := entries.filter (!·.isEmpty)
  unless (entries.zip entries.tail).all (fun (a, b) => a < b) do
    throwError "owed-proofs.txt must be sorted with no duplicates"
  let listed := Std.HashSet.ofList entries
  let env ← getEnv
  let standard := [``propext, ``Classical.choice, ``Quot.sound]
  let mut checked : Nat := 0
  let mut bad : Array MessageData := #[]
  let mut affected : NameSet := {}
  let mut direct : NameSet := {}
  let mut owners : NameSet := {}
  for (name, info) in env.constants.toList do
    unless (`BinaryJoltQed).isPrefixOf (moduleOf env name) do continue
    checked := checked + 1
    let axioms ← liftCoreM <| collectAxioms name
    let extra := axioms.toList.filter fun ax => ax != ``sorryAx && ax ∉ standard
    unless extra.isEmpty do bad := bad.push m!"{name} depends on nonstandard axioms {extra}"
    if axioms.contains ``sorryAx then affected := affected.insert name
    if info.type.hasSorry || (info.value? true).any (·.hasSorry) then
      direct := direct.insert name
      let owner ← liftCoreM <| proofOwner env name
      owners := owners.insert owner
      unless listed.contains owner.toString do
        bad := bad.push m!"unlisted sorryAx in {name.toString} (owner {owner.toString})"
    if let some impl := Compiler.getImplementedBy? env name then
      let generated := (isCtorIdxCore? env name).any fun ind =>
        ind.numCtors > 1 && impl == name.str "_impl" &&
        Meta.completionBlackListExt.isTagged env name && Meta.completionBlackListExt.isTagged env impl
      unless generated do
        bad := bad.push m!"{name} has [{Compiler.implementedByAttr.attr.name} {impl}]"
    if isExtern env name then
      bad := bad.push m!"{name} has [extern]"

  let found := Std.HashSet.ofList (owners.toList.map (·.toString))
  for entry in entries do
    unless found.contains entry do
      bad := bad.push m!"{entry} in owed-proofs.txt is missing or no longer uses sorryAx directly"

  -- Even a listed proof may also depend on an unrelated imported sorry.
  let mut dependents : Nat := 0
  for name in affected do
    if !direct.contains name && !owners.contains name then
      dependents := dependents + 1
    let some info := env.find? name | throwError "missing declaration {name}"
    let mut accounted := direct.contains name
    for dep in info.getUsedConstantsAsSet do
      if affected.contains dep then
        accounted := true
      else if dep != ``sorryAx && !(`BinaryJoltQed).isPrefixOf (moduleOf env dep) then
        if (← liftCoreM <| collectAxioms dep).contains ``sorryAx then
          bad := bad.push m!"{name} depends on sorryAx through external declaration {dep}"
    unless accounted do bad := bad.push m!"{name} has an unexplained dependency on sorryAx"
  if bad.isEmpty then
    let plural := fun (n : Nat) => if n == 1 then "" else "s"
    logInfo m!"{checked} declarations use only propext, Classical.choice and Quot.sound \
      apart from {entries.length} owed proof{plural entries.length} and \
      {dependents} dependent declaration{plural dependents}"
  else
    logError m!"Found {bad.size} audit failures while checking {checked} declarations\n\
      {MessageData.joinSep bad.toList "\n"}"
