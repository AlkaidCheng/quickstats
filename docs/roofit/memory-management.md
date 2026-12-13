# Memory management in PyROOT and RooFit

Repeated fits can release every workspace and still leak a set of parameters
on each call. For every result that crosses the Python and C++ boundary, ask
**who deletes the object** and **what must stay alive while it is used**.
Answer these questions separately for a collection and its members.

For example, a Python proxy can own a temporary `RooArgSet` whose parameters
belong to a workspace. Deleting the set should leave the parameters intact.
Deleting the workspace while using those parameters can leave dangling pointers.

| Task | Quickstats practice |
|---|---|
| Filter or reorder a set | Copy the container with `ROOT.RooArgSet(source)`. |
| Save values for a later fit retry | Keep an owned `snapshot()` until the restore is complete. |
| Iterate over a temporary RooFit collection | Keep the collection in a local variable and iterate over `args.get()`. |
| Receive a fresh allocation that the caller must delete | Use `take_ownership` in Python or `ensureUnique` inside `RooFitExt.cxx`. |
| Pass an object to a borrowing function | Prefer a const input for reads. Use `preserve_ownership` if a mutable pointer can change the proxy's ownership flag. |
| Hand an object to an owning C++ setter | Release Python ownership only after the setter succeeds. |

## Copying collections and saving values

`ROOT.RooArgSet(source)` and `source.Clone()` both make a **shallow copy**
of a `RooArgSet`. The [RooArgSet clone implementation](https://root.cern.ch/doc/v640/RooArgSet_8h_source.html#l00111)
uses the copy constructor. Removing a member affects only the new set.
Changing a member's value affects every set that refers to that variable.

The Python examples below can run in order in a fresh process with Quickstats
and ROOT installed.

```python
import gc

import ROOT
from quickstats.interface.root import RooArgSet
from quickstats.interface.root.helper import preserve_ownership, take_ownership

mu = ROOT.RooRealVar("mu", "mu", 1.0, 0.0, 5.0)
sigma = ROOT.RooRealVar("sigma", "sigma", 2.0, 0.1, 5.0)
sigma.setConstant(True)
source = ROOT.RooArgSet(mu, sigma)
source.setName("parameters")

working = ROOT.RooArgSet(source)
working.remove(sigma)
assert source.getSize() == 2 and working.getSize() == 1
working.find("mu").setVal(3.0)
assert source.find("mu").getVal() == 3.0
```

Prefer the constructor because Python owned its result in both tested builds.
For `source.Clone()`, `__python_owns__` was `True` on ROOT 6.34.04 and
`False` on ROOT 6.40.02. The constructor defaults to an empty name. Use
`ROOT.RooArgSet(source, source.GetName())` when a caller relies on the name.
This advice is specific to `RooArgSet`. Cloning a dataset or a fit result has
different semantics.

For a fit retry, a shallow copy would track the changing parameters. A
[snapshot](https://root.cern.ch/doc/v640/classRooAbsCollection.html) owns
copies of its members. The default deep snapshot also copies their external
dependencies. Use `snapshot(False)` only when the original dependencies will
outlive the snapshot.

```python
saved = take_ownership(source.snapshot())
mu.setVal(4.0)
assert saved.find("mu").getVal() == 3.0
source.assignValueOnly(saved)
assert mu.getVal() == 3.0
del saved
```

Two ownership flags answer different questions. `working.__python_owns__`
describes who deletes the C++ set. `working.isOwning()` describes whether
the set deletes its members. In the example they are `True` and `False`,
respectively. Keep `mu` and `sigma` alive. For workspace variables, keep
the workspace alive.

A [RooArgSet](https://root.cern.ch/doc/v640/classRooArgSet.html) has one
ownership policy for its contents. `add` borrows, `addOwned` transfers
ownership and `addClone` stores an owned copy. Avoid adding members from
a temporary owning snapshot with `destination.add(source.snapshot())`.
The destination would borrow objects whose owner can disappear. Retain the
snapshot or use an owning destination with `addClone` where copying the
members is appropriate. The same issue arises when renaming snapshot
variables. Quickstats keeps Python references to the renamed clones for as
long as the set or the destination workspace borrows them.

## Iterating without retaining a set

On ROOT 6.34.04, iterating directly over a temporary `RooArgSet` could keep
its Python proxy alive after the loop. This also affected comprehensions and
loops inside the NumPy dataset reader. Even a loop that only reads names
could retain one set per fit.

```python
def parameter_names(args):
    return [arg.GetName() for arg in args.get()]


assert parameter_names(working) == ["mu"]
```

`RooAbsCollection.get()` exposes the underlying vector of argument pointers.
Keep the source collection alive for the entire traversal. To change membership,
collect the names to remove first, then modify the set in a separate loop.
Changing the collection during iteration can invalidate the iterator.
If a library iterates its input internally and accepts a list, pass
`list(args.get())`. This copies the references and keeps the same variables.

Check the receiver before using `.get()`. For example, `dataset.get(i)`
accesses a data row. For the linked list returned
by `ws.getSnapshots()`, use `RooWorkspace.iter_snapshots(ws)`, which reads
entries by index with `At(i)`. Use `RooWorkspace.iter_components(ws, class_name)`
to filter components in C++ before visiting them in Python. These helpers
yield borrowed objects.

## Choosing an owner in Python

[PyROOT's ownership flag](https://root.cern.ch/manual/python/) controls whether
destroying a proxy deletes its C++ object. Setting the flag neither copies the
object nor keeps another owner alive. If nobody deletes an allocation it leaks.
If two owners delete it, the process can crash.

### Take ownership of a fresh result

`take_ownership(obj)` calls `ROOT.SetOwnership(obj, True)` and returns the
same proxy. Apply it immediately to a result the caller must delete, before
validation or any other operation that can raise.

```python
x = ROOT.RooRealVar("x", "x", -10.0, 10.0)
pdf = ROOT.RooGaussian("g", "g", x, mu, sigma)
variables = take_ownership(pdf.getVariables())
selected = take_ownership(variables.selectCommon(working))
assert selected.find("mu")
```

Check the **exact overload**. The allocating forms of `getVariables()`,
`getParameters(...)`, `getObservables(...)`, `selectCommon(...)` and
`snapshot()` return new containers. An overload such as
`source.snapshot(output)` fills an existing container. Its return value is
a status. A lookup such as `ws.var(name)`, `ws.set(name)`, `ws.data(name)`
or `args.find(name)` returns a borrowed object. Adopting one can leave its
owner with a dangling pointer.

### Preserve ownership across a borrowing call

Some PyROOT builds infer an ownership transfer when a function accepts a
mutable pointer. `RooStats::RemoveConstantParameters(RooArgSet*)` changes the
set's membership but leaves deletion to its original owner. Quickstats provides
a wrapper for that operation.

```python
floating = ROOT.RooArgSet(source)
RooArgSet.remove_constant_parameters(floating)
assert parameter_names(floating) == ["mu"]

# Equivalent when calling RooStats directly.
other = ROOT.RooArgSet(source)
before = other.__python_owns__
with preserve_ownership(other):
    ROOT.RooStats.RemoveConstantParameters(other)
assert other.__python_owns__ == before
```

`preserve_ownership` restores the incoming flag in a `finally` block, including
when it was `False`. Always setting the flag to `True` afterwards would
incorrectly adopt a borrowed input. The same precaution applies when adding
borrowed commands to a `RooLinkedList` for NLL construction. Keep the commands
alive until `createNLL` has finished using them.

### Distinguish copying from transfer

- **Dataset import.** `ExtendedModel.generate_toys` owns each generated dataset
  through its Python proxy. Importing it into the workspace creates a separate
  copy. The original must still be released, including when a duplicate name
  prevents import. A caller can keep an unimported toy after dropping the model.
- **Dataset splitting.** Prefer `quickstats.interface.root.RooAbsData.split`.
  The native call returned a list of non-owned datasets on ROOT 6.34.04
  and a vector of unique pointers on ROOT 6.40.02. The wrapper releases each
  dataset from its smart pointer when present before giving Python ownership.
  Adopting a pointer while a smart pointer still owns it risks double deletion.
- **Distribution transfer.** `RooStats::HypoTestResult` takes ownership of the
  distributions passed to `SetNullDistribution` and `SetAltDistribution`.
  Quickstats gives Python ownership of the cloned result and calls
  `ROOT.SetOwnership(distribution, False)` after each successful setter.
  Restoring Python ownership here could free a distribution before a later merge.
  Disowning the result itself would leak the result and its distributions.

## Keeping parent objects alive

- **Workspace reads.** For a freshly opened file, the Quickstats helper
  `RooWorkspace.read_from_file(file, name)` validates the result and gives
  Python ownership of the new workspace. Closing the file alone can leave
  that workspace allocated. Preserve the owner of a caller-supplied workspace.
- **Model configurations.** `RooWorkspace.create_model_config(ws, name)` uses
  `SetWS` and keeps the workspace alive. The pointer-taking constructor could
  disown the workspace on ROOT 6.34.04. Keeping the third tuple element of
  `ExtendedModel.load_ws(path)` keeps both the workspace and file alive.
  ROOT 6.34 can need the file to resolve the workspace reference. For a
  configuration obtained via `model.model_config`, keep the model alive.
- **Negative log-likelihood (NLL).** `ExtendedMinimizer.create_nll` retains the
  workspace behind a workspace-backed PDF. Keep separately supplied data and
  other borrowed inputs alive for as long as the NLL needs them.
- **Trees.** Use `TFile.get_tree_names(path)` for names. Use
  `TFile.get_trees(file)` or `TFile.iter_tree_items(file)` while the file
  is open. The file owns the trees.

Tree discovery checks the class of the latest key cycle before reading its
payload. Calling `file.Get(name)` on every key can deserialize an unrelated
workspace. An older tree key can also share its name with a newer workspace.
The newest cycle is the one a lookup by bare name will read.

## Ownership and copying in C++

### Scope allocating results with `ensureUnique`

Depending on the ROOT build, `RooFit::OwningPtr<T>` can be a raw pointer or
a `std::unique_ptr<T>`. In `quickstats/macros/QuickStatsCore/RooFitExt.cxx`,
the local `ensureUnique` overloads wrap a caller-owned raw result or move an
existing unique pointer. Both forms give the allocation a scope-bound owner.

The following example assumes the helper is in scope. The returned list
borrows the original arguments from the model.

```cpp
RooArgList findNuisances(const RooArgSet& pdfs, const RooArgSet& nuisances) {
    RooArgList result;
    for (const auto* pdf : pdfs) {
        auto matches = ensureUnique(pdf->getObservables(nuisances));
        if (matches->size() != 1) {
            throw std::runtime_error("Expected one nuisance parameter");
        }
        result.add(*matches->first());
    }
    return result;
}
```

Each temporary set is destroyed at the end of its iteration or during exception
unwinding. In `pairConstraints` there are two such lookups per constraint, one
for the nuisance and one for the global observable. A failure in the second
lookup must also release the first set. Never wrap a borrowed pointer such as
`matches->first()` in `ensureUnique`.

### Express read-only access and avoid unnecessary copies

```cpp
bool containsAny(const RooArgSet* args, const std::vector<std::string>& names) {
    if (!args) {
        return false;
    }
    for (const auto& name : names) {
        if (args->find(name.c_str())) {
            return true;
        }
    }
    return false;
}
```

- **Pointer to const.** Prefer `const RooArgSet* args` when a helper only
  reads the set. This prevents changes to the collection through that pointer
  and avoids the mutable-pointer ownership heuristic in affected PyROOT builds.
  `RooArgSet* const args` only prevents reassigning the local pointer. Neither
  spelling defines who deletes the set or makes every member immutable.
  Use `const RooArgSet&` for a required read-only argument when the interface
  permits it. Keep mutable access for genuine output parameters.
- **Loop by reference.** `const auto& name` reads the existing string.
  `const auto name` copies it and may allocate a buffer on each iteration.
  These copies normally die at the end of the iteration. This is allocation
  overhead, separate from a leak. When a collection yields pointers,
  `const auto* pdf` copies only a pointer and gives read-only access to the
  pointed-to object. A reference to the pointer usually saves little.

## Checking a suspected leak

Use a fresh process for each comparison. Run `quickstats compile` after
changing compiled code or ROOT environments. Warm up the workload once,
release its results, then repeat it with the same inputs. Compare counts
after each call, keeping the same parent objects alive throughout.

This example uses `source` and `parameter_names` from the earlier examples to
count extra native sets after five shallow copies. Run it in a disposable
process. ROOT object statistics are process-wide and add overhead.

```python
ROOT.TObject.SetObjectStat(True)


def live_sets():
    gc.collect()
    ROOT.gObjectTable.UpdateInstCount()
    return ROOT.RooArgSet.Class().GetInstanceCount()


def read_names():
    temporary = ROOT.RooArgSet(source)
    return parameter_names(temporary)


read_names()
baseline = live_sets()
for _ in range(5):
    read_names()
print(live_sets() - baseline)  # Expect zero extra sets.
```

The following observations came from isolated PyROOT runs with a two-variable
set. They describe the tested bindings. Recheck them after a ROOT upgrade.

| Probe | ROOT 6.34.04 | ROOT 6.40.02 |
|---|---:|---:|
| Extra sets after dropping five `ROOT.RooArgSet(source)` copies | 0 | 0 |
| Extra sets after dropping five unmodified `source.Clone()` results | 0 | 5 |
| Extra sets after directly iterating five temporary sets | 5 | 0 |
| Extra sets after iterating their `.get()` vectors | 0 | 0 |

A weak reference tracks a Python proxy. A disowned C++ object can survive
even when that proxy is gone. Neither `del` nor `gc.collect()` can recover an
allocation that no owner will delete. For an individual native object, the
`native_ref` helper in `tests/test_extended_model_workspace.py` creates a
`ROOT.TRef` and restores the original ownership flag because constructing
the observer can itself change ownership.

Check both sides of the lifetime contract. A retained result must still
work after its creator goes away, and a discarded result must be destroyed.
Include failed lookups and duplicate imports. Compare fit statuses, NLL
values and generated data as well as object counts. A one-time rise from
library initialization or allocator caching can leave resident memory high
even after all temporary objects have been released.
