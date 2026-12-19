# Memory management in PyROOT and RooFit

Repeated fits can release every workspace and still leak a set of parameters
on each call. For every result that crosses the Python and C++ boundary, ask
**who deletes the object** and **what must stay alive while it is used**.
Answer these questions separately for a collection and its members.

For example, a Python proxy can own a temporary `RooArgSet` whose parameters
belong to a workspace. Deleting the set should leave the parameters intact.
Deleting the workspace while using those parameters can leave dangling pointers.

## Recommended conventions

| Task | Quickstats practice |
|---|---|
| Filter or reorder a set | Copy the container with `ROOT.RooArgSet(source)`. |
| Save values for a later fit retry | Keep an owned `snapshot()` until the restore is complete. |
| Combine saved values from several sets | Use `RooArgSet.add_snapshot(target, source)` with a Python-owned target that borrows its members. |
| Receive a fresh allocation that the caller must delete | Use `take_ownership` in Python or `ensureUnique` inside `RooFitExt.cxx`. |
| Pass an object to a borrowing function | Prefer a const input for reads. Use `preserve_ownership` if a mutable pointer can change the proxy's ownership flag. |
| Hand an object to an owning C++ setter | Release Python ownership only after the setter succeeds. |

### Traversing collections in Python

Keep the source collections and the owners of their members alive throughout
the traversal. Use `RooArgSet.iter_args(args)` in repeated fits and scans.

| Task | Pattern |
|---|---|
| Require exactly one argument and keep its original Python proxy | `arg = RooArgSet.get_single(args)` |
| Unpack one argument when only the C++ object matters | `(arg,) = args.get()` |
| Read the first available argument even if there are several | `arg = args.first()` and check for a null pointer if the set can be empty. |
| Traverse a set repeatedly | `for arg in RooArgSet.iter_args(args):` |
| Read a collection once | `for arg in args.get():` |
| Read two aligned collections together | `for a, b in zip(left.get(), right.get()):` |
| Read a variable number of aligned collections | `rows = zip(*(args.get() for args in argsets))` |
| Remove members while traversing the original selection | Iterate over `list(args.get())` and remove from `args`. |
| Call a reader that iterates its input and accepts a list | Pass `list(args.get())` before any preprocessing. |
| Avoid creating a C++ iterator | Use `for i in range(args.getSize()):` and read `args[i]`. |

Both `RooArgSet.get_single(args)` and `(arg,) = args.get()` raise `ValueError`
for an empty set or multiple arguments. The Quickstats helper checks the size
before calling `first()` and reports the actual count. On ROOT 6.34.04 and
6.40.02, unpacking returned a different Python proxy for the same C++ object.
Neither operation transfers ownership. If the set owns its members, keep the
set alive while using the result.

`zip` pairs members by position and stops at the shortest input. Use
`strict=True` to catch unequal lengths. A `RooArgSet` has no guaranteed
iteration order, so equal lengths alone cannot establish a pairing. For
independently built sets, look up corresponding members by name when they
share names, or use an explicit mapping.

### Adding members to a RooArgSet in C++

| Intent | Call | Who deletes the stored object after success? |
|---|---|---|
| Borrow an existing parameter | `out->add(*param)` | Its original owner |
| Transfer an existing heap allocation | `out->addOwned(*param)` | `out` owns the original |
| Save an independent copy | `out->addClone(*param)` | `out` owns the clone. The original keeps its owner. |

Use `addOwned` only when the caller can transfer ownership. Never transfer
a stack variable or a workspace-owned parameter. For a range change, call
`before->addClone(*param)` before changing the bound and
`after->addClone(*param)` afterwards. Borrowing the same parameter twice
would show the updated bound in both sets.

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
arg = RooArgSet.get_single(working)
assert arg is mu
arg.setVal(3.0)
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

A [RooArgSet](https://root.cern.ch/doc/v640/classRooArgSet.html) either owns
all its members or borrows all of them. Start with an empty set when
switching ownership policies. Avoid adding members from
a temporary owning snapshot with `destination.add(source.snapshot())`.
The destination would borrow objects whose owner can disappear. Use
`addClone` for individual copies in an owning set. When renaming snapshot
variables, Quickstats keeps Python references to the renamed clones for as
long as the set or the destination workspace borrows them.

### Adding snapshots to a borrowing set

`RooArgSet.add_snapshot(target, source)` takes a deep snapshot and adds its
members to `target`. Entries with the same name keep their original values.
The target's Python proxy keeps each snapshot that contributed at least one
member, including any dependencies needed by a copied formula.

```python
target = ROOT.RooArgSet()
RooArgSet.add_snapshot(target, working)
mu.setVal(4.0)
RooArgSet.add_snapshot(target, source)
assert target.find("mu").getVal() == 3.0
assert target.find("sigma").getVal() == 2.0
mu.setVal(3.0)
del target
```

The helper raises `ValueError` if the target owns its members or Python does
not own the target. An owning set could delete the same arguments as the
snapshot. A workspace-owned set could outlive the Python proxy holding the
snapshot. Keep the target proxy alive while using its copies, even through
another borrowing set. Removing members does not release retained snapshots.
Use a fresh target for each independent combination.

## Iterating without retaining a set

On ROOT 6.34.04, iterating directly over a temporary `RooArgSet` could keep
its Python proxy alive after the loop. This also affected comprehensions and
loops inside the NumPy dataset reader. Even a loop that only reads names
could retain one set per fit.

Iterating over `args.get()` released the set on both ROOT 6.34.04 and
6.40.02. However, each traversal of that vector triggered type lookups
in cppyy. Native allocation stacks showed Cling retaining buffers for
those lookups even when the count of live sets stayed flat.

For repeated reads, `RooArgSet.iter_args(args)` visits each argument by
index. It keeps the set alive during traversal and leaves ownership of
each argument unchanged. To take a stable list of references in a loop,
use `list(RooArgSet.iter_args(args))` before changing the set.

```python
def parameter_names(args):
    return [arg.GetName() for arg in RooArgSet.iter_args(args)]


assert parameter_names(working) == ["mu"]

selection = ROOT.RooArgSet(source)
members = list(selection.get())
for arg in members:
    if arg.isConstant():
        selection.remove(arg)
assert parameter_names(selection) == ["mu"]
assert source.getSize() == 2

argsets = (working, selection)
rows = zip(*(args.get() for args in argsets), strict=True)
assert [(a.GetName(), b.GetName()) for a, b in rows] == [("mu", "mu")]
```

`RooAbsCollection.get()` exposes the underlying vector of argument pointers.
Changing the collection during traversal can invalidate a live iterator.
`list(selection.get())` copies the references into a separate Python list.
Its membership stays fixed while the example removes `sigma` from the
borrowed selection. The list still refers to the original variables.
If removal can delete an owned member, collect names first and remove them
in a second pass.

The `*` in `zip(*(args.get() for args in argsets))` passes each vector as a
separate argument. With the two sets above this is equivalent to
`zip(working.get(), selection.get())`. Indexed access also avoids direct
set iteration. For an empty set, `range(args.getSize())` performs no lookups.

On ROOT 6.40.02, passing a set directly to the NumPy reader kept the set
alive until the observable proxy was dropped, even after the dataset was
released. Passing a list released the set while the observable was still
in use on both ROOT 6.34.04 and 6.40.02.

The ROOT 6.34.04 Python binding keeps the last normalization set passed to
`pdf.getVal(args)` alive on the PDF proxy. Calling `getVal` with another set
replaces that reference. When checking the legacy Asimov generator, measure
after replacing the normalization set or compare successive calls after warm-up.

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

**Use `take_ownership` when the exact overload gives the caller a new object
to delete.** A method name such as `get...` or a false `__python_owns__` flag
alone cannot tell you who should delete it. Check the C++ signature and the
ownership contract before changing the flag.

| Situation | Example | What to do |
|---|---|---|
| The call returns a new, caller-owned object | `pdf.getObservables(data.get())`, `pdf.getParameters(obs)`, `source.snapshot()` | Wrap the result in `take_ownership(...)` before validation can raise. |
| Python already owns the object | `ROOT.RooArgSet(source)` | No helper is needed. Keep the owners of the borrowed members alive. |
| The call returns a borrowed object | `data.get()`, `ws.var(name)`, `ws.set(name)`, `ws.data(name)`, `args.find(name)` | Leave ownership alone and keep the parent alive. |
| The call fills a supplied object | `source.snapshot(output)` | Keep the existing owner of `output`. The return value is a status. |
| C++ borrows a mutable pointer and PyROOT may change its flag | `ROOT.RooStats.RemoveConstantParameters(args)` | Use `with preserve_ownership(args):` around the call. |
| A directory or smart pointer owns the object | A plot frame attached to a directory, or a dataset held by a unique pointer | Leave it with its owner. To transfer it to Python, detach or release it first. |
| C++ takes ownership of the original object | `result.SetNullDistribution(dist)` | After the setter succeeds, call `ROOT.SetOwnership(dist, False)`. |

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

data = ROOT.RooDataSet("data", "data", ROOT.RooArgSet(x))
observables = take_ownership(pdf.getObservables(data.get()))
assert ROOT.addressof(observables.find("x")) == ROOT.addressof(x)
del observables
assert pdf.dependsOn(x)
```

Here `data.get()` borrows the dataset's row. The allocating
[`getObservables` overload](https://root.cern.ch/doc/v640/classRooAbsArg.html)
returns a new set containing the PDF's original variable. Python deletes the
set when its proxy goes away. The variable keeps its original owner.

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

- **Parameter ranges.** `RooArgSet.expand_parameters_range` preserves the
  caller's ownership of each output set. The set owns the before and after
  snapshots added by `addClone`. Adding a raw clone with `add` would leave
  the clone alive after the set was destroyed. Use empty output sets or
  sets that already own their members.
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

## Repeated binning on a live observable

Each distinct name passed to `RooRealVar.setBinning` can keep another
binning on the variable. Dropping a histogram or an array of bin contents
does not clear those names. On ROOT 6.34.04, `removeRange(name)` reset
the bounds but left the name registered.

Pass edges or a bin count directly to `RooAbsPdf.get_bin_values` or
`RooDataSet.to_RooDataHist`. The PDF evaluator borrows the binnings for
one call. Dataset conversion sets the binning on copies of the axes.
For a binning that needs a name, define it once and pass that name.
To check for growth, compare `set(x.getBinningNames())` after warm-up
and after repeated calls on the same observable.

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
  For example, `RenameWithSuffix` keeps the membership fixed but renames the
  shared arguments in place. Other sets see the new names too.
  Use `const RooArgSet&` for a required read-only argument when the interface
  permits it. Keep mutable access for genuine output parameters.
- **Loop by reference.** `const auto& name` reads the existing string.
  `const auto name` copies it and may allocate a buffer on each iteration.
  These copies normally die at the end of the iteration. This is allocation
  overhead, separate from a leak. When a collection yields pointers,
  `const auto* pdf` copies only a pointer and gives read-only access to the
  pointed-to object. A reference to the pointer usually saves little.

## Numerical results in likelihood scans

A scan needs the minimum NLL, fit status and parameter estimates at each
point. With the built-in minimizer, `likelihood_scan` skips the extra
`RooFitResult` copy. Use `--cache-ws` to export the workspace with its
post-fit snapshot. Custom minimizers retain their usual behavior.

All five modes of `Likelihood.nll_fit` accept two independent options.
Both default to true for standalone fits.

| Needed after the fit | `save_snapshot` | `save_result` |
| --- | --- | --- |
| Numerical summary only | False | False |
| Restore parameters or export the fitted workspace | True | False |
| Inspect covariance or correlations | False | True |
| Restore parameters and inspect fit diagnostics | True | True |

With `save_snapshot=False`, the fit still loads its input snapshots and
leaves existing output snapshots unchanged. Keep snapshots enabled if a
hybrid fit starts its conditional step from the new `uncondFit` snapshot.
With `save_result=False`, the corresponding entry in `likelihood.roofit_result`
is `None` (the entire attribute for nominal fits). The `nofit` mode always
skips minimization and never creates a `RooFitResult`.

When calling `ExtendedMinimizer` directly, `minimize(save_result=False)`
keeps the status and minimum NLL and leaves `fit_result` empty.

## Checking a suspected leak

Start at the call that creates, returns or stores the object. Check the C++
implementation for a copy, a borrowed reference or a transfer of ownership.
Compare `obj.__python_owns__` before and after that call. The flag tells you
whether Python will delete the object. It cannot identify a C++ owner.

| Question | Diagnostic |
|---|---|
| Is Python still holding the proxy? | Use `weakref.ref(obj)`. Drop local references, including loop variables, then run `gc.collect()`. |
| Did a particular C++ object survive? | Use a `ROOT.TRef` for a trackable `TObject`. Check `GetObject()` before calling any method on a borrowed result. |
| Are hidden temporaries accumulating? | Count live objects by class with `ROOT.gObjectTable` before and after a repeat. |
| Who deleted an object too early? | Break on its C++ destructor and inspect the stack. |
| Why is the heap still growing? | Isolate the smallest operation that reproduces the growth and compare Python and native allocation traces. |

### Track one object across the Python and C++ boundary

Save this standalone check as `probe.py`. A new Python-owned workspace with
no other users should lose both its proxy and its native object.

```python
import gc
import weakref

import ROOT

ws = ROOT.RooWorkspace("example")
proxy = weakref.ref(ws)
owned = ws.__python_owns__
native = ROOT.TRef(ws)
ROOT.SetOwnership(ws, owned)
assert owned and native.GetObject()

del ws
gc.collect()
assert proxy() is None
assert not native.GetObject()
```

Creating a `TRef` can change the ownership flag. Restore the saved value
immediately, as `native_ref` in `tests/test_extended_model_workspace.py` does.
If only the proxy disappears, check whether a C++ owner still needs the
object. A borrowed workspace member should survive while the workspace owns
it. A caller-owned allocation with no remaining owner is a leak.

For a retained result, check both ends of its lifetime. For example, keep
the NLL, drop local references to the minimizer and workspace, then verify
the workspace is alive before changing a parameter. The NLL should respond.
Release the NLL and check that both native objects disappear.

For many workspaces, a C++ cleanup listener can record destruction without
holding Python proxies. Register the listener with `gROOT->GetListOfCleanups()`,
set `TObject::kMustCleanup` on each observed object and remove its address
from the tracked set in `RecursiveRemove`. Verify the listener on one known
Python-owned workspace first. Unregister it before destroying it.

### Count live objects across repeated calls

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
| Extra sets after reading their members by index | 0 | 0 |
| Extra sets after building `list(args.get())` for each set | 0 | 0 |
| Extra sets after zipping five pairs of `.get()` vectors | 0 | 0 |

These counts cover the sets themselves. In a separate macOS test, 1,000
traversals of a one-member set with `args.get()` added about 0.44 MiB on
ROOT 6.34.04 and 1.04 MiB on 6.40.02 after warm-up. Indexed traversal
added zero bytes on both builds. The exact byte counts depend on the
allocator and interpreter state.

The regression tests run each workflow in a separate process. From the
checkout root, run all six cases or select the cached scan alone.

```bash
python -m pytest -q tests/test_roofit_lifetimes.py
python -m pytest -q tests/test_roofit_lifetimes.py -k cached_scan
```

Compare fit statuses, NLL values and generated data as well as object counts.
An earlier cached scan matched the reference fits on ROOT 6.34.04 while
retaining six more workspaces per repeat. Include failed lookups and duplicate
imports, where an exception can bypass cleanup.

### Find the deleter with LLDB

On macOS, start the probe under the debugger in the active ROOT environment.

```bash
lldb --no-lldbinit -- "$(command -v python)" probe.py
```

At the LLDB prompt, set a breakpoint before running the script.

```text
breakpoint set -n "RooWorkspace::~RooWorkspace()"
run
bt 10
breakpoint disable 1
continue
```

The breakpoint can stay pending until ROOT loads the RooFit library. On
ROOT 6.40.02 the probe stopped in the destructor with `CPyCppyy::op_dealloc`
on the stack. That identifies Python proxy cleanup as the deletion path.
For a premature deletion, look for the caller that releases the owner.

### Investigate growth with stable object counts

Resident memory can stay high after cleanup. Compare heap bytes in use
after warm-up, then remove one step at a time. For toy generation, compare
reusing a model, rebuilding it without toys and constructing the workspace
alone. Growth in the last case narrows the search to workspace construction.

Use `tracemalloc` snapshots to find growing Python allocations. On macOS,
run a short reproducer with `leaks -quiet -atExit -- python probe.py` to
inspect native allocation stacks. Compare with an otherwise identical
process that skips the suspect operation. Whole-process totals include
ROOT initialization and JIT compilation. Check the stacks and live counts
before attributing a change to a particular call.

An unsuccessful `hasattr` or `getattr` on a cppyy namespace can ask Cling
to parse the name again on every fit. In the likelihood scan, those probes
grew two Clang buffers without increasing the number of live allocations.
Quickstats checks the optional CMS scopes once per interpreter state.
The cache key includes `GetInterpreterStateMarker()` so a declaration
made after a failed lookup can be seen by the next fit.
