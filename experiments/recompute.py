"""Recompute every bound of the paper from the certificates, with the programs of one commit.

The bounds are written to a new directory (default data/new) with the layout of data/: bounds_b,
graph_b, bounds_a, bounds_p, bounds_q, bloch_p.  Every task is one call of a program of stokes/ for one disc
(or a few intervals of the Bloch covering), so the work can be stopped at any time and continued by
calling the script again: finished tasks are recognized by their output files.  At most --jobs tasks
run at once, at low priority, and no new task is started after --hours.

The programs do not run from the working tree.  At the first call the directory stokes/ of the commit
HEAD is copied to <out>/src/<hash>/ with git archive, where <hash> is the git hash of that directory,
and every task runs there.  A later call uses the same copy and refuses to continue if stokes/ at HEAD
has another hash.  The commit and the hash are passed to the programs in the environment variable
STOKES_CODE, which they write into every output file, and are recorded with every task in
<out>/tasks.jsonl.  A lock file allows one running instance per output directory.

After the bounds the script runs the analysis programs on the new bounds, with the options that make
them fail unless the result is the statement of the theorems.  The intervals of the Bloch covering are
those of the covering runs, data/bloch_p/cover_*.jsonl (same centers, radii, exponents and first guesses
of the eigenvalue at the center), verified again with `bloch_run redo`.  The script ends with a nonzero exit status if a task failed, a disc was not verified,
or the output of an analysis is not a verified one.

Every call writes a record "start" to <out>/tasks.jsonl with the checksum of this script, the versions
of Python, numpy and python-flint, the compiler, and the checksums of the compiled kernel in the
copy, after checking that the copy still equals stokes/ of the commit.  For every analysis task
(analyze, anti_analyze, graph summary, bloch chain, bloch check) the record of the task holds the
checksum of its output and one checksum of all its input files.  An analysis counts as done only if
its last record has exit status 0 and these checksums are those of the present files, so an analysis
that failed, or whose inputs changed afterwards, runs again.  The record of every task that computes
bounds holds the checksums of the files it wrote.  check_analysis(out) returns what is wrong with the
analysis outputs of a directory and with the bound files that the analyses read: each of them needs a
record with exit status 0 of the task that writes it and has to have the recorded checksum.  A file
in the directories of the bounds that no task of this script writes is reported as well, since the
programs would read it if they ran again.  paper/make_tables.py calls it.

The records of the run whose output is stored in data/ were written before the checksums of the bound
files were recorded.  For such a directory the checksums are read from <out>/outputs.sha256, which
`--checksums` writes from the present files, after checking that every file has its record, carries the
stamp of the commit of the run, and is covered by the checksum of the inputs of an analysis record.

    python experiments/recompute.py [--out data/new] [--jobs 2] [--hours 3] [--stages disc_b,odd_b,...]
    python experiments/recompute.py --out data --checksums
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
STAGES = ("disc_b,graph_b,func_b,odd_b,anti_b,analysis_b,disc_p,disc_q,bloch,bloch_check,"
          "disc_a,func_a,odd_a,anti_a,analysis_a")


def indices(certdir):
    return sorted(int(f[5:9]) for f in os.listdir(certdir) if f.startswith("disc_") and f.endswith(".json.gz"))


def ok_disc(bdir, i):
    f = os.path.join(bdir, f"disc_{i:04d}.json")
    return os.path.exists(f) and json.load(open(f))["ok"]


def n_lines(path):
    return sum(1 for _ in open(path)) if os.path.exists(path) else 0


def tasks(out, stages):
    """List of (stage, name, command, done, ready) in the order in which they should run.  All paths
    are absolute, because the programs run in the copy of the commit."""
    T = []
    data = os.path.join(ROOT, "data")
    exists = os.path.exists
    for ch, first, last, extra, nz in (("b", 0, 10 ** 9, [], 10), ("p", 0, 5, ["--N", "640"], None),
                                       ("q", 4, 5, ["--N", "900"], None), ("a", 0, 99, [], 6)):
        certs, bd = os.path.join(data, f"certs_{ch}"), os.path.join(out, f"bounds_{ch}")
        idx = [i for i in indices(certs) if first <= i <= last]
        for i in idx:
            T.append((f"disc_{ch}", f"disc_{ch} {i}",
                      [PY, "-m", "stokes.verify_chain", certs, bd, "--first", str(i), "--last", str(i)] + extra,
                      os.path.join(bd, f"disc_{i:04d}.json"), lambda: True))
        if ch in "pq":
            continue
        if ch == "b":
            gd = os.path.join(out, "graph_b")
            for i in idx:
                T.append(("graph_b", f"graph_b {i}",
                          [PY, "-m", "stokes.graph", "run", certs, bd, gd, "--first", str(i), "--last", str(i)],
                          os.path.join(gd, f"disc_{i:04d}.json"), lambda bd=bd, i=i: ok_disc(bd, i)))
        T.append((f"func_{ch}", f"func_{ch}", [PY, "-m", "stokes.functionals", certs, bd],
                  lambda bd=bd, idx=idx: all(exists(os.path.join(bd, f"func_{i:04d}.json"))
                                             for i in idx if ok_disc(bd, i)),
                  lambda bd=bd, idx=idx: all(exists(os.path.join(bd, f"disc_{i:04d}.json")) for i in idx)))
        for i in idx:
            T.append((f"odd_{ch}", f"odd_{ch} {i}",
                      [PY, "-m", "stokes.odd", certs, bd, "--first", str(i), "--last", str(i)],
                      os.path.join(bd, f"odd_{i:04d}.json"), lambda bd=bd, i=i: ok_disc(bd, i)))
        for i in idx:
            for sec in "eo":
                T.append((f"anti_{ch}", f"anti_{ch} {i} {sec}",
                          [PY, "-m", "stokes.anti", certs, bd, "--sector", sec, "--first", str(i), "--last", str(i)],
                          os.path.join(bd, f"ap{sec}_{i:04d}.json"), lambda bd=bd, i=i: ok_disc(bd, i)))
        # the analysis of the chain, with the statement of the theorems as a condition
        have = lambda kinds, bd=bd, idx=idx: all(exists(os.path.join(bd, f"{k}_{i:04d}.json"))
                                                 for k in kinds for i in idx)
        summ, anti = os.path.join(out, f"summary_{ch}.json"), os.path.join(out, f"anti_{ch}.json")
        lastopt = ["--last", str(idx[-1])]
        T.append((f"analysis_{ch}", f"analyze_{ch}",
                  [PY, "-m", "stokes.analyze", certs, bd, "--out", summ, "--folds", str(nz)] + lastopt,
                  summ, lambda have=have: have(("disc", "func", "odd"))))
        T.append((f"analysis_{ch}", f"anti_analyze_{ch}",
                  [PY, "-m", "stokes.anti_analyze", certs, bd, "--summary", summ, "--out", anti,
                   "--zeros", str(nz)] + lastopt,
                  anti, lambda have=have, summ=summ: exists(summ) and have(("ape", "apo"))))
        if ch == "b":
            gs = os.path.join(out, "graph_b.json")
            T.append(("analysis_b", "graph_summary_b",
                      [PY, "-m", "stokes.graph", "summary", gd, gs, "--bounds", bd],
                      gs, lambda gd=gd, idx=idx: all(exists(os.path.join(gd, f"disc_{i:04d}.json")) for i in idx)))
    # Bloch perturbations: the disc at small heights, then the stored intervals again
    B = os.path.join(out, "bloch_p")
    bp, bq = os.path.join(out, "bounds_p"), os.path.join(out, "bounds_q")
    cp, cq = os.path.join(data, "certs_p"), os.path.join(data, "certs_q")
    p_ready = lambda: all(ok_disc(bp, i) for i in range(6))
    q_ready = lambda: all(ok_disc(bq, i) for i in (4, 5))
    T.append(("bloch", "bloch small", [PY, "-m", "stokes.bloch_run", "small", cp, bp, B],
              os.path.join(B, "small.json"), p_ready))
    pairs = []
    for tag, certs, bd, ready in (("_a", cp, bp, p_ready), ("_b", cp, bp, p_ready), ("_c", cq, bq, q_ready)):
        # the intervals and the first guesses of the eigenvalue are those of the covering runs
        old = os.path.join(data, "bloch_p", f"cover{tag}.jsonl")
        new = os.path.join(B, f"pairs{tag}.jsonl")
        pairs.append((new, n_lines(old)))
        T.append(("bloch", f"bloch redo{tag}",
                  [PY, "-m", "stokes.bloch_run", "redo", certs, bd, B, "--intervals", old, "--tag", tag,
                   "--count", "2"], pairs[-1], ready))
    chain = os.path.join(B, "chain.json")
    T.append(("bloch_check", "bloch chain", [PY, "-m", "stokes.bloch_run", "chain", cp, bp, B, "--also", cq, bq],
              chain, lambda: p_ready() and q_ready()))
    summ_b = os.path.join(out, "summary_b.json")
    T.append(("bloch_check", "bloch check",
              [PY, "-m", "stokes.bloch_run", "check", cp, bp, B, "--to", "0.81", "--summary", summ_b],
              os.path.join(B, "summary.json"),
              lambda: exists(chain) and exists(summ_b) and exists(os.path.join(B, "small.json"))
              and all(n_lines(f) >= n for f, n in pairs)))
    io = analysis_io(out)
    T = [(st, name, cmd, (lambda name=name: exists(io[name][0]) and not check_analysis(out, only=name))
          if name in io else done, ready) for st, name, cmd, done, ready in T]
    order = {s: k for k, s in enumerate(stages)}
    T = [t for t in T if t[0] in order]
    T.sort(key=lambda t: order[t[0]])
    return T


_sums = {}                                         # path -> (mtime, size, sha256)


def file_sha256(path):
    st = os.stat(path)
    c = _sums.get(path)
    if c is None or c[:2] != (st.st_mtime_ns, st.st_size):
        with open(path, "rb") as f:
            c = (st.st_mtime_ns, st.st_size, hashlib.sha256(f.read()).hexdigest())
        _sums[path] = c
    return c[2]


def combined(paths, out):
    """One checksum for a list of files below out: of the lines "<relative path> <sha256>", sorted."""
    lines = sorted(os.path.relpath(f, out) + " " + (file_sha256(f) if os.path.exists(f) else "missing")
                   for f in paths)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def discs(ch, first, last):
    """The discs of a chain between two indices, from the list of checksums (the certificates need not
    be present)."""
    names = [line.split()[1] for line in open(os.path.join(ROOT, "data", "certs.sha256")) if line.strip()]
    idx = sorted(int(os.path.basename(f)[5:9]) for f in names if f.startswith(f"data/certs_{ch}/"))
    return [i for i in idx if first <= i <= last]


def bound_io(out):
    """For every task that computes bounds the files of out that it writes."""
    io = {}
    for ch, first, last in (("b", 0, 10 ** 9), ("p", 0, 5), ("q", 4, 5), ("a", 0, 99)):
        idx = discs(ch, first, last)
        bd = os.path.join(out, f"bounds_{ch}")
        for i in idx:
            io[f"disc_{ch} {i}"] = [os.path.join(bd, f"disc_{i:04d}.json")]
        if ch in "pq":
            continue
        io[f"func_{ch}"] = [os.path.join(bd, f"func_{i:04d}.json") for i in idx]
        for i in idx:
            if ch == "b":
                io[f"graph_b {i}"] = [os.path.join(out, "graph_b", f"disc_{i:04d}.json")]
            io[f"odd_{ch} {i}"] = [os.path.join(bd, f"odd_{i:04d}.json")]
            for sec in "eo":
                io[f"anti_{ch} {i} {sec}"] = [os.path.join(bd, f"ap{sec}_{i:04d}.json")]
    B = os.path.join(out, "bloch_p")
    io["bloch small"] = [os.path.join(B, "small.json")]
    for tag in ("_a", "_b", "_c"):
        io[f"bloch redo{tag}"] = [os.path.join(B, f"pairs{tag}.jsonl")]
    return io


def analysis_io(out):
    """For every analysis task its output file and the files of out that it reads."""
    io = {}
    for ch, first, last in (("b", 0, 10 ** 9), ("a", 0, 99)):
        idx = discs(ch, first, last)
        bd = os.path.join(out, f"bounds_{ch}")
        files = lambda kinds, bd=bd, idx=idx: [os.path.join(bd, f"{k}_{i:04d}.json") for k in kinds for i in idx]
        summ = os.path.join(out, f"summary_{ch}.json")
        io[f"analyze_{ch}"] = (summ, files(("disc", "func", "odd")))
        io[f"anti_analyze_{ch}"] = (os.path.join(out, f"anti_{ch}.json"),
                                    files(("disc", "func", "odd", "ape", "apo")) + [summ])
        if ch == "b":
            gd = os.path.join(out, "graph_b")
            io["graph_summary_b"] = (os.path.join(out, "graph_b.json"),
                                     [os.path.join(gd, f"disc_{i:04d}.json") for i in idx] + files(("disc",)))
    B = os.path.join(out, "bloch_p")
    discs_u = ([os.path.join(out, "bounds_p", f"disc_{i:04d}.json") for i in range(6)]
               + [os.path.join(out, "bounds_q", f"disc_{i:04d}.json") for i in (4, 5)])
    io["bloch chain"] = (os.path.join(B, "chain.json"), discs_u)
    io["bloch check"] = (os.path.join(B, "summary.json"),
                         discs_u + [os.path.join(B, f) for f in ("small.json", "pairs_a.jsonl", "pairs_b.jsonl",
                                                                 "pairs_c.jsonl", "chain.json")]
                         + [os.path.join(out, "summary_b.json")])
    return io


# fields of the analysis outputs that have to be true
OK_FIELDS = (("summary_b.json", "odd_verified"), ("summary_a.json", "odd_verified"), ("graph_b.json", "ok"),
             (os.path.join("bloch_p", "summary.json"), "ok"), (os.path.join("bloch_p", "small.json"), "ok"))


def last_records(out):
    recs = {}
    path = os.path.join(out, "tasks.jsonl")
    if os.path.exists(path):
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                recs[r["task"]] = r                # the last record of a task counts
    return recs


def listed_outputs(out):
    """The checksums of <out>/outputs.sha256, for a run whose records do not hold them: path -> sha256."""
    path, sums = os.path.join(out, "outputs.sha256"), {}
    if os.path.exists(path):
        for line in open(path):
            if line.strip() and not line.startswith("#"):
                h, rel = line.split()
                sums[rel] = h
    return sums


def check_bounds(out, recs, files):
    """What is wrong with the bound files among `files`: each needs a record with exit status 0 of
    the task that writes it and the checksum that this record (or outputs.sha256) holds."""
    writer = {f: name for name, fs in bound_io(out).items() for f in fs}
    listed = listed_outputs(out)
    bad = []
    for f in sorted(set(files)):
        name = writer.get(f)
        if name is None or not os.path.exists(f):  # an analysis output, or missing: reported by the caller
            continue
        rel = os.path.relpath(f, out)
        r = recs.get(name)
        if r is None or r.get("returncode") != 0:
            bad.append(f"{rel}: no recorded run of '{name}' with exit status 0")
            continue
        want = r["outputs_sha256"].get(rel) if "outputs_sha256" in r else listed.get(rel)
        if want is None:
            bad.append(f"{rel}: no checksum of this output of '{name}' is recorded")
        elif want != file_sha256(f):
            bad.append(f"{rel}: not the output of the recorded run of '{name}'")
    return bad


# files of bloch_p that no task writes: the intervals of the covering runs (inputs of `redo`) and the
# record of the construction
OTHER_FILES = ("cover_a.jsonl", "cover_b.jsonl", "cover_c.jsonl", "run.json")


def stray_files(out):
    """Files in the directories of the bounds (bounds_*, graph_*, bloch_p) that are neither the output
    of a task of this script nor one of OTHER_FILES.  Names that begin with a dot are not looked at."""
    known = {f for fs in bound_io(out).values() for f in fs} | {o for o, _ in analysis_io(out).values()}
    known |= {os.path.join(out, "bloch_p", f) for f in OTHER_FILES}
    bad = []
    for d in sorted(os.listdir(out)):
        full = os.path.join(out, d)
        if os.path.isdir(full) and (d.startswith(("bounds_", "graph_")) or d == "bloch_p"):
            for dp, dn, fn in os.walk(full):
                dn.sort()
                bad += [f"{os.path.relpath(os.path.join(dp, f), out)}: not a file that a task of the recomputation writes"
                        for f in sorted(fn) if not f.startswith(".") and os.path.join(dp, f) not in known]
    return bad


def check_analysis(out, only=None, require=False):
    """What is wrong with the analysis outputs of the directory out: a list of texts, empty if every
    output that exists (every output, with require) was written by a recorded run with exit status
    0 from the present input files, and says that the verification succeeded.  Without `only` the
    bound files that the analyses read are checked as well, see check_bounds, and so is the absence
    of other files in their directories, see stray_files."""
    recs = last_records(out)
    bad = []
    if only is None:
        bad += check_bounds(out, recs, [f for _, inputs in analysis_io(out).values() for f in inputs])
        bad += stray_files(out)
    for name, (output, inputs) in analysis_io(out).items():
        if only is not None and name != only:
            continue
        rel = os.path.relpath(output, out)
        if not os.path.exists(output):
            if require:
                bad.append(f"{rel}: missing")
            continue
        r = recs.get(name)
        if r is None or r.get("returncode") != 0:
            bad.append(f"{rel}: no recorded run of '{name}' with exit status 0")
        elif r.get("output_sha256") != file_sha256(output):
            bad.append(f"{rel}: not the output of the recorded run of '{name}'")
        elif r.get("inputs_sha256") != combined(inputs, out):
            bad.append(f"{rel}: the inputs of '{name}' are not those of the recorded run")
    if only is None:
        for rel, key in OK_FIELDS:
            f = os.path.join(out, rel)
            if os.path.exists(f) and json.load(open(f)).get(key) is not True:
                bad.append(f"{rel}: {key} is not true")
    return bad


def write_checksums(out):
    """Write <out>/outputs.sha256 for a directory whose records hold no checksums of the bound files.
    Nothing is written unless every bound file has a record with exit status 0 of its task, carries
    the stamp of the commit and of stokes/ of that record, and the analyses were recorded with these
    very files as inputs."""
    recs = last_records(out)
    path = os.path.join(out, "outputs.sha256")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    bad, lines = [], []
    for name, files in bound_io(out).items():
        r = recs.get(name)
        if r is None or r.get("returncode") != 0:
            bad.append(f"no recorded run of '{name}' with exit status 0")
            continue
        if "outputs_sha256" in r:
            raise SystemExit(f"the record of '{name}' holds the checksums of its outputs: nothing to write")
        stamp = f"commit {r['commit']} stokes {r['stokes_tree']}"
        for f in files:
            rel = os.path.relpath(f, out)
            if not os.path.exists(f):
                bad.append(f"{rel}: missing")
                continue
            with open(f) as fh:
                parts = [json.loads(x) for x in fh if x.strip()] if f.endswith(".jsonl") else [json.load(fh)]
            if not parts or any(x.get("code") != stamp for x in parts):
                bad.append(f"{rel}: not stamped with '{stamp}'")
            lines.append(f"{file_sha256(f)}  {rel}")
    # the inputs of the analyses are these files, by the checksums recorded when the analyses ran
    bad += [b for b in check_analysis(out, require=True) if "checksum of this output" not in b]
    if bad:
        raise SystemExit("not written: " + "; ".join(bad))
    with open(path, "w") as f:
        f.write("# Checksums of the files with bounds, relative to this directory.  Written by\n"
                "# `experiments/recompute.py --checksums` on " + time.strftime("%Y-%m-%d") + ", after the run, from the files that the\n"
                "# records of tasks.jsonl describe: the records of this run do not hold these checksums.\n")
        f.write("\n".join(sorted(lines, key=lambda x: x.split()[1])) + "\n")
    bad = check_analysis(out, require=True)
    if bad:
        raise SystemExit("written, but the check fails: " + "; ".join(bad))
    print(f"{len(lines)} checksums written to {path}")


def is_done(done):
    if callable(done):
        return done()
    if isinstance(done, tuple):                    # a file of JSON lines with a required number of lines
        return n_lines(done[0]) >= done[1]
    return os.path.exists(done)


def progress(done):
    """A number that grows when a task with several steps advances."""
    return n_lines(done[0]) if isinstance(done, tuple) else 0


def git(*args):
    return subprocess.run(["git"] + list(args), capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()


def snapshot(out):
    """The copy of stokes/ at HEAD in which the tasks run: (directory, commit, hash of stokes/)."""
    commit, tree = git("rev-parse", "HEAD"), git("rev-parse", "HEAD:stokes")
    rec = os.path.join(out, "code.json")
    if os.path.exists(rec):
        first = json.load(open(rec))
        if first["stokes_tree"] != tree:
            raise SystemExit(f"{out} was computed with stokes/ {first['stokes_tree']} (commit {first['commit']}), "
                             f"HEAD has {tree}: use another output directory")
        commit = first["commit"]                   # later commits with the same stokes/ keep the first stamp
    else:
        with open(rec, "w") as f:
            json.dump(dict(commit=commit, stokes_tree=tree), f)
    src = os.path.join(out, "src", tree)
    if not os.path.exists(os.path.join(src, "stokes", "__init__.py")):
        os.makedirs(src, exist_ok=True)
        ar = subprocess.run(["git", "archive", commit, "stokes"], capture_output=True, check=True, cwd=ROOT).stdout
        subprocess.run(["tar", "-x", "-C", src], input=ar, check=True)
    return src, commit, tree


def check_copy(src, commit):
    """Stops unless the files of the copy are those of stokes/ in the commit and nothing else is there
    except compiled files.  Returns the checksums of the compiled kernel libraries."""
    listed = {}
    for line in git("ls-tree", "-r", commit, "stokes").splitlines():
        meta, path = line.split("\t")
        listed[path] = meta.split()[2]
    for path, blob in listed.items():
        h = subprocess.run(["git", "hash-object", os.path.join(src, path)], capture_output=True, text=True,
                           check=True).stdout.strip()
        if h != blob:
            raise SystemExit(f"{os.path.join(src, path)} differs from the commit {commit}")
    libs = {}
    for d, dirs, files in os.walk(os.path.join(src, "stokes")):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        for f in files:
            rel = os.path.relpath(os.path.join(d, f), src)
            if f.startswith("_kernel_") and f.endswith(".so"):
                libs[f] = file_sha256(os.path.join(d, f))
            elif rel not in listed:
                raise SystemExit(f"{os.path.join(src, rel)} is not a file of the commit {commit}")
    return libs


def versions():
    import flint
    import numpy
    try:
        cc = subprocess.run([os.environ.get("STOKES_CC", "cc"), "--version"], capture_output=True,
                            text=True).stdout.splitlines()[0]
    except Exception:
        cc = "unknown"
    return dict(python=platform.python_version(), numpy=numpy.__version__, flint=flint.__version__, compiler=cc,
                machine=platform.machine(), system=platform.platform())


def lock(out):
    """One running instance per output directory."""
    path = os.path.join(out, "lock")
    if os.path.exists(path):
        pid = int(open(path).read().strip() or 0)
        try:
            os.kill(pid, 0)
            raise SystemExit(f"another instance (process {pid}) is working on {out}")
        except (ProcessLookupError, ValueError, OverflowError):
            os.remove(path)                        # left behind by a process that no longer exists
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return path


def unverified(out):
    """Bound files in the output directory that record a failed verification."""
    bad = []
    for d in sorted(os.listdir(out)):
        full = os.path.join(out, d)
        if d.startswith(("bounds_", "graph_")) and os.path.isdir(full):
            for f in sorted(os.listdir(full)):
                if f.endswith(".json") and json.load(open(os.path.join(full, f))).get("ok") is not True \
                        and not f.startswith("func_"):
                    bad.append(os.path.join(d, f))
    return bad + check_analysis(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="data/new")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--stages", default=STAGES)
    ap.add_argument("--checksums", action="store_true",
                    help="run nothing and write <out>/outputs.sha256 from the present bound files")
    a = ap.parse_args()
    out = os.path.abspath(os.path.join(ROOT, a.out))
    if a.checksums:
        return write_checksums(out)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    lockfile = lock(out)
    try:
        code = run(a, out)
    finally:
        os.remove(lockfile)
    sys.exit(code)


def run(a, out):
    src, commit, tree = snapshot(out)
    # build the kernel once, so that all tasks load one file, and record its checksum
    subprocess.run([PY, "-c", "from stokes import kernel; kernel.ident()"], check=True, cwd=src,
                   env=dict(os.environ, PYTHONPATH=src))
    libs = check_copy(src, commit)
    if len(libs) != 1:
        raise SystemExit(f"{len(libs)} compiled kernels in {src}: remove those that are not in use")
    tasklog = os.path.join(out, "tasks.jsonl")
    with open(tasklog, "a") as f:
        f.write(json.dumps(dict(task="start", commit=commit, stokes_tree=tree,
                                runner_sha256=file_sha256(os.path.abspath(__file__)), kernel_libraries=libs,
                                started=time.strftime("%Y-%m-%d %H:%M:%S"), **versions())) + "\n")
    io, bio = analysis_io(out), bound_io(out)
    env = dict(os.environ, PYTHONPATH=src, VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1",
               STOKES_CODE=f"commit {commit} stokes {tree}")
    t_start = time.time()
    running = {}               # name -> (process, stage, start time, log handle, done, progress, command, inputs)
    failed = set()                                 # tasks that ended without their output in this call
    while True:
        for name, (p, stage, t0, fh, done, before, cmd, inputs) in list(running.items()):
            if p.poll() is not None:
                fh.close()
                del running[name]
                rec = dict(task=name, commit=commit, stokes_tree=tree, returncode=p.returncode,
                           seconds=round(time.time() - t0, 1), finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                           command=[os.path.relpath(c, ROOT) if os.path.isabs(c) else c for c in cmd])
                if name in io:                     # an analysis: tie the output to the inputs it read
                    output = io[name][0]
                    rec.update(output=os.path.relpath(output, out), inputs_sha256=inputs, n_inputs=len(io[name][1]),
                               output_sha256=file_sha256(output) if os.path.exists(output) else None)
                else:                              # bounds: the checksums of the files that are there now
                    rec.update(outputs_sha256={os.path.relpath(f, out): file_sha256(f)
                                               for f in bio[name] if os.path.exists(f)})
                with open(tasklog, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"{time.strftime('%H:%M:%S')} finished {name} rc={p.returncode} "
                      f"[{time.time() - t0:.0f}s]", flush=True)
                if p.returncode != 0 or (not is_done(done) and progress(done) == before):
                    failed.add(name)               # no output or no progress: do not start it again
        over = time.time() - t_start > a.hours * 3600
        todo = [t for t in tasks(out, a.stages.split(",")) if not is_done(t[3]) and t[1] not in running
                and t[1] not in failed]
        if not over:
            for stage, name, cmd, done, ready in todo:
                if len(running) >= a.jobs:
                    break
                if not ready():
                    continue
                fh = open(os.path.join(out, "logs", stage + ".log"), "a")
                fh.write(f"# {time.strftime('%Y-%m-%d %H:%M:%S')} {name} commit {commit} stokes {tree}\n")
                fh.flush()
                p = subprocess.Popen(["nice", "-n", "10"] + cmd, stdout=fh, stderr=subprocess.STDOUT, env=env,
                                     cwd=src)
                running[name] = (p, stage, time.time(), fh, done, progress(done), cmd,
                                 combined(io[name][1], out) if name in io else None)
        if not running:
            bad = unverified(out)
            print(f"{time.strftime('%H:%M:%S')} stop: {len(todo)} tasks left, {len(failed)} failed in this call, "
                  f"{len(bad)} files that are not verified"
                  + (" (time budget reached)" if over else ""), flush=True)
            if failed:
                print("failed: " + ", ".join(sorted(failed)), flush=True)
            if bad:
                print("not verified: " + ", ".join(bad), flush=True)
            return 1 if failed or bad or (todo and not over) else 0
        time.sleep(5)


if __name__ == "__main__":
    main()
