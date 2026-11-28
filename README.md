# Turning points and instability of Stokes waves

Programs, certificates, bounds and LaTeX source for the paper
*Turning Points and Instability of Stokes Waves* (Marcos Hernanz, 2026). The PDF is
[paper.pdf](paper.pdf).

Stokes waves are the periodic traveling gravity waves on deep water. Computations indicate that their speed and
energy oscillate with the height and that instabilities appear along the way. The paper proves this with computer
assistance on the part of the primary branch from the flat surface up to the height $H_{\mathrm{end}} = 0.886328009922268$
(crest to trough, for the period $2\pi$), which computations place within a relative distance of
$3.4 \times 10^{-14}$ of the highest wave:

- **Folds.** At positive heights the speed has ten critical points. They are folds, and no other waves of the
  same period bifurcate.
- **Energy.** At positive heights the energy has ten critical points, in alternation with those of the speed.
- **Instability.** Every wave beyond the first maximum of the energy is linearly unstable to perturbations of its
  own period, with at least one real growth rate, counted with multiplicity, for each critical point of the energy
  at a smaller positive height.
- **Period doubling.** Waves of twice the period bifurcate at ten further heights, and every wave beyond the first
  of them is linearly unstable to perturbations of twice its period.
- **Lower waves.** Every wave of positive height at or below this first height is linearly unstable to
  perturbations of a longer period. Hence every wave of positive height on this part of the branch is linearly
  unstable.

The proofs use a conformal change of variable and Newton-Kantorovich arguments on complex discs of the height.

## Layout

| Path           | Contents                                                                                        |
| -------------- | ----------------------------------------------------------------------------------------------- |
| `paper.pdf`    | the paper                                                                                       |
| `paper/`       | LaTeX source of the paper, with the scripts that write its tables and figures from `data/`      |
| `stokes/`      | the programs of the proofs                                                                      |
| `experiments/` | the recomputation of all bounds, tests, and double precision checks that are not part of the proofs |
| `data/`        | the certificates, the bounds, the summaries, and the records and logs of the runs               |

## Setup

Python 3.12 and a C compiler:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
export PYTHONPATH=.
```

The rigorous matrix product `stokes/kernel.c` is compiled on first use with the C compiler of the
system, called as `cc`, or with the compiler named in the environment variable `STOKES_CC`. The
runs of the paper used Apple clang 21 on macOS (arm64), and no other compiler or system was tried.
`experiments/test_kernel.py` tests the compiled product against exact rational arithmetic.

## Checks

Run each command from the repository root, with `.venv/bin/python` as `python`. Times are for a laptop (Apple M4).

| Command | Checks or produces | Time |
| ------- | ------------------ | ---- |
| `shasum -a 256 -c data/certs.sha256` | the 258 certificates are the stored ones | 1 s |
| `(cd data && shasum -a 256 -c outputs.sha256)` | the 1366 bound files of `bounds_*` and `graph_b` are the stored ones. The bound files of `bloch_p` (`small.json`, `pairs_*.jsonl`) are covered by the records of `tasks.jsonl` | 1 s |
| `python paper/make_tables.py --out <dir>` | every bound file and summary that the paper uses is the output of a recorded task that ended without error, with the recorded checksums and code stamps. Writes the tables and numbers of the paper to `<dir>`, and `diff -r <dir> paper/generated` then prints nothing | 1 s |
| `python experiments/test_kernel.py` | the matrix product against exact rational arithmetic | 5 to 10 s |
| `python -m stokes.bloch_run check data/certs_p data/bounds_p data/bloch_p --to 0.81` | reads the stored results of the Bloch stage and checks that the disc at small heights and the 36 verified intervals cover the heights up to 0.81. Writes `data/bloch_p/summary.json` again, with the same content | 10 s |
| `python -m stokes.verify_chain data/certs_b <dir> --first 0 --last 0` | verifies the first disc of the main chain again and writes its bounds to `<dir>`. The printed line contains `ok=True` if the disc verifies (the exit status is 0 in both cases) | 1 to 2 minutes |
| `python experiments/recompute.py --out <dir>` | computes every bound of the paper again from the certificates and runs the analyses, which fail unless the result is the statement of the theorems. The script ends with exit status 0 and a last line that ends with `stop: 0 tasks left, 0 failed in this call, 0 files that are not verified` if everything verifies. It stops after `--hours` (default 3) and continues when called again. `python experiments/compare_bounds.py <dir> data` compares the result with the stored files. On another system the numbers differ in the last digits | about 42 hours of processor time (about 21 hours with two tasks at a time) |

## The certificates and the files

The input of every bound is a certificate (an approximate solution on a disc of heights, without
error control). The certificates are in `data/certs_<chain>/` (258 files, about 70 MB). Their checksums are in
`data/certs.sha256`. Every bound file that the proofs use (`bounds_*`, `graph_b`, `bloch_p/small.json`,
`bloch_p/pairs_*.jsonl`) records the checksum of its certificate and the version of the programs, and the programs that combine bound files refuse files
whose certificate checksums do not match. The summaries carry no such stamp: the summary that
`stokes.anti_analyze` reads with `--summary` is tied to its inputs by the checksums in the task
records of `data/tasks.jsonl`, which `paper/make_tables.py` checks. The verifier reads `theta`, `h`
and the lengths of the arrays from the certificate without testing them. In all stored
certificates `theta = 0.25` and the lengths are consistent (`len(v) == len(lam) == p + 1`, all rows
of `v` of length `M + 1`, all rows of `g` of one length).

Chain b (143 discs in the strip variable) is the chain of all theorems. The chains p and q (eight verified discs
in the conformal variable itself, from 13 stored certificates) give the waves for the Bloch perturbations of the
lower waves. Chain a (100 verified discs, from 102 stored certificates) is a cross-check of the first six folds
that no theorem uses.

## Which command writes which file

| File | Command (`python -m ...`) |
|---|---|
| `data/certs_b/disc_*.json.gz` | `stokes.chain data/certs_b --h 0.1 --M 880 --p 36 --tol 1e-35 --B 176 --prec 208 --gap-stop 4.5e-14` |
| `data/bounds_b/disc_*.json` | `stokes.verify_chain data/certs_b data/bounds_b` |
| `data/bounds_b/func_*.json` | `stokes.functionals data/certs_b data/bounds_b` |
| `data/bounds_b/odd_*.json` | `stokes.odd data/certs_b data/bounds_b` |
| `data/bounds_b/ape_*.json`, `apo_*.json` | `stokes.anti data/certs_b data/bounds_b` |
| `data/graph_b/disc_*.json` | `stokes.graph run data/certs_b data/bounds_b data/graph_b` |
| `data/summary_b.json` | `stokes.analyze data/certs_b data/bounds_b --out data/summary_b.json --folds 10` (the recorded run also passed `--last 142`, the index of the last disc, which gives the same file) |
| `data/anti_b.json` | `stokes.anti_analyze data/certs_b data/bounds_b --summary data/summary_b.json --out data/anti_b.json --zeros 10` (the recorded run also passed `--last 142`) |
| `data/graph_b.json` | `stokes.graph summary data/graph_b data/graph_b.json --bounds data/bounds_b` |
| `data/certs_p`, `data/certs_q` | `stokes.chain` with `--h inf`, see Appendix B of the paper |
| `data/bounds_p/disc_*.json` | `stokes.verify_chain data/certs_p data/bounds_p --N 640 --last 5` |
| `data/bounds_q/disc_*.json` | `stokes.verify_chain data/certs_q data/bounds_q --first 4 --last 5 --N 900` |
| `data/bloch_p/small.json` | `stokes.bloch_run small data/certs_p data/bounds_p data/bloch_p` |
| `data/bloch_p/cover_*.jsonl` | `stokes.bloch_run cover ... --tag _a` (and `_b`, `_c`, with the options of Appendix B of the paper). These runs search the intervals. Their output was named `pairs_*.jsonl` and is kept under the name `cover_*.jsonl` |
| `data/bloch_p/pairs_*.jsonl` | `stokes.bloch_run redo <certs> <bounds> data/bloch_p --intervals data/bloch_p/cover_a.jsonl --tag _a` (and `_b`, `_c`): the intervals of the covering run verified again |
| `data/bloch_p/chain.json` | `stokes.bloch_run chain data/certs_p data/bounds_p data/bloch_p --also data/certs_q data/bounds_q` |
| `data/bloch_p/summary.json` | `stokes.bloch_run check data/certs_p data/bounds_p data/bloch_p --to 0.81` |
| `data/bounds_a/*`, `data/summary_a.json`, `data/anti_a.json` | the commands of chain b with `data/certs_a`: `verify_chain`, `odd` and `anti` with `--last 99`, `functionals` without it, `analyze --last 99 --folds 6`, `anti_analyze --last 99 --zeros 6`, and no `graph` |
| `data/tasks.jsonl`, `data/code.json`, `data/logs/recompute/` | `python experiments/recompute.py --out <dir>`: one record per task (command, commit, exit status, for the analyses the checksums of inputs and output). In the records of the main run the inputs of `redo` are named `pairs_*.jsonl`. They are the present `cover_*.jsonl`. The records of the call of 2026-11-26 for the Bloch stage follow them, and the last record of a task counts |
| `data/outputs.sha256` | `python experiments/recompute.py --out data --checksums`: checksums of the bound files, written after the main run, whose task records do not hold them (a later run records them in `tasks.jsonl` and needs no such file). `cd data && shasum -a 256 -c outputs.sha256` checks them. The lines of the four files of `bloch_p` were removed on 2026-11-26, since the records of the later call hold their checksums |
| `data/run_<chain>.json`, `data/bloch_p/run.json` | written by hand from the logs of the construction: parameters of `stokes.chain` and times. Records only. No program checks them, except the entry `chains` of `bloch_p/run.json`, and nothing in them enters a bound. The paper prints `tol`, `prec`, `discs_per_fold` and the times from them |
| `data/pauses.json` | `python experiments/pauses.py <dir>`: seconds of sleep of the machine inside the time of a task, from the power log |
| `data/stability_eig.json` | `python experiments/stability.py eig data/stability_eig.json`: double precision eigenvalues at 127 heights, not part of the proofs, for the left panel of the figure of the eigenvalues |
| `data/logs/bloch_ends.log`, `odd_sector.log`, `second_order.log`, `stability_*.txt` | the output of `python experiments/bloch_ends.py`, `experiments/odd_sector.py` (command in the first line), `experiments/second_order.py` (command in the first line) and `experiments/stability.py eig` and `count`: double precision checks that the paper quotes, not part of the proofs. `bloch_ends.log` was written again on 2026-11-26 from the present `bloch_p/summary.json` |
| `paper/generated/*` | `python paper/make_tables.py` |
| `paper/figures/*.pdf` | `python paper/figures/make_figures.py` |

`python experiments/recompute.py --out <dir>` runs all of the commands that compute bounds, from a
copy of the programs of one commit, and `python experiments/compare_bounds.py <dir> data` compares
the result with the stored files field by field (a ball is compared by the value of its midpoint). The stored bounds, summaries and records are the
output of one such run, the main run of 2026-11-17 and 18, copied from its output directory,
except those of the Bloch stage. The files `data/bloch_p/small.json`, `pairs_*.jsonl` and
`summary.json` are the output of a later call (`--stages bloch,bloch_check`) on 2026-11-26, with the present
programs. The call also wrote `chain.json` again, with the same content, so the last record
of `bloch chain` is of this call as well. The present programs differ from those of the main run in `stokes/bloch.py` only: the factor that covers the rounding of
the double precision sum `rem` (up to about 1400 roundings) is `mr.up(nrem)` in place of
`1 + 64 u`. The call ran in a directory that held copies of the other stored bounds and of their
records, and its outputs, records and logs were copied back. `data/code.json` names both versions
(see the section on the versions of the programs), and `paper/make_tables.py` accepts one code stamp for the bounds of `stokes.bloch_run` and one for
all other bounds. The machine slept for about 21 minutes during this call, so the elapsed time
of one of the last intervals (1858 s, at `H` near 0.8068) is that much longer than the computation.
The nine start records of the main run carry the checksum of an earlier version of
`experiments/recompute.py`, whose tasks ran the same commands.
`paper/make_tables.py` builds the tables only if every bound file that an analysis reads has a
record with exit status 0 of the task that writes it and the checksum recorded for it, and every
summary has a record with the checksums of its output and of all its inputs.
The other logs in `data/logs` outside `recompute/` are those of the construction of the chains
(`chain_*.log`), of the covering runs (`bloch_a.log` to `bloch_d.log`), of the first run of
`stokes.bloch_run small` (`bloch_small.log`) and of earlier runs whose outputs were replaced.

## The versions of the programs

The stored files name the version of the programs that wrote them by a commit and by the hash of the git tree of
`stokes/`: `data/code.json`, the records of `data/tasks.jsonl`, and the field `code` of every bound file. The
commits are those of the repository in which the work was done, which is not public. The tree hashes identify the
same programs in this repository:

| Stored bounds | Commit in the records | Tree of `stokes/` | In this repository |
| ------------- | --------------------- | ----------------- | ------------------ |
| all except the Bloch stage (the main run) | `bb63265` | `0199e623ac6ca65495edd84cb56d50a963d70d05` | commit `7f09ce6` |
| the Bloch stage (`data/bloch_p/small.json`, `pairs_*.jsonl`) | `7f44a90` | `485f708a0a105f11b81842d9a8ef7054377feede` | commit `d160139` and every later one |

`git rev-parse 7f09ce6:stokes` and `git rev-parse HEAD:stokes` print the two hashes. The two versions differ in
`stokes/bloch.py` only (`git diff 7f09ce6 d160139`). `experiments/recompute.py` copies the programs of the commit
`HEAD` with `git archive`, so it needs a clone of the repository with its `.git` directory.

## What can be reproduced bit for bit

- Every bound, summary and table, from the certificates with the checksums of `data/certs.sha256`
  and the programs of one commit, on the same machine with the same system libraries (the bounds
  use the floating-point operations of `kernel.c` and of numpy in a fixed order). The approximate
  inverses and singular vectors are computed with the LAPACK of numpy (Apple Accelerate, part of
  macOS). The main run used macOS 26.6.2 and the Bloch stage macOS 27.2.1
  (start records of `tasks.jsonl`). After the
  update of the machine to macOS 27.2.1 the bounds of the discs and of the odd and antiperiodic
  classes change in the last digits (relative differences up to 4e-8, a few remainders of size below 1e-40 by more). Every one of them still verifies, and the
  functionals, the checks of the graph and all analyses of the stored bounds are unchanged
  (checked on 2026-11-26 for the discs 0, 26, 70 and 142 of chain b, the odd and antiperiodic classes on the discs 0, 26 and 70, and one disc each of the chains p and q).
- The intervals of the Bloch covering (`data/bloch_p/pairs_*.jsonl`) are reproduced bit for bit,
  except for the fields `seconds` and `code`, by `stokes.bloch_run redo` from the files
  `cover_*.jsonl`, on the system of the stored run, and this is all that is claimed for them.
  Tested on 2026-11-26 for all 36 intervals and for `small.json`: a run of the same programs in
  another directory on the same day returned the same files. The approximate eigenvalue `sigma`, the approximate
  inverse and the singular vectors come from LAPACK, so on another version of the system library the bounds can differ
  in the last digits, and the program can choose other pinned coordinates. Against the files of the
  main run on macOS 26.6.2 the stored ones differ by at most 6e-13 relative in `kappa` and `r`
  and have the same lower bound of the growth rate in 34 intervals. In the other two (the intervals [0.745900, 0.757324] and
  [0.791946, 0.796315] of Table 6 of the paper) the pinned coordinates are others, `kappa` differs by up to 1 percent, `r` by up to
  10 percent and the lower bound of the growth rate in the fourth digit. A redo from the files `pairs_*.jsonl` themselves does not return them (tested on 2026-11-18 with the files of that date): the first guess
  of the eigenvalue at the center is then another double, the approximate eigenvalue moves in the
  last digits in every interval, and in five intervals the program chooses other pinned coordinates,
  which gives other bounds (the growth rate bound changes in the third or fourth digit). Both sets
  verify all 36 intervals. The eigenvalue at the center, the eigenvector, the pinned coordinates
  and the polynomial approximation of the subspace are approximate data chosen before the
  verification. They enter the proof only through the bounds that the verification returns.
- The compiled library `stokes/_kernel_<tag>.so` is not reproduced bit for bit, and its checksum
  in the start record of `tasks.jsonl` identifies one build only. The linker writes the path of
  the output file into the library, and `stokes/kernel.py` compiles to a temporary file with a
  random name. Two builds to the same path have the same checksum, and the instructions
  (`otool -tv` without the addresses, which move with the length of the path) are the same for
  every path. What ties a bound to the product routine is the
  checksum of `kernel.c` in the field `matmul` of every output, the compiler in the start record
  and the flags in `stokes/kernel.py`, together with `experiments/test_kernel.py`.
- The certificates of the chains b, p and q can be built again with `stokes.chain`, but the stored
  files are not returned. The `.json.gz` file holds the time of writing in its gzip header, so its
  checksum changes when the content is the same (tested on 2026-11-18 with the first three discs
  of chain p, whose content was reproduced on this machine). The builder uses double precision
  linear algebra, so on another machine the content can differ in the last digits. A proof from
  a rebuilt chain is as valid, with slightly different enclosures, and all bounds have to be
  computed from it again.
- The certificates of chain a (`h = 0.17`, a cross-check of the first six folds that no theorem
  uses) were built with an earlier version of the chain builder and are not reproduced by the
  current one. Its bounds are computed from the stored certificates like all others.

## Building the paper

```bash
cd paper && latexmk
```

The PDF is written to `paper/build/main.pdf`, and `paper.pdf` is a copy of it.

## Citation

```bibtex
@misc{hernanz2026stokes,
  title  = {Turning Points and Instability of Stokes Waves},
  author = {Hernanz, Marcos},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/marcoshernanz/stokes-waves-turning-points}
}
```

## License

MIT License, in [LICENSE](LICENSE).
