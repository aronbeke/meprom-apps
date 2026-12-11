'''
Unpacks the compressed data files of the repository (standard library only; works on Linux, macOS and Windows).

Large CSV files are stored xz-compressed (<name>.csv.xz) to stay below the GitHub file size limit. The scripts read
the plain <name>.csv files, so unpack them once after cloning:

    python unpack_data.py                 # inputs + TEA results
    python unpack_data.py inputs          # data/appdata/ only (catalyst samples, COCONUT solute-solvent table)
    python unpack_data.py tea             # results_appdata/tea/ only (per-record TEA results, ~5 GB unpacked)
    python unpack_data.py tea-inputs      # TEA input files, extracted from the TEA results (only to re-run the TEA)
    python unpack_data.py --force         # overwrite existing files
    python unpack_data.py --list          # show what would be written

TEA inputs: every TEA results file (results_appdata/tea/<dset1>_<dset2>_<solvent>_<c0>_to_<ct>_results.csv)
starts with all columns of its TEA input file (data/appdata/tea_samples/<dset1>_<dset2>_<solvent>.csv, written by
appdata_tea_input_generator.py), row by row in the same order, followed by the TEA outputs from
FIRST_OUTPUT_COLUMN on. The input files are therefore not stored separately; 'tea-inputs' writes them from the
input columns of the _10_to_100 results (the inputs of both concentration ratios are identical).

The compressed files are kept (git tracks them); the unpacked and extracted copies are in .gitignore.
Re-running skips files that are already up to date.
'''
import argparse
import csv
import lzma
import os
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEA_DIR = ROOT / 'results_appdata' / 'tea'
TEA_INPUT_DIR = ROOT / 'data' / 'appdata' / 'tea_samples'
FIRST_OUTPUT_COLUMN = 'concentration_membrane_source'   # first column written by appdata_tea.py
INPUT_SOURCE_SUFFIX = '_10_to_100'
RESULTS_RE = re.compile(r'^(?P<base>.+)_(?P<c0>\d+)_to_(?P<ct>\d+)_results\.csv\.xz$')
GROUPS = {
    'inputs': [ROOT / 'data' / 'appdata'],
    'tea': [TEA_DIR],
}
csv.field_size_limit(sys.maxsize)


def archives(groups):
    files = []
    for g in groups:
        for d in GROUPS[g]:
            files += sorted(d.rglob('*.xz'))
    return files


def target(path):
    return path.with_suffix('')  # <name>.csv.xz -> <name>.csv


def is_current(src, dst):
    return dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime


def unpack(src, force=False):
    dst = target(src)
    if not force and is_current(src, dst):
        return src, 'skipped'
    tmp = dst.with_name(dst.name + '.part')
    with lzma.open(src, 'rb') as fin, open(tmp, 'wb') as fout:
        shutil.copyfileobj(fin, fout, length=1 << 20)
    os.replace(tmp, dst)
    return src, 'unpacked'


def tea_input_sources():
    '''(TEA results archive, TEA input file) per dataset pair and solvent.'''
    out = []
    for src in sorted(TEA_DIR.glob('*.csv.xz')):
        m = RESULTS_RE.match(src.name)
        if m and f"_{m['c0']}_to_{m['ct']}" == INPUT_SOURCE_SUFFIX:
            out.append((src, TEA_INPUT_DIR / f"{m['base']}.csv"))
    return out


def extract_tea_input(src, dst, force=False):
    '''Writes the input columns (all columns before FIRST_OUTPUT_COLUMN) of a TEA results archive.'''
    if not force and is_current(src, dst):
        return src, 'skipped'
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.part')
    with lzma.open(src, 'rt', newline='') as fin, open(tmp, 'w', newline='') as fout:
        reader = csv.reader(fin)
        header = next(reader)
        if FIRST_OUTPUT_COLUMN not in header:
            raise ValueError(f'{src.name}: no column {FIRST_OUTPUT_COLUMN!r}')
        n = header.index(FIRST_OUTPUT_COLUMN)
        writer = csv.writer(fout, lineterminator='\n')
        writer.writerow(header[:n])
        for row in reader:
            writer.writerow(row[:n])
    os.replace(tmp, dst)
    return src, 'extracted'


def _unpack_job(args):
    return unpack(*args)


def _extract_job(args):
    return extract_tea_input(*args)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('groups', nargs='*', choices=['all', *GROUPS, 'tea-inputs'],
                   help='all (default: inputs + tea), inputs, tea, tea-inputs')
    p.add_argument('--force', action='store_true', help='overwrite existing files')
    p.add_argument('--list', action='store_true', help='list the archives and exit')
    p.add_argument('-n', '--n-processes', type=int, default=min(4, os.cpu_count() or 1))
    a = p.parse_args()
    a.groups = a.groups or ['all']
    groups = list(GROUPS) if 'all' in a.groups else [g for g in a.groups if g in GROUPS]
    jobs = [(_unpack_job, (f, a.force), f, target(f)) for f in archives(groups)]
    if 'tea-inputs' in a.groups:
        jobs += [(_extract_job, (src, dst, a.force), src, dst) for src, dst in tea_input_sources()]
    if not jobs:
        sys.exit('nothing to do: no .xz archives found')
    if a.list:
        for _, _, src, dst in jobs:
            state = 'done' if is_current(src, dst) else 'to do'
            print(f'{state:6s} {src.relative_to(ROOT)} -> {dst.relative_to(ROOT)}')
        return
    done = 0
    with ProcessPoolExecutor(max_workers=a.n_processes) as ex:
        futures = [ex.submit(func, args) for func, args, _, _ in jobs]
        for fut in futures:
            src, status = fut.result()
            done += status != 'skipped'
            print(f'{status:9s} {src.relative_to(ROOT)}', flush=True)
    print(f'\n{done} written, {len(jobs) - done} already up to date')


if __name__ == '__main__':
    main()
