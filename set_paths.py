#!/usr/bin/env python
"""
set_paths.py — point this code release at your local copy of the data.

Every YAML config in this release ships with path placeholders
instead of absolute paths:

    ${DATA_ROOT}   root holding the extracted patch archive and the NIC
                   ice-chart time series (see the "Data layout" section of
                   README.md)
    ${CKPT_ROOT}   root holding the frozen patch-classifier encoder weights
    ${PROJECT_ROOT}  this repository

YAML does not expand shell variables, so run this once before training to
rewrite the placeholders in place:

    python set_paths.py --data-root /my/data --ckpt-root /my/checkpoints

Re-running is safe: only unresolved placeholders are touched.  Use --dry-run
to preview, and --list to see which placeholders are still unresolved.
"""
from __future__ import annotations
import argparse
import os
import sys

PLACEHOLDERS = ("${DATA_ROOT}", "${CKPT_ROOT}", "${PROJECT_ROOT}")
SUFFIXES = (".yaml", ".yml", ".py", ".sh", ".md")
SKIP_DIRS = {".git", "__pycache__", "runs", "logs", "figures"}


def iter_files(root: str):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            if fn.endswith(SUFFIXES) and fn != os.path.basename(__file__):
                yield os.path.join(dirpath, fn)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-root', help='replaces ${DATA_ROOT}')
    ap.add_argument('--ckpt-root', help='replaces ${CKPT_ROOT}')
    ap.add_argument('--project-root', default=os.path.dirname(os.path.abspath(__file__)),
                    help='replaces ${PROJECT_ROOT} (default: this directory)')
    ap.add_argument('--dry-run', action='store_true', help='report, do not write')
    ap.add_argument('--list', action='store_true',
                    help='only count remaining placeholders and exit')
    args = ap.parse_args()

    root = os.path.dirname(os.path.abspath(__file__))

    if args.list:
        counts = dict.fromkeys(PLACEHOLDERS, 0)
        for path in iter_files(root):
            with open(path, encoding='utf-8', errors='ignore') as fh:
                text = fh.read()
            for ph in PLACEHOLDERS:
                counts[ph] += text.count(ph)
        for ph, n in counts.items():
            print(f'{ph:<16} {n} unresolved occurrence(s)')
        return 0

    mapping = {}
    if args.data_root:
        mapping['${DATA_ROOT}'] = os.path.abspath(os.path.expanduser(args.data_root))
    if args.ckpt_root:
        mapping['${CKPT_ROOT}'] = os.path.abspath(os.path.expanduser(args.ckpt_root))
    if args.project_root:
        mapping['${PROJECT_ROOT}'] = os.path.abspath(os.path.expanduser(args.project_root))
    if not mapping:
        ap.error('give at least one of --data-root / --ckpt-root / --project-root')

    n_files = n_subs = 0
    for path in iter_files(root):
        with open(path, encoding='utf-8', errors='ignore') as fh:
            text = fh.read()
        new = text
        for ph, real in mapping.items():
            new = new.replace(ph, real)
        if new != text:
            n_files += 1
            n_subs += sum(text.count(ph) for ph in mapping)
            if not args.dry_run:
                with open(path, 'w', encoding='utf-8') as fh:
                    fh.write(new)

    verb = 'would rewrite' if args.dry_run else 'rewrote'
    print(f'{verb} {n_subs} placeholder(s) across {n_files} file(s)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
