"""Part check of every result file of the held-out runs (brief "report3", docs/sat_report3.md): the frames of each
file against the frames of the report part (configs/aerial/split.toml through run.part_frames; 203 frames, none of
the tune part), in the order of the engine runs; the meta and the 'part' columns; the targets of the links that
tk_ic2.sh makes; the thresholds of the image check (5.057 single images, 4.813 strips).

    env -u PYTHONPATH uv run python scripts/aerial/r3_verify.py 0     # single images
    env -u PYTHONPATH uv run python scripts/aerial/r3_verify.py 3     # strips of 7
    env -u PYTHONPATH uv run python scripts/aerial/r3_verify.py pieces <tag> <strip>   # every piece has candidates

Prints one line per file and a last line 'RESULT ... files, ... problems'. No file is changed.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import part_frames  # noqa: E402

from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames  # noqa: E402

RES = f'{OUT}/results'
ROMA = f'{OUT}/imgcheck/roma'
R = 'r3-report-B24.8km-P5o200'
RUNS = {0: dict(tags=['r3_h24800_p5o200_k2-s0', 'r3_h24800_p5o200_t12q4k-s0'], runs=['k2-s0', 't12-s0'], merged='mrr-s0',
                thr=5.057),
        3: dict(tags=['r3_h24800_p5o200_k2-s7', 'r3_h24800_p5o200_t12q8k-s7'], runs=['k2-s7', 't12-s7'], merged='mrr-s7',
                thr=4.813)}


def pieces_with_candidates(tag: str, st: int) -> list:
    """Pieces of a run in which no query has an enumerated candidate (the NaN defect of the pair key gave 33); prints
    the smallest number of queries with candidates over the pieces and the median voting candidates per query."""
    files = sorted(f for f in glob.glob(f'{OUT}/pieces_runs/{tag}/s{st}/[0-9]*.npz') if '.tmp' not in f)
    nq, vote, empty = [], 0, []
    for f in files:
        z = np.load(f)
        n = int((z['candidates'] > 0).sum())
        nq.append(n)
        vote = vote + z['candidates_dir'].astype(np.int64)
        if n == 0:
            empty.append(int(os.path.basename(f)[:4]))
    print(f'{"ok " if not empty else "BAD"} {tag}/s{st}: {len(files)} pieces, pieces without any candidate {empty}; '
          f'queries with candidates per piece: min {min(nq)}, median {int(np.median(nq))} of {len(z["frame"])}; '
          f'voting candidates per query (sum over the pieces) median {np.median(vote) / 1e6:.1f} M')
    return empty


def main():
    if sys.argv[1] == 'pieces':                       # r3_verify.py pieces <tag> <strip>: before the evaluation
        sys.exit(1 if pieces_with_candidates(sys.argv[2], int(sys.argv[3])) else 0)
    st = int(sys.argv[1])
    cfg = RUNS[st]
    F, cf = Frames(), Q.cached_frames()
    rep = part_frames(F, 'report', cf)
    tune = set(part_frames(F, 'tune', cf).tolist())
    assert len(rep) == 203 and not (set(rep.tolist()) & tune)
    n_files, problems = 0, []

    def check(name, frames, ordered=True):
        nonlocal n_files
        n_files += 1
        fr = np.asarray(frames, np.int64)
        ok = (np.array_equal(fr, rep) if ordered else set(fr.tolist()) <= set(rep.tolist()))
        n_tune = len(set(fr.tolist()) & tune)
        print(f'{"ok " if ok and not n_tune else "BAD"} {name}: {len(fr)} frames ({len(set(fr.tolist()))} distinct), '
              f'tune frames {n_tune}, {"same frames and order as the report part" if ordered else "subset of the report part"}'
              f'{"" if ok else ": NOT"}')
        if not ok or n_tune:
            problems.append(name)

    for tag in cfg['tags']:                            # engine runs: meta, query table, every piece file
        d = f'{OUT}/pieces_runs/{tag}'
        meta = json.load(open(f'{d}/meta.json'))
        if meta.get('part') != 'report' or meta.get('every', 1) != 1 or meta.get('limit', 0) != 0 or meta['strips'] != [st]:
            problems.append(f'{tag}/meta.json')
        print(f'meta {tag}: part {meta.get("part")}, every {meta.get("every", 1)}, limit {meta.get("limit", 0)}, '
              f'strips {meta["strips"]}, config {meta["config"]}, form {meta.get("form", "triples (pc_run)")}')
        check(f'{tag}/s{st}/queries.npz', np.load(f'{d}/s{st}/queries.npz')['frame'])
        files = sorted(f for f in glob.glob(f'{d}/s{st}/[0-9]*.npz') if '.tmp' not in f)
        bad = [f for f in files if not np.array_equal(np.load(f)['frame'], rep)]
        n_files += len(files)
        print(f'{"ok " if len(files) == 100 and not bad else "BAD"} {tag}/s{st}: {len(files)} piece files, '
              f'{len(bad)} with other frames')
        if len(files) != 100 or bad:
            problems.append(f'{tag}/s{st} pieces')
        empty = pieces_with_candidates(tag, st)
        if empty:
            problems.append(f'{tag}/s{st} pieces without candidates {empty}')
    for run in cfg['runs']:                            # per-query CSVs, summaries, lists
        rid = f'{R}-{run}'
        for B in (8, 512):
            for nim in ('', '-nim'):
                base = f'{rid}-g{B}-s{st}{nim}'
                df = pd.read_csv(f'{RES}/{base}.csv')
                check(f'{base}.csv', df.frame.values)
                js = json.load(open(f'{RES}/{base}.json'))
                if set(df.part) != {'report'} or js['part'] != 'report' or js['queries'] != 203 or \
                        js['in_map'] != (nim == '') or (js['dropped'] != [44, 45, 54, 55]) != (nim == ''):
                    problems.append(f'{base} part / in_map / dropped')
                print(f'    part column {sorted(set(df.part))}, json part {js["part"]}, in map {js["in_map"]}, '
                      f'dropped pieces {js["dropped"]}, pieces {js["pieces"]}')
        for sfx in ('', '-nim', '-ordnfa', '-nim-ordnfa'):
            name = f'pc-hyp1000-{rid}-g512-s{st}{sfx}.npz'
            check(name, np.load(f'{RES}/{name}')['frame'])
    for sfx in ('-ordnfa', '-nim-ordnfa'):             # the rank merge (A first)
        name = f'pc-hyp1000-{R}-{cfg["merged"]}-g512-s{st}{sfx}.npz'
        z = np.load(f'{RES}/{name}')
        check(name, z['frame'])
        print(f'    sources in the first 300: A {int((z["src"][:, :300] == 0).sum())}, B {int((z["src"][:, :300] == 1).sum())}')
    for run in cfg['runs'] + [cfg['merged']]:          # image check: links, scores, per-query files, RoMa pairs
        ident = f'{R}-{run}-g512-s{st}-ordnfa'
        cid = f'{R}-{run}-g512-s{st}-nim-ordnfa'
        src = f'{R}-{cfg["runs"][0] if run == cfg["merged"] else run}-g512-s{st}'
        links = {f'pc-hyp1000-pc-{ident}.npz': f'pc-hyp1000-{R}-{run}-g512-s{st}-ordnfa.npz',
                 f'pc-hyp1000-pc-{cid}.npz': f'pc-hyp1000-{R}-{run}-g512-s{st}-nim-ordnfa.npz',
                 f'pc-{ident[:-7]}.json': f'{src}.json', f'pc-{cid[:-7]}.json': f'{src}-nim.json',
                 f'pc-{ident[:-7]}.csv': f'{src}.csv', f'pc-{cid[:-7]}.csv': f'{src}-nim.csv'}
        for ln, target in links.items():
            n_files += 1
            got = os.path.basename(os.path.realpath(f'{RES}/{ln}'))
            if got != target:
                problems.append(f'link {ln}')
            print(f'{"ok " if got == target else "BAD"} link {ln} -> {got}')
        for x in (ident, cid):
            z = np.load(f'{RES}/ic-scores-h1000-{x}-gpu05.npz')
            check(f'ic-scores-h1000-{x}-gpu05.npz', z['frame'])
            hyp = json.loads(str(z['meta']))['hyp']
            if os.path.basename(hyp) != f'pc-hyp1000-pc-{x}.npz':
                problems.append(f'scores {x}: hyp {hyp}')
            for n in (100, 300):
                f = f'ic-h1000-{x}-gpu05-mean_z-thrall100-n{n}.csv'
                df = pd.read_csv(f'{RES}/{f}')
                check(f, df.frame.values)
                if not np.allclose(df.thr.values, cfg['thr'], atol=5e-4):
                    problems.append(f'{f}: threshold {sorted(set(df.thr))}')
                print(f'    threshold {sorted(set(np.round(df.thr, 4)))}')
        rs = pd.read_csv(f'{ROMA}/scores_h1000_{ident}.csv')
        check(f'roma/scores_h1000_{ident}.csv ({len(rs)} pairs)', rs.frame.values, ordered=False)
    print(f'RESULT strips {st}: {n_files} files checked, {len(problems)} problems {problems}')


if __name__ == '__main__':
    main()
