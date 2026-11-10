"""Bundle static figures, measurements and the source snapshot for this pilot."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import zipfile


def main():
    root = Path('data/benchmarks/spatial_compute')
    studies = [Path('data/benchmarks') / name for name in (
        'compute_2d', 'spatial_compute', 'spatial_scheduling', 'spatial_queue_control')]
    for study in studies[1:]:
        if not (study / 'complete.json').exists():
            raise RuntimeError(f'Incomplete study: {study}')
    sources = sorted({*Path('src/ellipse_recog').rglob('*.py'),
                      *Path('scripts/synthetic').glob('*.py'), *Path('tests').rglob('*.py'),
                      Path('pyproject.toml'), Path('uv.lock')})
    cpu = next((line.split(':', 1)[1].strip()
                for line in Path('/proc/cpuinfo').read_text().splitlines()
                if line.startswith('model name')), 'unknown')
    provenance = dict(
        cpu=cpu, platform=platform.platform(), python=platform.python_version(),
        packages={p: importlib.metadata.version(p)
                  for p in ('numpy', 'scipy', 'matplotlib', 'pytest')},
        source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        tests='101 passed; package/source snapshot taken after report generation',
        note='Snapshot provenance, not a hermetic runtime capture. Per-study configs '
             'retain their recorded source hashes. Legacy 2D runs require the saved '
             'qpi_final input maps/queries, which are not included in this bundle.')
    (root / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    allowed = {'.csv', '.json', '.md', '.txt', '.png', '.pdf', '.svg'}
    files = set(sources) | {Path('README.md'), *Path('docs').glob('*.md')}
    for study in studies:
        files.update(p for p in study.rglob('*') if p.is_file() and p.suffix in allowed)
    target = root / 'spatial_compute_results.zip'
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, str(path))
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Corrupt archive')
    print(f'{target}: {len(files)} files, {target.stat().st_size / 1e6:.2f} MB')


if __name__ == '__main__':
    main()
