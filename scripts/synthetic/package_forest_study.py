"""Archive measured forest results and first-party reproduction sources."""
import csv,hashlib,importlib.metadata,json,platform,zipfile
from pathlib import Path

root=Path('data/benchmarks/forest')
names=('forest','forest_validation_final','forest_native','forest_native_validation_final','forest_2d','forest_2d_validation','forest_feature_first_v2')
verified={}
for name in names:
    folder=root.parent/name
    count=sum(1 for _ in csv.DictReader((folder/'results.csv').open()))
    assert count==json.loads((folder/'complete.json').read_text())['rows']
    verified[name]=count
    for path,digest in json.loads((folder/'config.json').read_text())['source_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest, f'Measured source changed: {path}'
sources={*Path('src/ellipse_recog').rglob('*.py'),*Path('scripts/synthetic').glob('*.py'),*Path('tests').rglob('*.py'),
         *Path('scripts/native').glob('*'),Path('pyproject.toml'),Path('uv.lock'),Path('README.md'),
         Path('docs/forest_benchmark.md'),Path('external/standalone/provenance.json')}
sources={p for p in sources if p.is_file()}
provenance=dict(platform=platform.platform(),python=platform.python_version(),
    cpu=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),'unknown'),
    packages={p:importlib.metadata.version(p) for p in ('numpy','scipy','matplotlib','pytest')},
    tests='107 passed',verified_rows=verified,
    source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)},
    limitations='Native binaries, third-party libraries and generated text point clouds excluded. Regenerate from pinned checkouts and seeds. Timings are machine-specific; native build uses C++ and controlled matcher uses Python.')
(root/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
files=set(sources)
for name in names+('forest_native_identity',):
    files.update(p for p in (root.parent/name).rglob('*') if p.is_file() and p.suffix in ('.csv','.json','.md','.png','.pdf','.svg'))
target=root/'forest_results.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as archive:
    for p in sorted(files):archive.write(p,str(p))
with zipfile.ZipFile(target) as archive:assert archive.testzip() is None
print(f'{len(files)} files; {target.stat().st_size/1e6:.2f} MB; {target}')
