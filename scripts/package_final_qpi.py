"""Package final static figures with captions and measured operating points."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from final_plot_style import OUT
import matplotlib.pyplot as plt


def main():
    captions = {}
    for filename in ('ablation_captions.json', 'method_captions.json'):
        captions.update(json.loads((OUT / filename).read_text()))
    text = '''# Final QPI plots

13 figures, each exported as PNG, SVG and PDF. The PNGs are ready to embed;
SVG/PDF preserve editable text and vector annotations. No Notion page is created.

The clearest result is lower query time at similar recall to exhaustive
verification. At one million points and 8 cm position noise, selection + voting
and the Astrometry-style baseline both reach 90% recall, with median times
0.776 s and 2.266 s respectively. At 4 cm, recall is 96.7% versus 93.3% and
median time is 25.5 versus 67.7 ms. The recall difference is only two of 60 queries.

**Astrometry.net-style means our 2D adaptation, not the upstream sky solver.**
All methods use exhaustive geometric ball queries and additional-point stopping.
Colors change selection/ranking, not the hash dimensions. High feature noise
can perform worse than geometry-only; no automatic fallback is implemented.

Each setting has 60 positive and 15 absent queries across three maps, with an
eight-quad budget. Success requires <=0.5 m and <=5 degrees. No false acceptance
was observed in this run; the small, reused absent-query set does not establish
a reliable false-accept rate. Bands show seed ranges, not confidence intervals.
Timings include positive and absent queries and exclude offline indexing.
See `measurements.csv` for precision, recall, timing and candidate/check counts.

Suggested reading order: overview, method 01–09, then the three detailed
ablations. The walkthrough is a real separate example selected for clarity;
it is not a benchmark sample. Its full eight-sample voting plot illustrates
accumulation even when online execution would have stopped earlier.

'''
    for name, caption in captions.items():
        text += f'## {name.replace("_", " ")}\n\n{caption}\n\n'
        text += f'[PNG]({name}.png) · [SVG]({name}.svg) · [PDF]({name}.pdf)\n\n'
        text += f'![{name}]({name}.png)\n\n'
    (OUT / 'README.md').write_text(text)
    fig, axes = plt.subplots(5, 3, figsize=(18, 18))
    for ax, (name, _) in zip(axes.flat, captions.items()):
        ax.imshow(plt.imread(OUT / f'{name}.png'))
        ax.set_title(name.replace('_', ' '), fontsize=9)
    for ax in axes.flat:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(OUT / 'contact_sheet.png', dpi=140, facecolor='white')
    plt.close(fig)
    manifest = []
    for path in sorted(OUT.iterdir()):
        if path.is_file() and path.name != 'manifest.json':
            manifest.append({'file': path.name, 'bytes': path.stat().st_size,
                             'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    archive = OUT.parent / 'qpi_final_plots.zip'
    with ZipFile(archive, 'w', ZIP_DEFLATED) as output:
        for path in sorted(OUT.iterdir()):
            if path.is_file():
                output.write(path, f'qpi_final_plots/{path.name}')
    print(f'Packaged {len(captions)} figures: {archive} ({archive.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
