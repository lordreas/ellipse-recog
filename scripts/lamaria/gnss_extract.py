"""Extract GNSS, barometer and magnetometer streams of one LaMAria raw VRS file into CSV files.

  extract.py <file.vrs> <out_dir>

Timestamps: device capture time in ns (same clock as the ASL folder). GNSS rows also carry the UTC time.
"""
import csv
import sys
from pathlib import Path

from projectaria_tools.core import data_provider

vrs, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
p = data_provider.create_vrs_data_provider(vrs)
labels = {}
for sid in p.get_all_streams():
    labels[p.get_label_from_stream_id(sid)] = sid
(out / 'streams.txt').write_text('\n'.join(f'{k} {v} {p.get_num_data(v)}' for k, v in labels.items()) + '\n')

for lab, sid in labels.items():
    n = p.get_num_data(sid)
    if lab.startswith('gps'):
        with open(out / f'{lab}.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['t_ns', 'utc_ms', 'provider', 'lat', 'lon', 'alt', 'accuracy', 'vertical_accuracy', 'speed',
                        'n_raw_measurements', 'n_raw_data', 'constellations'])
            for i in range(n):
                g = p.get_gps_data_by_index(sid, i)
                w.writerow([g.capture_timestamp_ns, g.utc_time_ms, g.provider, repr(g.latitude), repr(g.longitude),
                            g.altitude, g.accuracy, g.verticalAccuracy, g.speed, len(g.raw_measurements),
                            len(g.raw_data), str(g.constellations_enabled).replace(',', ';')])
    elif lab.startswith('baro'):
        with open(out / f'{lab}.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['t_ns', 'pressure_pa', 'temperature_c'])
            for i in range(n):
                b = p.get_barometer_data_by_index(sid, i)
                w.writerow([b.capture_timestamp_ns, b.pressure, b.temperature])
    elif lab.startswith('mag'):
        with open(out / f'{lab}.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['t_ns', 'mx_t', 'my_t', 'mz_t'])
            for i in range(n):
                m = p.get_magnetometer_data_by_index(sid, i)
                w.writerow([m.capture_timestamp_ns, *m.mag_tesla])
print('done', vrs, {k: p.get_num_data(v) for k, v in labels.items()})
