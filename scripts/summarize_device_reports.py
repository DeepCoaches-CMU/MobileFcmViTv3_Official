"""
Summarise the JSON reports the Android app writes (P3.2 / P3.3).

Usage:
  python scripts/summarize_device_reports.py audit/P3.2/ [--out audit/P3.2/summary.md]

Builds one table for parity reports and one for benchmark reports. Every row is
tagged with the device and an EMULATOR flag. Emulator timings are not phone
performance; only physical-device rows can close P3.2.
"""
import argparse
import json
from pathlib import Path


def dev(r):
    d = r.get('device', {})
    tag = 'EMULATOR' if d.get('is_emulator') else 'device'
    return f"{d.get('manufacturer', '?')} {d.get('model', '?')} (Android {d.get('android', '?')}, {d.get('soc', 'n/a')}) [{tag}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    reports = []
    for f in sorted(Path(a.dir).rglob('*.json')):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        if 'kind' in r:
            r['_file'] = f.name
            reports.append(r)
        elif 'error' in r:
            print(f'WARNING: {f.name} contains an error report: {r["error"]}')

    lines = ['# On-device reports', '']
    par = [r for r in reports if r['kind'] == 'parity']
    lines += ['## Parity (device vs Python reference)', '',
              '| device | variant | threads | n | max abs prob diff | argmax agreement | pass | file |',
              '|---|---|---|---|---|---|---|---|']
    for r in par:
        lines.append(f"| {dev(r)} | {r['variant']} | {r['threads']} | {r['n']} | {r['max_abs_prob_diff']:.2e} | "
                     f"{r['argmax_agreement']:.3f} | {r['pass']} | {r['_file']} |")
    ben = [r for r in reports if r['kind'] == 'benchmark']
    lines += ['', '## Benchmark (ms; median / p95, nearest-rank)', '',
              '| device | variant | threads | decode | preprocess | inference | postprocess | end-to-end | n | native heap MB | < 500 ms (median e2e) |',
              '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in ben:
        s = r['stages']
        cell = lambda k: f"{s[k]['median_ms']:.1f} / {s[k]['p95_ms']:.1f}"
        lines.append(f"| {dev(r)} | {r['variant']} | {r['threads']} | {cell('decode')} | {cell('preprocess')} | "
                     f"{cell('inference')} | {cell('postprocess')} | {cell('end_to_end')} | {s['end_to_end']['n']} | "
                     f"{r.get('native_heap_allocated_mb', float('nan')):.1f} | "
                     f"{s['end_to_end']['median_ms'] < r.get('target_ms', 500)} |")
    srcs = sorted({str(r.get('model_source')) for r in reports})
    lines += ['', f'Model source(s): {", ".join(srcs) or "none"}', '']
    if any(r.get('device', {}).get('is_emulator') for r in reports):
        lines.append('**Note:** rows marked EMULATOR show functional parity only. Their timings are '
                     'host-CPU timings, not phone performance.')
    text = '\n'.join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + '\n')


if __name__ == '__main__':
    main()
