"""Protocol v4 data step: extract the two fresh external sites (BUDIAT, TUHD) from BUS-CoT's metadata.

Input:  datasets/_downloads/buscot/x/BUS-CoT/DatasetFiles/BUS-Expert_dataset.json
        (BUS-CoT, figshare doi 10.6084/m9.figshare.29036876; BUS-CoT.zip unpacked to datasets/_downloads/buscot/x/)
Output: datasets/_downloads/buscot/fresh_subset.json (634 images), read by scripts/build_v4_manifest.py.

The output used for protocol v4 has sha256 0a2c8824a0156c07a1b9f51bcc3d71608b1d35ddb7cedd25aa3898bcca47244a;
this script reproduces it byte-for-byte and checks that.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
B = ROOT / 'datasets/_downloads/buscot'
EXPECTED = '0a2c8824a0156c07a1b9f51bcc3d71608b1d35ddb7cedd25aa3898bcca47244a'

full = json.load(open(B / 'x/BUS-CoT/DatasetFiles/BUS-Expert_dataset.json'))
sub = {k: v for k, v in full.items() if v.get('dataset') in ('BUDIAT', 'TUHD')}
raw = json.dumps(sub).encode()
(B / 'fresh_subset.json').write_bytes(raw)
h = hashlib.sha256(raw).hexdigest()
print(f'{len(sub)} images written; sha256 {h}')
assert h == EXPECTED, 'fresh_subset.json differs from the one used for protocol v4'
