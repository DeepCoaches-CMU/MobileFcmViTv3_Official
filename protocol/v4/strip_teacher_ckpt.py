"""Operational (protocol/v4/DEVIATIONS.md D2): after a teacher run is DONE, drop the optimizer/scaler state from its
last.pth.tar to save disk (~1.05 GB -> ~0.35 GB). Students only read 'cfg' and 'state_dict' (train_v4.py), which are
kept bit-identical (verified before the atomic replace). Loops until all teacher runs in the task file are stripped.
"""
import os
import sys
import time
from pathlib import Path

import torch

runs = Path(sys.argv[1] if len(sys.argv) > 1 else 'runs_v4')
tasks = [l.split() for l in open('protocol/v4/tasks_teacher.txt') if l.strip()]
names = [f'{a}_{f}_seed{int(s):02d}' for a, f, s in tasks]
done = set()
while len(done) < len(names):
    for n in names:
        d = runs / n
        if n in done or not (d / 'DONE').exists():
            continue
        ck = torch.load(d / 'last.pth.tar', map_location='cpu', weights_only=False)
        if 'optimizer' in ck:
            slim = {k: ck[k] for k in ('cfg', 'state_dict', 'epoch', 'restarts') if k in ck}
            slim['stripped'] = 'optimizer/scaler removed after DONE (DEVIATIONS.md D2)'
            tmp = d / 'last.pth.tar.slim'
            torch.save(slim, tmp)
            chk = torch.load(tmp, map_location='cpu', weights_only=False)
            assert all(torch.equal(chk['state_dict'][k], v) for k, v in ck['state_dict'].items())
            os.replace(tmp, d / 'last.pth.tar')
            print(time.strftime('%T'), 'stripped', n, flush=True)
        done.add(n)
        del ck
    time.sleep(60)
print('all teachers stripped', flush=True)
