# P1.3: Protocol locked before reruns

**Status:** DONE 2026-12-02 (uncommitted). Depends on P1.1 and P1.2.

`protocol/Protocol.md` v1 was locked on 2026-12-02, before the first protocol run started
(array job 11364605, first task 18:48 local time). Hashes of the locked files:

```
99fa171a8e0fc1a4766855d558a1b7f4afa31ce2e8f82f0b6c9e1c3ff389f1c2  protocol/Protocol.md
5323f5b99e5f644d02185fff5c9ae533ac4d0e3d31e9295da437420f107edacc  protocol/arms_v1.yaml
34c90d47e887ddecb9600da90ac25983c21418674cb27e92613207cea3b33d9c  protocol/configs/base_v1.yaml
4c7779ec0775ee33bbe545fbab7fe362958dbff10a6ff1d16bf38ec3af80519e  protocol/tasks_v1.txt
9cf60791f9b8f731041bb4a045765ced91fcaf009a8ad18008ac16648ebcda4f  scripts/evaluate_predictions.py
0a46d5951f6897d4abc3d2a6b45bbe724eb2fe855bbb4795261f867cc47e185a  mobilefcmvitv3/scripts/predict.py
```

Any change after this point needs a v2 protocol and a Decision Log entry. Training and model
code must not be edited while the array runs, because every run records `git_diff.patch` and
`run_info.json`.

## Decisions to record in the Decision Log (workbook)

| ID | Decision | Reason |
|---|---|---|
| D-P1.1-1 | Split v3 uses proxy-patient groups (near-duplicate connected components plus 6 manual merges). It drops 8 cross-label groups (19 images) and is stratified 70/15/15 by group, giving 533/115/113. | BUSI has no patient IDs. Near-duplicates leaked across v2. No extra BUSI-like dataset with a normal class exists (searched; see P1.1). |
| D-P0.3-A1 | Use the official MobileViTv3-S backbone (128/256/320, 960) initialised from ImageNet, loaded with strict=True. The legacy config is kept only as arm E0_legacy. | The legacy config loaded only 220/312 pretrained tensors, so every earlier run had a partly random backbone. |
| D-P1.3-1 | Select on validation macro-F1 (ties broken by lower val loss). Raw-vs-EMA uses the same rule, and the winner is stored in the checkpoint. | The paper selected on accuracy over a set it also reported. Macro-F1 suits the class imbalance. |
| D-P1.3-2 | Class weights come from the training split only. | The old weights were hard-coded and test-influenced (tune_11). |
| D-P1.3-3 | Input to cvnets-checkpoint models is raw [0, 1]; timm models use ImageNet normalisation. | Matches each checkpoint's pre-training. |
| D-P1.3-4 | The primary comparison is E2_full vs E2_nofcm on test macro-F1, with malignant sensitivity co-primary. Five seeds (11, 22, 33, 44, 55). The test set is opened **once**, by `protocol/evaluate_test.sh`, after every run is done. | Pre-registration; no test-set tuning. |
| D-P1.3-5 | Runs go to the Slurm `preempt` partition with requeue, auto-resume and atomic checkpoints. | It is the only partition available to this account. Resume is deterministic up to the epoch boundary, and restarts are logged in `run_info_restartN.json`. |

## Incidents during the run (no protocol change)

- Array task 10 (E1_mnv3 seed 11) died at start-up on node babel-m5-32 with `CUDA unknown error`,
  before any epoch. It was resubmitted unchanged as job 11364835, excluding that node.
