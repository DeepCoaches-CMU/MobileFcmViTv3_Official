**Pipeline latency on a server CPU (AMD EPYC 9354, ONNX Runtime; median / p95 ms; end-to-end = decode + preprocess + inference + postprocess). NOT phone latency.**

| Model / variant | Threads | Size (MB) | Inference | End-to-end |
|---|---|---|---|---|
| MobileFCMViTv3 fp32 | 1 | 19.5 | 31.8 / 32.0 | 38.9 / 42.7 |
| MobileFCMViTv3 fp32 | 4 | 19.5 | 20.5 / 20.7 | 27.6 / 31.1 |
| MobileFCMViTv3 fp16 | 1 | 9.9 | 32.3 / 32.4 | 39.1 / 42.7 |
| MobileFCMViTv3 fp16 | 4 | 9.9 | 37.5 / 38.7 | 44.9 / 48.6 |
| MobileFCMViTv3 int8_dynamic | 1 | 10.9 | 24.9 / 25.0 | 31.6 / 35.2 |
| MobileFCMViTv3 int8_dynamic | 4 | 10.9 | 20.0 / 20.1 | 26.8 / 30.3 |
| MobileNetV3-L fp32 | 1 | 16.8 | 5.0 / 5.1 | 11.6 / 15.2 |
| MobileNetV3-L fp32 | 4 | 16.8 | 3.6 / 3.7 | 10.4 / 14.2 |
