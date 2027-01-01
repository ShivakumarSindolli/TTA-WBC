# WBC deployment on the STM32N6570-DK (new files only)

Model: strong_mix_inorm seed 0 (best id_val macro-F1 among the 3 seeds; no test-set number used for the choice).

    src/wbc/hostprep.py        per-image colour normalisation (uint8 -> uint8) and the 8 dihedral views, numpy
    src/wbc/deploy.py          classifier loop shared by host simulation and board: src | tta8 | lame | tta8+lame
    scripts/wbc/export_wbc.py  float ONNX: image -> (logits[5], feature[1280]); no adaptation sites
    scripts/wbc/quantize_wbc.py  int8 QDQ, image encoding (code-128)/127.5, calibration on Raabin train cells only
    scripts/wbc/sim_wbc_int8.py  float vs int8, exact board input path, PBC val subset
    scripts/wbc/make_wbc_bundle.sh  server -> laptop bundle: code, model, 2000 demo PBC cells, SHA256SUMS
    scripts/wbc/compile_wbc.sh + check_io_wbc.py  stedgeai generate + I/O contract (1 u8 input, outputs 5 and 1280)
    scripts/wbc/board_stream_wbc.py  laptop -> board streaming, or --emulate with ONNX Runtime
    tests/wbc_smoke_deploy.sh

Host vs torch parity (synthetic): preprocessing within 1 uint8 code, float probabilities within 4e-8 for src and tta8.
Matek (test) is locked: the sim and board scripts refuse the test split.
