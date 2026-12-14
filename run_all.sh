#!/bin/bash
export TF_CPP_MIN_LOG_LEVEL=2
mkdir -p logs
python3 src/train.py --model A_baseline   --epochs 30 > logs/A_baseline.log 2>&1
python3 src/train.py --model B_regularized --epochs 40 > logs/B_regularized.log 2>&1
python3 src/train.py --model C_final      --epochs 40 > logs/C_final.log 2>&1
echo ALL_DONE > logs/done.txt
