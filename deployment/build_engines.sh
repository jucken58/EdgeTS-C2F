#!/bin/bash
# Build the TensorRT FP16 engines used in the paper on the Jetson (TensorRT 8.5, trtexec on PATH, Ultralytics 8.4.166).
# Usage: bash build_engines.sh WEIGHTS_DIR ENGINE_DIR [MODEL=yolo11n]
# Engine latency does not depend on the weights, so seed 0 is used for every engine.
set -eu
W=$1; E=$2; MODEL=${3:-yolo11n}; mkdir -p $E; HERE=$(cd $(dirname $0) && pwd)
export_onnx() {  # name weights imgsz batch
  local d=$E/$1; mkdir -p $d; cp $2 $d/model.pt
  ( cd $d && yolo export model=model.pt format=onnx imgsz=$3 opset=17 simplify=True dynamic=False batch=$4 > export.log 2>&1 )
}
build() { trtexec --onnx=$1 --saveEngine=$2 --fp16 --memPoolSize=workspace:2048 > ${2%.engine}.log 2>&1 || { echo "FAILED $2 (see ${2%.engine}.log)"; exit 1; }; echo "built $2"; }
# name | weights (input size of the training) | network input | batch | raw input of the fused engine
ITEMS="F640 640 640 1 2048
F896 896 896 1 2048
F1024 1024 1024 1 2048
F1280 1280 1280 1 2048
R1 1280 640 1 1024
R2 1280 640 2 1024
SA 1280 640 9 1024
SB 1024 640 4 1280"
echo "$ITEMS" | while read N WS S B RAW; do
  [ "$MODEL" != yolo11n ] && [[ "$N" == F896 || "$N" == F1024 || "$N" == SA || "$N" == SB ]] && continue   # YOLO11s: 640, 1280 and refiner only
  [ -f $W/${MODEL}_${WS}_s0.pt ] || { echo "skip $N (no ${MODEL}_${WS}_s0.pt)"; continue; }
  [ -s $E/$N/fp16.engine ] && [ -s $E/$N/fused_fp16.engine ] && { echo "skip $N (already built)"; continue; }
  export_onnx $N $W/${MODEL}_${WS}_s0.pt $S $B
  build $E/$N/model.onnx $E/$N/fp16.engine                                                  # standard pipeline
  python3 $HERE/fuse_onnx.py $E/$N/model.onnx $E/$N/fused.onnx --raw $RAW && build $E/$N/fused.onnx $E/$N/fused_fp16.engine   # fused pipeline
done
