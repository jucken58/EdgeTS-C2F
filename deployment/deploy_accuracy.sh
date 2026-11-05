#!/bin/bash
# Test-set predictions of the standard pipeline with the post-processing of the timing runs (single-label NMS, score >= 0.25,
# IoU 0.7, at most 300 boxes); input for analysis/deploy_metrics.py (Section 4.6, Table S18). No timing gate is needed.
# Usage: bash deploy_accuracy.sh ENGINE_DIR IMAGE_DIR OUT_DIR
set -u
E=$1; IMG=$2; O=$3; mkdir -p $O; HERE=$(cd $(dirname $0) && pwd); G="python3 $HERE/gpu_pipe.py"; X=fp16.engine
declare -A M=(
 [full640]="--method full --engine $E/F640/$X"   [full896]="--method full --engine $E/F896/$X"
 [full1024]="--method full --engine $E/F1024/$X" [full1280]="--method full --engine $E/F1280/$X"
 [c2f]="--method c2f --coarse $E/F640/$X --ref1 $E/R1/$X --ref2 $E/R2/$X --win 1024 --K 2 --tau 0.05"
 [sahiA]="--method sahi --tiles $E/SA/$X --tile 1024 --ov 0.2 --merge greedy --merge_conf 0.05"
 [sahiB]="--method sahi --tiles $E/SB/$X --tile 1280 --ov 0.2 --merge nms")
for N in c2f full1280 full1024 full896 full640 sahiA sahiB; do
  $G --mode valacc --deploy --conf 0.25 ${M[$N]} --imgdir $IMG --out $O/test_$N > $O/test_$N.log 2>&1; echo "$N rc=$?"
done
