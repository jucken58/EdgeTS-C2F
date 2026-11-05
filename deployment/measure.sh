#!/bin/bash
# One gated timing session on the Jetson Xavier NX (20 W 6-core mode, jetson_clocks, desktop off).
# Usage: bash measure.sh ENGINE_DIR IMAGE_DIR OUT_DIR SESSION_ID [standard|fused] [sync|events]
#   sync   (default) stage synchronization; latency and stage times (Tables 3 and 6)  -> OUT_DIR/<pipeline>_s<id>
#   events standard pipeline only: --nosync --events, i.e. uninstrumented latency and CUDA-event engine times for the cost
#          model, plus decode-only runs at the start and the end of the session for the energy baseline   -> OUT_DIR/events_s<id>
# Run three sync sessions per pipeline and two events sessions (SESSION_ID 1, 2, 3); the method order rotates with the
# session id. Needs passwordless sudo for nvpmodel, jetson_clocks and tegrastats.
set -u
E=$1; IMG=$2; SID=$4; PIPE=${5:-standard}; TM=${6:-sync}; HERE=$(cd $(dirname $0) && pwd)
if [ $TM = events ]; then [ $PIPE = standard ] || { echo "events mode needs the standard pipeline"; exit 2; }; O=$3/events_s$SID; FL="--nosync --events"; else O=$3/${PIPE}_s$SID; FL=""; fi
mkdir -p $O
if [ $PIPE = fused ]; then G="python3 $HERE/gpu_pipe_fused.py"; X=fused_fp16.engine; else G="python3 $HERE/gpu_pipe.py"; X=fp16.engine; fi
declare -A M=(
 [full640]="--method full --engine $E/F640/$X"   [full896]="--method full --engine $E/F896/$X"
 [full1024]="--method full --engine $E/F1024/$X" [full1280]="--method full --engine $E/F1280/$X"
 [c2f]="--method c2f --coarse $E/F640/$X --ref1 $E/R1/$X --ref2 $E/R2/$X --win 1024 --K 2 --tau 0.05"
 [sahiA]="--method sahi --tiles $E/SA/$X --tile 1024 --ov 0.2 --merge greedy"
 [sahiB]="--method sahi --tiles $E/SB/$X --tile 1280 --ov 0.2 --merge nms")
[ $PIPE = standard ] && M[sahiA]="${M[sahiA]} --merge_conf 0.05"
gate() {  # abort unless the board is idle: CPU idle >= 90 % and idle VDD_IN <= 5.3 W
  if systemctl is-active --quiet gdm3; then echo "ABORT: desktop running"; exit 3; fi
  sudo -n nvpmodel -m 8 > /dev/null 2>&1; sudo -n jetson_clocks; sleep 30
  top -bn2 -d5 | grep '%Cpu' | tail -1 > $O/idle_check.log
  sudo -n tegrastats --interval 100 --logfile $O/idle_tg.log --start; sleep 10; sudo -n tegrastats --stop
  python3 - $O/idle_check.log $O/idle_tg.log <<'PY' || { echo "ABORT: idle gate"; exit 4; }
import re, sys
idle = float(re.search(r"([\d.]+)\s*id", open(sys.argv[1]).read()).group(1))
v = [int(x) for x in re.findall(r"VDD_IN (\d+)mW", open(sys.argv[2]).read())]; w = sum(v) / len(v) / 1000
print(f"idle CPU {idle:.1f} %, idle VDD_IN {w:.3f} W"); sys.exit(0 if idle >= 90 and w <= 5.3 else 1)
PY
}
trap 'sudo -n tegrastats --stop > /dev/null 2>&1' EXIT
ALL=(full640 c2f sahiA full896 full1024 full1280 sahiB); n=${#ALL[@]}; ORDER=()
for k in $(seq 0 $((n - 1))); do ORDER+=(${ALL[$(( (k + 2 * (SID - 1)) % n ))]}); done
gate
decode() { sleep 60; sudo -n tegrastats --interval 100 --logfile $O/decode_$1_tegrastats.log --start
  $G --mode decodeonly --method full --imgdir $IMG --out $O/decode_$1 > $O/decode_$1.log 2>&1; echo "decode_$1 rc=$?"; sudo -n tegrastats --stop; }
[ $TM = events ] && decode start
for N in "${ORDER[@]}"; do
  set -- ${M[$N]}; ok=1; for t in "$@"; do [[ "$t" == *.engine && ! -f "$t" ]] && ok=0; done; [ $ok = 1 ] || { echo "skip $N (engine missing)"; continue; }
  sleep 60; sudo -n tegrastats --interval 100 --logfile $O/${N}_tegrastats.log --start
  $G --mode valtime ${M[$N]} $FL --imgdir $IMG --out $O/$N > $O/$N.log 2>&1; echo "$N rc=$?"; sudo -n tegrastats --stop
done
[ $TM = events ] && decode end
