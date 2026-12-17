#!/bin/bash
# Called only from the isolated H18 run directory after the signed TP2 server is ready.
set -euo pipefail
umask 077
cd "$X18"
bash short.sh
bash client.sh live18 real1
bash client.sh replay18 real1 r1 H15,H17,S,P,SP
bash client.sh mutation18 real1
bash client.sh holdout code1
bash client.sh replay18 code1 c1 SP,S,H17,H15
bash client.sh replay18 real1 a1 H15,H17,SP audit
bash client.sh replay18 code1 ac1 H15,H17,SP audit
bash client.sh continuous con1 SP,H17,H15
bash client.sh replay18 real1 r1 D
bash client.sh replay18 code1 c1 D
python3 -B export18.py
bash client.sh six18
python3 -B longstats.py
