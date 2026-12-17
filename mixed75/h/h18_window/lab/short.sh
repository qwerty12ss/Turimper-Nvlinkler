set -eu
export FAST_PLAN=1 GDN14=packed Q14=01 HC14=2 DUO14=1 T="$U"
cd "$Z"
until grep -q 'Application startup complete.' engine.log;do test ! -f STOP;sleep 2;done
for k in 128 256 512;do
   test ! -f "$U/results/$1$k/done" || continue
   bash lab.sh -B "$U/lab/collect.py" "$1$k" "$k" "18:clean:fox,18:clean:fox,18:live1:fox,18:live2:fox,18:live2:fox,18:live1:fox,18:clean:fox,18:audit:fox,18:live1audit:fox,18:live2audit:fox" --new
   bash lab.sh -B "$U/lab/check.py" "$1$k"
done
