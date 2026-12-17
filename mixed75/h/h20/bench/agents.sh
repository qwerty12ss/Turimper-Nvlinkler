set -eu
cd "$F"
for t in real1 code1;do
    a=WSP_11,WSP_2_11,WSP_4_11,WSP_8_11,WSP_16_11,WSP_32_11
    if test "$t" = code1;then a=WSP_32_11,WSP_16_11,WSP_8_11,WSP_4_11,WSP_2_11,WSP_11;fi
    bash client.sh replay19 "$t" "p${t:0:1}" "$a" >"$t-p.log" 2>&1
done
bash client.sh profile19 >events.log 2>&1
bash repeat.sh
