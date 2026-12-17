if grep -q '^POLICY16 PASS' policy/witness/bench.log;then
  python3 -B policy/gap/install.py "$er3" --undo
  if python3 -B policy/witness/install.py "$er3";then
      sed -i 's/0<=arm<=21/0<=arm<=29/' configure.py
      sed -i 's/p20,p21$/p20,p21,p22,p23,p24,p25,p26,p27,p28,p29/' r3-opt
  else
      python3 -B policy/gap/install.py "$er3"
  fi
  printf '1\n' > "$er3/option13"
fi
