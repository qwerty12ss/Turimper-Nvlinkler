rowsD=obs('dualcheckk128m24007',128,24007,'audit',1,shadow=1)
compare(read(U/'results'/ref/'results.jsonl')[0],rowsD[0])
marksD=[line for line in (W/'engine.log').read_text(errors='replace').splitlines() if line.startswith('MoE24') and line.split()[2]=='7']
(F/'data/dualcheck.log').write_text('\n'.join(marksD)+'\n')
for rankD in (0,1):
    assert f'MoE24 {rankD} 7 1120 1120 2240 0' in marksD,marksD
for m in (24005,24006,24007):
    proof(128,m,'pilot',ref)
    choices[m]=series(128,m,'trial')
log('dual results',choices)
