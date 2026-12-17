exec(compile((F/'campaign.py').read_text(),'campaign.py','exec'),globals())
ref=proof(128,base,'ref')
rows24=obs('shadowk128m24003',128,24003,'audit',1,shadow=1)
compare(read(U/'results'/ref/'results.jsonl')[0],rows24[0])
marks24=[line for line in (W/'engine.log').read_text(errors='replace').splitlines() if line.startswith(('MoEshape','MoE24'))]
(F/'data/shadow.log').write_text('\n'.join(marks24)+'\n')
for rank24 in (0,1):
    assert f'MoE24 {rank24} 3 1120 1120 2240 0' in marks24,marks24
