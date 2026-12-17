exec(compile('def proof'+(F/'campaign.py').read_text().split('def proof',1)[1],'campaign24.py','exec'),globals())
m=24013
proof(128,m,'pilot',ref)
choices[m]=series(128,m,'trial')
obs(f'links14k128m{m}',128,m,'timers')
subprocess.run([sys.executable,'-B','timeline.py',str(U),'data'],cwd=F,check=True)
