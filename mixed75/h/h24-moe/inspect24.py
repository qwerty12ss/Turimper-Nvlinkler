for m in (18171,24001,24007):
    obs(f'links14k128m{m}',128,m,'timers')
subprocess.run([sys.executable,'-B','timeline.py',str(U),'data'],cwd=F,check=True)
