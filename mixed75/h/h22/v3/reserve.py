import os,subprocess,sys
for task in ['v3/test_tp.py','v3/test_actual.py','v3/profile.py']:
    subprocess.run([sys.executable,'-u','-B',task],check=True)
