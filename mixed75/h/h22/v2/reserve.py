import os,subprocess,sys
for task in ['v2/test_tp.py','v2/test_actual.py']:
    subprocess.run([sys.executable,'-u','-B',task],check=True)
