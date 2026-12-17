import os,subprocess,sys,secrets,signal,time,contextlib,asyncio
from pathlib import Path
sys.path.insert(0,str(Path('../..').resolve()))
from run_local_probe import GPUS,MINING_SOCKET,IMAGE,mining_pause
from gpu_priority import acquire_async
def ram():return int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])//1048576
with contextlib.ExitStack() as stack:
 ticket=asyncio.run(acquire_async(GPUS,IMAGE,'TP2 H18 A-B lab',1800,exclusive_ram=False))
 stack.callback(ticket.close)
 if Path(MINING_SOCKET).is_socket():stack.enter_context(mining_pause(GPUS))
 main=sys.argv[1]=='serve.py'
 if main and ram()<90:sys.exit('RAM below 90 GiB')
 key=secrets.token_hex(24)
 if main:Path('state/key').write_text(key)
 proc=subprocess.Popen([sys.executable,'-u',*sys.argv[1:]],start_new_session=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':','.join(GPUS),'VLLM_API_KEY':key})
 try:
  while proc.poll() is None and not Path(os.environ["U"],"ABORT_HARDWARE").exists():
   if ticket.other_waiting(higher_only=True) or ram()<12:print('yielding',ram(),flush=True);break
   time.sleep(.8)
 finally:
  if proc.poll() is None:
   os.killpg(proc.pid,signal.SIGTERM)
   try:proc.wait(timeout=35)
   except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL)
 sys.exit(proc.wait())
