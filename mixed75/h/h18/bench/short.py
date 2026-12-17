from pathlib import Path
import os,sys
T=Path(os.environ['T']);X18=Path(os.environ['X18'])
sys.path[:0]=[str(Path.cwd()),str(X18/'src'),str(T)]
source=(T/'collect.py').read_text().replace("os.environ['T']","os.environ['X18']")
source=source.replace('from session14 import HEADER,read_key,issue','''from session14 import HEADER,read_key,issue,mac
from bank18 import Bank
import transfer18 as wire
identity=secrets.token_bytes(32)
bank=Bank(identity,'SP')''')
source=source.replace("s.headers[HEADER]=issue(read_key(),'short',str(k),s.headers['Authorization'],salt)",'''s.headers.pop(wire.HEADER,None)
            account=mac(identity,'h18/tokenizer','short',str(k),'a')
            s.headers[HEADER]=issue(read_key(),'short',account,s.headers['Authorization'],salt)
            ticket=None
            if 'carry' in kind:
                ticket=bank.begin('short',str(k),'a',s.headers['Authorization'],salt)
                s.headers.update(ticket.headers)''')
source=source.replace('            row=C.run_case(s,data,case,salt,prior,seen)','''            try:
                row=C.run_case(s,data,case,salt,prior,seen)
                if ticket:
                    fb=bank.finish(ticket,'stop' if row['stopped'] else 'failed')
                    row.update(source18=ticket.source,updated18=fb!=ticket.initial)
                    print('H18 transfer',ticket.source,fb!=ticket.initial,flush=True)
            finally:
                if ticket and not ticket.closed:bank.finish(ticket,'error')''')
exec(compile(source,'collect18.py','exec'))
