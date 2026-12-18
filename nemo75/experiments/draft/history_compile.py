"""Add optional temporal priors to the vocabulary experiment."""
from pathlib import Path
import sys
src=Path(sys.argv[1])
s=src.read_text()
a=s.index('        pick<<<1024*mode')
b=s.index('\n    }',a)
s=s[:a]+'''        if(pick_mode==1 && mode==1)shortlist_pair<4096,false>(u);
        else if(pick_mode==1 && mode==2)shortlist_pair<8192,false>(u);
        else if(pick_mode==2 && mode==1)shortlist_pair<4096,true>(u);
        else if(pick_mode==2 && mode==2)shortlist_pair<8192,true>(u);
        else{
'''+s[a:b]+'''
        }'''+s[b:]
s=s.replace('static void dispatch(',Path('experiments/draft/history.cuh').read_text()+'\nstatic void dispatch(')
src.write_text(s)
