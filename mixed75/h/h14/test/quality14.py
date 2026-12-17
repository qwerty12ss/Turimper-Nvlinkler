"""Use the pinned historical offline grader; submitted text is data in its isolated child process."""
from pathlib import Path
import os,json,csv,importlib.util,sys
D=Path(__file__).parent
perf=Path(os.environ['p'])
module_spec=importlib.util.spec_from_file_location('offline_judge',perf/'tp2-H10-combo-1215/archive/judge.py')
judge=importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(judge)
def score(k,t,folder):
    expected=json.loads((perf/'tp2-draft-1215/results'/f'free-H-{k}_{t}/result.json').read_text())['quality']['tests']
    return judge.score((folder/f'{t}.txt').read_bytes(),t,expected)
if __name__=='__main__':
    rows=[]
    for f in sorted((D/'results').glob('*/row.json')):
        r=json.loads(f.read_text())
        if r['phase']!='cold':continue
        row=dict(k=r['k'],task=r['task'],engine=r['engine'],**score(r['k'],r['task'],f.parent))
        print(*row.values())
        rows.append(row)
    if rows:
        with (D/'quality.csv').open('w',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
