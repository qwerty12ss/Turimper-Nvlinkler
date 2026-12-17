from summary import *
baseline=[json.loads(line)for line in open(Path(Path('root').read_text().strip())/'field1/requests.jsonl')]
rows=[]
for name,variant in [('hH15','H15'),('uH17','H17'),('wWSP_11','H19'),('fWSP_11','H22P'),('xWSP_11','H22')]:
    key='field'+name
    if not (D/'results'/f'{key}.jsonl').exists():continue
    data=validated('field1',key)
    for subset in ('all','research','implementation','tests','early','later','engine','dashboard'):
        mini=[r for r,q in zip(data,baseline) if subset=='all' or q['kind']==subset or q['p']==subset or ('early' if q['turn']<3 else 'later')==subset]
        if mini:rows.append(agg(mini,variant,subset))
    total=agg(data,variant,'all')
    print(variant,*[round(total[k],4)for k in ('rate','ms','windows','pct','ttft','wall')])
write('field.csv',rows)
