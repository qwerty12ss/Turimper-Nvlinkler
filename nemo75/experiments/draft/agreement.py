from experiments.draft.mtp import MTP
sample_prompts=[
    'Напиши короткий рассказ о метеорологах, которые зимуют в Антарктиде. Примерно 250 слов.',
    'Write a Python function to read a CSV file and print a table of the means and medians for numeric columns. Provide a usage example.',
    'Выпиши числа от 1 до 500 через запятую.',
    'Объясни по шагам, сколько существует способов разбить 12 разных человек на три неразличимые группы по четыре человека. Проверь ответ.',
]
def evaluate(draft,m,session,prompts,limit=224):
    reports=[]
    for q in prompts:
        r=session.ask(q,limit=limit,raw=True)
        p=session.encode(q,'low')
        tokens=p+r['ids']
        m.reset()
        h=bp.prefill(m,tokens,return_hidden=True)
        greedy=draft.argmax(h).tolist()
        agree=sum(int(a==b) for a,b in zip(greedy[len(p)-1:-1],r['ids']))/len(r['ids'])
        res=draft.agreement(h,tokens,len(p))
        res.update(prompt=q,total=len(r['ids']),target_agree=agree,decode_tps=r['decode_tps'])
        reports.append(res)
        print('agreement',len(p),len(r['ids']),round(agree,4),res['cumulative'],round(res['per_window'],3))
        (here/'experiments/draft/agreement.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2))
    return reports
