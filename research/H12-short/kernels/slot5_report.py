"""Summarize measured choices, preserving their per-series denominators."""
import csv,json,statistics as st
def slot5(h,num):
    stages=('gate16','words','stripes','active13','bank2')
    if not all((h/(name+'-results')/'pass.sha256').is_file() for name in stages):return []
    rows=[];elapsed=0.
    for name in stages:
        d=h/(name+'-results')
        c=json.loads((d/'choice.json').read_text())
        assert c['r5']==dict(merged=110001,grouped=111182,keep=4)
        checks=('projection.csv','verify-route-checks.csv','verify-projection-checks.csv') if name=='gate16' else ('edge.csv','screen-checks.csv','checks.csv')
        for f in checks:
            items=list(csv.DictReader(open(d/f)))
            assert items and all(int(x[k])==0 for x in items for k in x if 'bitdiff' in k)
            if f==checks[0]:n=len({x['variant'] for x in items}-{'H11K'})
        times=list(csv.DictReader(open(d/'summary.csv')))
        elapsed+=c['elapsed_sec']
        if name=='gate16':
            assert c['selected']=='g618321'
            key=c['selected'];report=c['scores'][key]
            for part in ('projection','route'):
                s=report[part]
                a=[r for r in times if r['variant']==key and r['op']==part]
                rows.append(dict(stage=name,part=part,variant=key,screened=n,selected=True,
                    elapsed_s=c['elapsed_sec'] if part=='projection' else '',
                    base_us=st.median(float(t['base_us']) for t in a),test_us=st.median(float(t['candidate_us']) for t in a),
                    saved_us=s['median'],min_us=s['floor'],holdout_us=s['hold_median'],hit_us='',miss_us='',
                    wins=s['wins'],pairs=s['pairs'],hold_wins=s['hold_wins'],hold_pairs=s['hold_pairs']))
        else:
            assert c['selected']=='unchanged' and (c['control']['merged'],c['control']['grouped'])==(110001,111182)
            key,report=max(c['scores'].items(),key=lambda i:i[1]['overall']['median'])
            a=[r for r in times if r['variant']==key]
            s=report['overall'];u=report['holdout']
            rows.append(dict(stage=name,part='full',variant=key,screened=n,selected=False,elapsed_s=c['elapsed_sec'],
                base_us=st.median(float(t['base_us']) for t in a),test_us=st.median(float(t['candidate_us']) for t in a),
                saved_us=s['median'],min_us=s['floor'],holdout_us=u['median'],hit_us=report['hit']['median'],miss_us=report['miss']['median'],
                wins=s['wins'],pairs=s['rounds'],hold_wins=u['wins'],hold_pairs=u['rounds']))
    with (h/'slot5.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    text=['## Пятый слот','',
          '**В R6 добавлена только проекция `mlp.gate` g618321.** Вариант использует 8 варпов, развёртку 32, перестановку операндов MMA и подсказки L1. Сохранены W13 110001, W2 111182 и LRU keep4 из R5. В таблице показан лучший по общей медиане финалист каждой серии. Время в мкс, длительность серий в секундах. [Данные по группам](slot5.csv).','',
          '| Участок | Вариантов в отборе | Секунд | Контроль | Опыт | Экономия | Вне отбора | Победы |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for i,r in enumerate(rows):
        label=['Проекция','С маршрутизацией','PRMT','Полосы W13','Активные строки W13','Банки W2'][i]
        sec=f"{r['elapsed_s']:.2f}".replace('.',',') if i!=1 else 'включено'
        count=r['screened'] if i!=1 else 'те же'
        text.append(f"| {label} | {count} | {sec} | {num(r['base_us'])} | {num(r['test_us'])} | {num(r['saved_us'],True)} | {num(r['holdout_us'],True)} | {r['wins']}/{r['pairs']} |")
    text+=['',('Суммарно %.2f с внутри тестов, без очереди и запуска процессов. Битовых расхождений в проверенных промежуточных данных нет.'%elapsed).replace('.',',',1),'',
           'Для `gate16` требовались нулевые расхождения логитов, минимум 8 мкс медианного выигрыша на всех группах и отдельно на отложенных архивах 256/512, плюс в каждой из шести групп и минимум 78% побед в обеих выборках. Условия применялись отдельно к проекции и к проекции с маршрутизацией. Строки перекрываются, складывать их нельзя. Измерены 40 слоёв при попаданиях LRU, без вычисления экспертов и обмена TP2.','',
           'Для остальных четырёх серий проверяли 38 смешанных слоёв от top8 до суммы с LRU. Нужны медианы от 8 мкс в общей и отложенной выборках, плюс в 21/24 и 16/18 группах соответственно, не менее ⅔ побед, худшая группа от −5 мкс и от 6 мкс отдельно на попаданиях и промахах. У полос W13 общая медиана 7,968 мкс. Несмотря на 308 побед, до заранее заданного порога не хватило 0,032 мкс. У W2 даже лучший финалист замедлил участок. Это микротесты на архивных данных, по которым нельзя определить изменение принятия, KLD или скорости генерации.','',
           '## Подтверждённые сравнения по сериям','']
    return text
