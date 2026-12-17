"""Append gate benchmark results without conflating projection and routing."""
import csv,statistics as st,hashlib,json
def gate_report(body,h,num):
    d=h/'gate16-results'
    if not (d/'pass.sha256').is_file():return
    for line in (d/'pass.sha256').read_text().splitlines():
        sig,name=line.split()
        assert (h/name).resolve().is_relative_to(h)
        assert sig==hashlib.sha256((h/name).read_bytes()).hexdigest(),name
    c=json.loads((d/'choice.json').read_text())
    checks=list(csv.DictReader(open(d/'projection.csv')))
    allowed=[r for r in checks if int(r['real_bitdiff'])==int(r['stress_bitdiff'])==0]
    ok=set.intersection(*[{r['variant'] for r in allowed if int(r['gpu'])==g} for g in (3,4)])
    body.extend(['','## Проекция маршрутизатора','',
        f"Из {len(checks)//2} вариантов полную проверку битов логитов на обоих рангах прошли {len(ok)}. Проверялись 40 матриц на трёх архивных снимках признаков и 86 дополнительных входов на каждом ранге. Все исходные числа в [projection.csv](gate16-results/projection.csv).",''])
    if not ok:
        body.extend(['Оставлена исходная проекция. Замер скорости несовпавших вариантов не проводился.',''])
        return
    z=list(csv.DictReader(open(d/'summary.csv')))
    body.extend(['Время в мкс на 40 слоёв. В строки с маршрутизацией включены выбор top8, план, а также обновление LRU смешанных слоёв при полных попаданиях. Проекции экспертов и связь TP2 здесь исключены.','',
        '| Вариант | Участок | Штатный | Опыт | Экономия | Минимум | Победы |',
        '|---|---|---:|---:|---:|---:|---:|'])
    for name in sorted(c['scores']):
        for op in ('projection','route'):
            group=[r for r in z if r['variant']==name and r['op']==op]
            assert name in ok and len(group)==6 and all(r['stage']=='verify' for r in group)
            med=lambda k:num(st.median(float(q[k]) for q in group),k=='saved_us')
            v=c['scores'][name][op]
            tag='Проекция' if op=='projection' else 'С маршрутизацией'
            body.append(f"| {name} | {tag} | {med('base_us')} | {med('candidate_us')} | {med('saved_us')} | {num(v['floor'],True)} | {v['wins']}/{v['pairs']} |")
    body.extend(['',f"Выбран {c['selected']}." if c['selected'] else 'Оставлена исходная проекция.',''])
