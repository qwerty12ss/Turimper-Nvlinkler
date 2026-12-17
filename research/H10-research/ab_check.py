#!/usr/bin/env python3
"""Paired H9/H10 admission test. One preselected candidate per CSV."""
import argparse
import csv
import math
import random
import statistics
import sys
from collections import defaultdict

FIELDS = """task_id,family,request_id,variant,k,mode,repeat,order,prompt,image,cached_a,cached_b,ids_equal,logits_equal,task_ok_a,task_ok_b,tokens_a,tokens_b,windows_a,windows_b,accepted_a,accepted_b,prefill_s_a,prefill_s_b,decode_s_a,decode_s_b""".split(',')
CELLS = [(k, mode) for k in (128, 256, 512) for mode in ('cold', 'APC')]
MIN_TASKS = 12
MIN_FAMILIES = 4
TRIALS = 10000
THRESHOLD = .02


def check(ok, why):
    if not ok:
        raise ValueError(why)


def parse(rows, goal='kernel'):
    groups = defaultdict(lambda: defaultdict(dict))
    families, requests, variants = {}, {}, set()
    errors = []
    inputs = {}
    for line, row in enumerate(rows, 2):
        try:
            check(set(row) == set(FIELDS) and all(v and v.strip() == v for v in row.values()),
                  'пустое поле, пробелы по краям или неверное число колонок')
            task, family, request = (row[x] for x in ('task_id','family','request_id'))
            variants.add(row['variant'])
            check(row['variant'] != 'H9' and len(variants) == 1, 'нужен один кандидат против H9')
            check(families.setdefault(task, family) == family, 'задача сменила семейство')
            k, mode = int(row['k']), row['mode']
            cell = k, mode
            check(cell in CELLS, 'неизвестный контекст или режим')
            prompt, image = int(row['prompt']), int(row['image'])
            check(prompt == k*1024 and 0 < image < prompt, 'длина или изображение')
            check(requests.setdefault(request, (task,k,image)) == (task,k,image),
                  'один запрос посчитан как разные задачи или входы')
            check(inputs.setdefault((task,k), request) == request, 'вход различается между cold и APC')
            repeat, order = int(row['repeat']), row['order']
            pairs = groups[cell][task]
            check(repeat > 0 and repeat not in pairs and order in ('AB','BA'), 'повтор или порядок')
            if pairs:
                check(next(iter(pairs.values()))[0] == request, 'запрос меняется между повторами')
            flags = ('ids_equal','logits_equal','task_ok_a','task_ok_b')
            for f in flags:
                check(row[f] in ('0','1'), f)
                if row[f] != '1':
                    errors.append((line, f))
            data = []
            for side in ('a','b'):
                tokens, windows, accepted, cached = (int(row[key+'_'+side])
                                                    for key in ('tokens','windows','accepted','cached'))
                check(tokens > 1 and windows > 0 and 0 <= accepted <= 7*windows, 'счётчики K7')
                check((cached == 0 if mode=='cold' else 0 < cached < prompt), 'попадания APC')
                pp, dec = (float(row[key+'_s_'+side]) for key in ('prefill','decode'))
                check(all(math.isfinite(x) and x>0 for x in (pp, dec)), 'время')
                data.append((tokens, windows, accepted, cached, pp, dec))
            a,b = data
            if any(abs(t-1-w-n)>8 for t,w,n,_,_,_ in data):
                errors.append((line, 'проверить терминальную поправку K7'))
            if a[0]!=b[0] or a[3]!=b[3] or (goal!='draft' and a[1:3]!=b[1:3]):
                errors.append((line, 'число токенов, окон, принятых или кэш'))
            # H9 counts the first output token in prefill. Positive is better for all metrics.
            metrics = ((b[0]-1)*a[5]/((a[0]-1)*b[5])-1, 1-b[4]/a[4],
                       1-(b[5]*a[1])/(a[5]*b[1]), b[2]/(7*b[1])-a[2]/(7*a[1]))
            check(all(math.isfinite(x) for x in metrics), 'нечисловая метрика')
            pairs[repeat] = (request, order, metrics)
        except (ValueError,TypeError,OverflowError,ZeroDivisionError) as exc:
            raise ValueError(f'строка {line}, {exc}') from exc
    check(groups, 'нет данных')
    return groups, families, errors, variants.pop()


def summarize(tasks, rng, trials):
    # Balance AB/BA within each task, then give each independent task one vote.
    averages = []
    balanced = True
    for task in sorted(tasks):
        pairs = tasks[task]
        values = []
        for order in ('AB','BA'):
            values_order = [x[2] for x in pairs.values() if x[1] == order]
            if not values_order:
                balanced = False
                continue
            values.append(tuple(statistics.median(col) for col in zip(*values_order)))
        averages.append(tuple(statistics.mean(col) for col in zip(*values)))
    n = len(averages)
    dist = [[],[],[],[]]
    for _ in range(trials):
        sample = rng.choices(averages, k=n)
        for out, col in zip(dist, zip(*sample)):
            out.append(sum(col)/n)
    for d in dist:
        d.sort()
    result = []
    for col,d in zip(zip(*averages),dist):
        result.append((sum(col)/n,d[int(.025*trials)],d[math.ceil(.975*trials)-1]))
    return balanced, result


def evaluate(rows, trials=TRIALS, emit=print, goal='kernel'):
    groups, families, errors, variant = parse(rows, goal)
    emit(f'H9 → {variant}. Режим {goal}. Эффекты в %, в скобках 95% интервалы по задачам.')
    emit('Длина / режим | задач | семейств | рост декода | сокращение префила | сокращение окна | принятие, п.п.')
    enough = True
    win = True
    rng = random.Random(7510)
    for k,mode in CELLS:
        tasks = groups.get((k,mode), {})
        if not tasks:
            emit(f'{k}K {mode} | нет данных')
            enough = False
            continue
        balanced, result = summarize(tasks, rng, trials)
        nf = len({families[t] for t in tasks})
        full = len(tasks) == len(families) and len(tasks)>=MIN_TASKS and nf>=MIN_FAMILIES and balanced
        enough &= full
        if goal=='prefill':
            win &= result[0][1] > -THRESHOLD and result[1][1] > (THRESHOLD if mode=='cold' else -THRESHOLD)
        else:
            win &= result[0][1] > THRESHOLD and result[1][1] > -THRESHOLD
        report = ' | '.join(f'{v*100:+.3f} [{lo*100:+.3f}, {hi*100:+.3f}]' for v,lo,hi in result)
        emit(f'{k}K {mode} | {len(tasks)} | {nf} | {report}' + ('' if full else ' | разведка'))
    if errors:
        emit(f'ОТКАЗ. Нарушений {len(errors)}. Первые строки и причины {errors[:8]}')
        return 2
    if not enough:
        emit('НЕДОСТАТОЧНО ДАННЫХ. Нужна полная матрица задач, семейств и порядков AB/BA.')
        return 1
    if not win:
        emit('ПРЕИМУЩЕСТВО НЕ ДОКАЗАНО. Не пройдена граница декода или префила.')
        return 1
    emit('ПРОЙДЕНО. Основная метрика и допуски выдержаны по выбранному протоколу.')
    return 0


def self_test():
    def case(n):
        for i in range(n):
            for k,mode in CELLS:
                cached = 0 if mode=='cold' else 1024
                for repeat, order in enumerate(('AB','BA'),1):
                    yield dict(zip(FIELDS,map(str,[i,i%4,f'{i}-{k}','test',k,mode,repeat,order,
                            k*1024,1024,cached,cached,1,1,1,1,101,101,25,25,75,75,5,5,10,9])))
    def run(data):
        return evaluate(data,200,lambda _:None)
    base = list(case(MIN_TASKS))
    check(run(base)==0, 'полная матрица')
    check(run(list(case(1)))==1, 'одна задача')
    check(run(base[:-1])==1, 'нет обратного порядка')
    check(run([dict(r,decode_s_b='10') for r in base])==1, 'нет выигрыша')
    check(run([dict(r,prefill_s_b='6') for r in base])==1, 'регрессия префила')
    for key in ('logits_equal','task_ok_b','ids_equal','accepted_b'):
        check(run([dict(base[0],**{key:'0'})]+base[1:])==2, key)
    try:
        run(base+[base[0]])
    except ValueError:
        pass
    else:
        raise ValueError('принят дубликат')
    other=[dict(r,windows_b='22',accepted_b='78') for r in base]
    check(run(other)==2 and evaluate(other,200,lambda _:None,'draft')==0,'ветви драфтера')
    check(evaluate([dict(r,prefill_s_b='4',decode_s_b='10') for r in base],200,lambda _:None,'prefill')==0,'префил')
    check(evaluate(base,200,lambda _:None,'prefill')==1,'нет выигрыша префила')
    print('OK')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',nargs='?')
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--header',action='store_true')
    parser.add_argument('--goal',choices=('kernel','draft','prefill'),default='kernel')
    args=parser.parse_args()
    if args.self_test:
        self_test()
    elif args.header:
        print(','.join(FIELDS))
    elif args.csv:
        with open(args.csv, newline='', encoding='utf-8-sig') as f:
            reader=csv.DictReader(f)
            check(reader.fieldnames==FIELDS, 'заголовок не соответствует --header')
            return evaluate(reader,goal=args.goal)
    else:
        parser.error('укажите CSV, --header или --self-test')
    return 0


if __name__=='__main__':
    try:
        sys.exit(main())
    except (OSError,ValueError,csv.Error) as e:
        print('Ошибка ввода,',e,file=sys.stderr)
        sys.exit(2)
