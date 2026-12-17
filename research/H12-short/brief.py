"""Short probes only; the HF client never sets a token or reasoning cap."""
import time,os,json,hashlib,sys,secrets,struct,statistics,contextlib,requests,datetime,re
from pathlib import Path
src=Path(__file__).resolve().parent
old=src.parent/'H11-tests'
store=Path(os.environ['h12'])
# The models never see run identifiers. Use a fresh cache salt per experiment group.
sys.path.insert(0,str(old/'apc'))
import client as C
from inputs import Case,Data
E=Path.cwd()
assert E.name=='tp2-H11-H11F-engine-1216' or E.name.startswith('tp2-H12-')
assert E.parent==store.parent and E.resolve()==E and (E/'state/key').is_file()
C.ENG=E
h=hashlib.sha256
def sha(x):return h(x).hexdigest()
raw=Path((Path(os.environ['lab'])/'private_path').read_text().strip())
trace=Path((Path(os.environ['lab'])/'trace_path').read_text().strip())
assert raw.parent==Path('/dev/shm') and raw.resolve()==raw and raw.name.startswith('tp2h11-')
assert trace.parent==Path('/dev/shm') and trace.resolve()==trace and trace.name.startswith('h11-k7.')
base=(E/'draft_fit.bin').read_bytes()
assert sha(base).startswith('89dc8bfe0aef4b19') and len(base)==240
def atomic(p,x):
    tmp=p.with_name(p.name+'.h12tmp')
    if type(x)==bytes: tmp.write_bytes(x)
    else: tmp.write_text(str(x))
    tmp.replace(p)
def flags():
    assert not (E/'STOP').exists() and (E/'draft_diag').read_text()=='0'
    return (E/'engine.log').stat().st_size
C.flags=flags
jobs={
 'hash':'На Python напиши одну маленькую функцию для подсчёта SHA-256 файла по частям. В ответе только функция с импортами, без пояснений.',
 'artword':'Для музейной подписи к рисунку на картинке придумай два названия по-русски и под каждым короткую фразу о композиции. Без вступления.',
 'cost':'Рассчитай сумму заказа из 3 книг по 480 рублей со скидкой 15% и доставкой 190. Ответь вычислением в одну строку.',
 'sql':'На PostgreSQL из таблицы sales(shop,dt,amount) выбери три магазина с максимальной выручкой в марте 2026 года. При равной выручке сортируй по shop. Только один SQL-запрос.',
 'color':'Верни JSON с ключами animal, colors, direction для изображения. В colors три приблизительных цвета в HEX, остальные поля на русском. Без комментариев.',
 'review':'Проанализируй только этот фрагмент на Python: def add(x, items=[]): items.append(x); return items. Назови один дефект и приведи исправленную функцию, коротко.',
 'log':'Переведи на русский техническую запись: "The replication lag dropped to 12 ms after we moved the write queue to the local SSD. Three replicas still need a restart." Только перевод.',
 'trail':'Известно, что поезд движется от А через Б и В к Г. Участки занимают 27, 38 и 16 минут. Поезд стоял на Б 3 минуты, на В 7. Отправление в 18:12. Напиши время прибытия и короткое обоснование.',
 'html':'Покажи только фрагмент HTML для доступного поля ввода количества от 1 до 8. Русская метка, начальное значение 2, имя qty, обязательный ввод.',
 'text':'Сделай из записи «сегодня курьер будет с 12 до 14, не забудь паспорт, можно проверить до оплаты» одно вежливое уведомление без канцеляризмов.',
 'pylist':'Напиши тест pytest на граничные значения для функции clamp(n,lo,hi) с насыщением по краям. Три случая, параметризация, без пояснений.',
 'graph':'Есть три ребра графа A→B, A→C, B→D и ещё C→D. Перечисли все топологические порядки этого графа. По одному порядку на строку.'}
from jobs import extra
train=list(jobs)
jobs.update(extra)
from jobs import more
jobs.update(more)
from jobs import edits
jobs.update(edits)
from diverse import mixed
jobs.update(mixed)
from stress import probe
jobs.update(probe)
def setup(v,suffix):
    global fit
    assert (E/'state/key').exists() and not (E/'STOP').exists()
    z=raw/'brief'/suffix;z.mkdir(parents=True,exist_ok=True)
    meter=v.endswith('_meter')
    v=v.removesuffix('_meter')
    fit=base
    if (src/'fits'/f'{v}.bin').is_file():fit=(src/'fits'/f'{v}.bin').read_bytes()
    if (E/'draft_fit.bin').read_bytes()!=fit:atomic(E/'draft_fit.bin',fit)
    if E.name.startswith('tp2-H11-H11F-'):
        atomic(E/'far11.mode',{'fg4':5,'fg8':1,'fg16':2}.get(v,0))
        f=E/'rank11.f16'
        if v=='rank':
            w=(trace/'rank11.f16').read_bytes()
            assert sha(w).startswith('0cf8307b8218de47')
            atomic(f,w)
        elif f.exists():
            assert sha(f.read_bytes()).startswith('0cf8307b8218de47'); f.unlink()
    if (src/'configure.py').is_file():
        import configure
        configure.activate(E,v,z)
    for k,val in {'draft_mode':3,'draft_diag':0,'state/mode':'B','which6':'B','active7.json':json.dumps(dict(mode='L',meter=meter,audit=False,path=str(z))),'audit_path':'','ceiling':32,'job':'mini-'+suffix}.items():atomic(E/k,val)
    return z
def reset():
    atomic(E/'draft_fit.bin',base)
    setup('base','idle')
def main():
    name=sys.argv[1]
    assert re.fullmatch('[a-zA-Z0-9_-]+',name)
    root=src/'runs'/name
    root.mkdir(exist_ok=False,parents=True)
    cases=sys.argv[2].split(',') if sys.argv[2]!='all' else train
    opts=sys.argv[3].split(',')
    n=int(sys.argv[4])
    salt=secrets.token_hex(24)
    seen={};history=[]
    data=Data();C.memory()
    ref={}
    with requests.Session() as s:
        s.trust_env=False;s.headers['Authorization']='Bearer '+(E/'state/key').read_text()
        m=0
        def once(label,v,rep):
            nonlocal m
            assert not (store/'STOP').exists() and time.time()<1797397050
            c=Case(label,'F',jobs[label])
            effective=v
            if v=='turn_lex':
                assert name in ('r6-scripts','r6-confirm')
                from turn_lex import choose
                effective=choose(jobs[label])
            z=setup(effective,f'{name}-{m}')
            off=flags()
            r=C.run_case(s,data,c,secrets.token_hex(24) if name.startswith('far-') else salt,history,seen)
            log=C.peek(off)
            assert r['graph_B'] and r['arm_L'] and r['qsa_B'] and r.get('mismatch')==0 and r['usage_ok'] and r['cache_safe'] and r['stopped'] and not r['preemptions'],r
            assert log.count('H10 draft stage 3 diag 0 fit '+sha(fit)[:16])>=2
            if E.name.startswith('tp2-H11-H11F-'):
                assert log.count('H11 active selector '+('0cf8307b8218de47' if v.startswith('rank') else '5871879576c79b87'))>=2
                fmode={'fg4':5,'fg8':1,'fg16':2}.get(v.removesuffix('_meter'),0)
                assert log.count('H11 far mode '+str(fmode)+' ')>=2 and (fmode==0 or r['cached']==0)
                if fmode:
                    stats=[json.loads(i) for i in re.findall(r'H11 far status .*?tokens\] (\[[0-9, ]+\])',log)]
                    assert len(stats)==2 and stats[0]==stats[1] and stats[0][5]>0 and stats[0][6]==0,stats
                    assert stats[0][5]==stats[0][3]*int(v[2:])
            key=c.images,c.task,c.effort
            # clear this entry after each request to retain an aggregate hash only
            ids,txt,first=seen.pop(key)
            hd=sha(struct.pack('<%di'%len(ids),*ids))
            ref.setdefault(label,hd)
            if E.name.startswith('tp2-H12-'):
                import configure
                configure.check(log,effective)
            events={}
            if v.endswith('_meter'):
                import numpy as np
                for g in range(2):
                    a=np.load(z/f'times{g}.npy')
                    np.save(root/f'g{g}-{m}.npy',a)
                    events[f'ms{g}']=list(map(float,np.percentile(a,[10,50,90,99])))
            info={k:r[k] for k in ['case','generated','image_tokens','prompt','cached','reasoning','decode_s','decode_tps','accepted_pct','window_ms','windows','drafted','accepted','ttft_s','prefill_s','recorded_windows','branched']}
            info.update(idx=m,rep=rep,name=name,variant=v,effective=effective,ref_equal=hd==ref[label],ids_sha256=hd,text_sha256=sha(txt.encode()),fit=sha(fit)[:16],time=time.time(),**events)
            choices=re.findall(r'H12 lex (\d+) rank ([01]) base (\d+) requested (\d+) active (\d+)',log)
            if choices:
                assert len(set(q[4] for q in choices))==1 and {q[1] for q in choices}=={'0','1'}
                info.update(lex_requested=int(choices[0][3]),lex_active=int(choices[0][4]))
            with (root/'runs.jsonl').open('a') as f:f.write(json.dumps(info)+'\n')
            print(m,label,v,info['generated'],info['cached'],*(round(info[x],4) for x in ('window_ms','accepted_pct','decode_tps')),info['ref_equal'],flush=True)
            m+=1
            if len(history)>2:history.pop(0)
            if hd!=ref[label] and os.getenv('STRICT_IDS','1')=='1':raise RuntimeError(('ID difference',label,v))
        once('text','base',-1)
        for i in range(n):
            for j,label in enumerate(cases):
                order=opts if (i+j)%2==0 else opts[::-1]
                for v in order:once(label,v,i)
        (root/'done').touch()
if __name__=='__main__':
    try:main()
    finally:
        if not (E/'STOP').exists():reset()
