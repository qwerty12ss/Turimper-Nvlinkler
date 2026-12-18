def warm_suite(session,body,save='warm',limit=96):
    p='Ключевое слово документа — клюква.\n'+body+'\nНазови ключевое слово. Только одно слово.'
    extension=p+' Ответ без точки.'
    edit=p[:len(p)//2]+' Слово «ёж». '+p[len(p)//2:]
    results={}
    for tag,q,reuse in [('cold',p,True),('exact',p,True),('append',extension,True),('edit',edit,True),('append_cold',extension,False),('edit_cold',edit,False),('fresh',p,False)]:
        r=session.ask(q,limit=limit,reuse=reuse)
        print(tag,r["input_tokens"],r["cached"],r["ttft_ms"],r["output_tokens"],r["decode_tps"],repr(r["text"][:50]),r["sha256"][:6])
        results[tag]=r
        (here/'experiments/profile'/(save+'.json')).write_text(json.dumps(results,ensure_ascii=False,indent=2))
    for a,b in [('exact','cold'),('append','append_cold'),('edit','edit_cold'),('cold','fresh')]:
        print(a,b,results[a]['sha256']==results[b]['sha256'])
