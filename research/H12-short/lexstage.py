from sixth import *
def stage6(label):
    src6=load(label+'-initial')
    if not src6['lex']:
        assert 'H12 lex' in (engine/'d7.py').read_text()
        # A separate set of paired tests with fixed ranks including the original map.
        old=load(label+'-selected')
        p5=load('r5-short')['candidate']
        v=uniq([old['best'],p5,'p38','p44','p71'])
        v=[x for x in v if x!='base'][:4]
        controls=uniq([p5,'p38',v[0]])
        cross=uniq(controls+[lexical(x,n) for x in v for n in (1,2,3)])
        freeze(label+'-lex-list',cross)
        a=run(label+'-lex-ab',A+B,cross)
        leaders=[next(x['variant'] for x in a if configure.policy(x['variant'])//100==i) for i in [1,2,3]]
        second=uniq(controls+leaders+shortlist(a,4))
        b=run(label+'-lex-c',C,second)
        joint2=joint([a,b])
        stats.save(src/(label+'-lex-ab-c.csv'),joint2)
        leads=[next(x['variant'] for x in joint2 if configure.policy(x['variant'])//100==i) for i in [1,2,3]]
        choices=uniq(controls+leads+[x['variant'] for x in joint2[:2]])
        freeze(label+'-lex-advanced',choices)
        c=run(label+'-lex-more',list(more),choices)
        d=run(label+'-lex-edit',list(edits),choices)
        e=run(label+'-lex-mixed',list(mixed),choices)
        rank=joint([a,b,c,d,e])
        stats.save(src/(label+'-lex-finalists.csv'),rank)
        passed=[k['variant'] for k in rank if qualified(k)]
        lexical_passed=[v for v in passed if configure.policy(v)>=100]
        backup=[k['variant'] for k in rank if k['score']>0 and k['weighted']>0 and k['saved']>0]
        ranked=uniq(passed+old['passing'])
        freeze(label+'-lex-winners',dict(best=(ranked or ['base'])[0],passing=ranked,lex=lexical_passed,backup=backup))
        log('LEX',rank[:5])
