session.auto_slots=(320,312,336)
norm4=continuity(session,'norm4',size=3584)
norm262=continuity(session,'norm262')
for results in (norm4,norm262):
    assert not any(r['different'] for r in results.values())
