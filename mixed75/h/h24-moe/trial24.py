choices={}
for m in (24001,24002,24009):
    proof(128,m,'pilot',ref)
    choices[m]=series(128,m,'trial')
if choices[24002]>0 and max(choices[24001],choices[24009])>0:
    m=max((24001,24009),key=choices.get)+2
    proof(128,m,'pilot',ref)
    choices[m]=series(128,m,'trial')
log('choices',choices)
