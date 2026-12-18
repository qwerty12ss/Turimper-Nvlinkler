# Refresh when the current allocation is the desired one.
session.split_index=True
with guided(session,HISTORY[4]):
    h4=holdout(session,here,'hints_fast',limit=512,control=False,repeat=1)
