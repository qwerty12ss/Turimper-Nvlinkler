if (F/'data'/'finalk512m0-vs-finalagaink512m1787.csv').exists():
    safe_run(lambda:obs('links14full1787',128,1787,'timers'))
    safe_run(lambda:monitor(256,1787))
    safe_run(lambda:monitor(512,1787))
