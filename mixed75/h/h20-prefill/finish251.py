if (F/'data/testk256m0-vs-testagaink256m251.csv').exists():
    if safe_run(lambda:cycle(512,251)):
        safe_run(lambda:monitor(128,251))
