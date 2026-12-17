def safe_run(fn):
    try:fn()
    except Exception:
        import traceback
        traceback.print_exc()
        log('pause after diagnostic failure')
        return False
    return True
if safe_run(lambda:first(251)):
    safe_run(lambda:cycle(256,251,True))
