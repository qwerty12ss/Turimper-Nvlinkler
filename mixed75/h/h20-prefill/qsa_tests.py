def shadow_checked(tag,mode):
    s=(W/'engine.log').read_text(errors='replace')
    flags=re.findall(r'PP20 D3 ([01]) 280 (\d+)',s)
    ok=len(flags)>=4 and all(z[1]=='0' for z in flags[:4])
    if ok:obs(tag,128,mode)
    else:log('inspect QSA shadow',flags[:8])
shadow_checked('qsaH2128',32)
shadow_checked('qsaD3128',4)
obs('paired0u128',128,0,'clean',2)
