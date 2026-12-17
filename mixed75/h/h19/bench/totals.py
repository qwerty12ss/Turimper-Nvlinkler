from aggregate import *
def readtab(n):return list(csv.DictReader((D/'data'/n).open()))
rows=readtab('six.csv')
def pick(arm,phase,k=None):
    return [r for r in rows if r['engine']==arm and r['phase']==phase and (not k or k==r['k'])]
def calc(xs):
    s=lambda k:sum(float(r[k])for r in xs)
    return dict(n=len(xs),tokens=s('generated'),rate=(s('generated')-len(xs))/s('decode_s'),ttft=s('ttft_s')/len(xs),visible=s('visible_stream')/len(xs),wall=s('wall_s'),decode=s('decode_s'),cached=s('cached'),period=1000*s('decode_s')/s('windows'),windows=s('windows'),accept=100*s('accepted')/s('proposed'),cold_pre=s('prefill_s')/len(xs),tps=(s('prompt')-s('cached'))/s('prefill_s'))
a,b,c=[calc(pick(*x)) for x in [('H15','warm'),('H19','warm'),('H19','cold')]]
if __name__=='__main__':
    for x in [a,b,c]:print({k:round(z,4)for k,z in x.items()})
    for k in ['256','512']:
        for pair in [('H15','warm'),('H19','warm'),('H19','cold')]:
            x=calc(pick(*pair,k))
            print(k,*pair,*(round(x[j],3) for j in ('rate','ttft','visible','wall','period','windows','accept','cold_pre','tps')))
    old={x['arm']:x for x in readtab('final-summary.csv')}
    for arm in old: print(arm,*(round(float(old[arm][j]),3) for j in ('rate','windows','pct','ms','wall')),round(100*(b['rate']/float(old[arm]['rate'])-1),3))
    print('gain',100*(b['rate']/a['rate']-1),'wall',a['wall']-b['wall'],100*(1-b['wall']/a['wall']),'period',100*(1-b['period']/a['period']),'accept',b['accept']-a['accept'],'ttft delta',b['ttft']-a['ttft'],'visible delta',b['visible']-a['visible'])
    print('objective',a['rate']*1.2,'new period',b['period']*b['rate']/a['rate']/1.2,'new windows',b['windows']*b['rate']/a['rate']/1.2)
