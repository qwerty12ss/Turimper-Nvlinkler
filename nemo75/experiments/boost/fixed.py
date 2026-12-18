import decode.cost
stock=decode.cost.CostPolicy
class Fixed(stock):
    def choose(self,p,remaining):
        d=min(self.cap,remaining-1)
        for j in range(1,d):p.extend(j)
        return d,d-1
    def observe(self,*args):pass
def fixed(text,tag,limit=768):
    data=[]
    s.request_profile=True
    try:
        for cls,d in [(stock,5)]+[(Fixed,j) for j in range(1,6)]+[(stock,2),(stock,5)]:
            decode.cost.CostPolicy=cls
            r=observe(text,d,limit)
            if data:assert r['sha256']==data[0]['sha256']
            p=r['mtp_profile'][1:]
            print(cls.__name__,r['mtp_proposed_at'],r['mtp_accepted_at'],r['mtp_window_ms'],[int(median([v[j] for v in p])) for j in [2,3,4]],flush=True)
            data.append(dict(fixed=cls==Fixed,**r))
            (lab/(tag+'.json')).write_text(json.dumps(data))
    finally:
        s.request_profile=False
        decode.cost.CostPolicy=stock
