"""Portable local data viewer. Only aggregate values, no texts or access tokens."""
from aggregate import *
def main():
 tables={s:load(out/(s+'.csv')) for s in ('short','six','aggregate','quality','profile_us','checks','counter_pairs','layer_choice')}
 cards=json.dumps(tables,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
 text=(A/'lab/view.html').read_text().replace('/*EMBED*/{}',cards)
 (A/'NVLink.html').write_text(text)
if __name__=='__main__':main()
