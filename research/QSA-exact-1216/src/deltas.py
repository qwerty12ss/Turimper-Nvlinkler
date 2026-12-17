import sys,csv,collections
s=collections.defaultdict(lambda:[0,0,0,0])
for row in csv.DictReader(open('data/trace'+sys.argv[1]+'-details.csv')):
 if len(sys.argv)>2 and sys.argv[2]!=row['rank']:continue
 g=(row['phase'],row['kernel'],row['grid'])
 i=int(row['arm']=='B4')
 for j,f in enumerate(['us','calls']):s[g][2*j+i]+=float(row[f])/(2 if len(sys.argv)>2 else 4)
for (p,name,grid),data in sorted(s.items(),key=lambda x:-abs(x[1][1]-x[1][0])):
 a,b,x,y=data
 if abs(a-b)>5 or abs(x-y)>.1:print(p,round(b-a,1),round(a,1),round(b,1),round(x,2),round(y,2),grid,name[:64])
