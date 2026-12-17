"""Re-run the generated tests on one deliberately broken local copy per change."""
from live18 import *
import csv
variants=[
 ('engine','A','ttl-boundary','at + self.ttl > now','at + self.ttl >= now'),
 ('engine','A','scope',"key = (scope, text)","key = ('scope', text)"),
 ('engine','B','eviction','self.mem.popitem(last=False)','self.mem.popitem(last=True)'),
 ('engine','B','alias','return ids.tolist(), True','out=ids if isinstance(ids,list) else ids.tolist()\n                self.mem[key]=(out,size,now)\n                return out, True'),
 ('dashboard','A','order','temp <= previous[0]','temp < previous[0]'),
 ('dashboard','A','bool','type(offset) is not int','not isinstance(offset,int)'),
 ('dashboard','B','interpolation','(temperature - left[0])','(temperature - left[0]) * 0.5'),
 ('dashboard','B','thermal','if thermal or temperature >= 85:', 'if temperature >= 85:')]
def check(name):
    work=raw/name
    with (D/'data'/f'quality-{name}.csv').open('w') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(['project','session','mutation','original_ok','detected'])
        for p,s,kind,old,replace in variants:
            with tempfile.TemporaryDirectory(dir=raw) as tmp:
                path=Path(tmp)
                src=path/sources[p].name
                shutil.copyfile(work/(p+s)/src.name,src)
                shutil.copyfile(work/f'{p}{s}1.py',path/'test_regression.py')
                text=src.read_text()
                assert text.count(old)==1
                _,passed=run(path)
                assert passed
                change=text.replace(old,replace)
                compile(change,'mutant','exec')
                src.write_text(change)
                output,ok=run(path)
                caught=not ok and 'FAILED (' in output
                writer.writerow([p,s,kind,passed,int(caught)])
                print(p,s,kind,passed,caught)
if __name__=='__main__':check(sys.argv[1])
