"""One-barrier row IDs. Reuse the uniform/skewed inputs of test C."""
import os,sys,importlib,shutil,tempfile
from pathlib import Path
src=(Path(__file__).parent/'hum.py').read_text()
exec(src[:src.index('    fs={}')].split('def tune(sub):')[0])
from humming.jit.compiler import Compiler
from humming.kernel.humming import HummingKernel as HK
from humming.jit.runtime import KernelRuntime
gem=importlib.import_module('humming.ops.gemm')
launch=gem.launch_kernel
inc=Compiler.humming_include_dir()
tmp=tempfile.TemporaryDirectory(dir=os.environ['Y'])
patched=Path(tmp.name)/'include'
shutil.copytree(inc,patched)
sched=patched/'humming/scheduler.cuh'
text=sched.read_text()
old='constexpr bool kUseRegisterIndices = Ctx::kUseUmmaSs && Ctx::kOutputChunkRows == 32;'
assert text.count(old)==1
sched.write_text(text.replace(old,'constexpr bool kUseRegisterIndices = true;'))
def run(sub):
    jobs={}
    code=src[src.index('    a=cfg'):src.index('    fs={}')]+src[src.index('    def setup(z)'):src.index('    for name,z in options.items()')]
    exec('def prepare():\n'+code+'    return setup(options["base"]),y\n',globals())
    setupfun,y=prepare()
    for name,folder in [('base',inc),('register',str(patched))]:
        HK._str2kernel_cache.clear()
        KernelRuntime._instances.clear()
        Compiler.humming_include_dir=staticmethod(lambda:folder)
        def record(*args,**kw):
            jobs[name]=lambda:launch(*args,**kw)
            print(name,'configs',kw.get('configs',args[:1]),flush=True)
            return launch(*args,**kw)
        gem.launch_kernel=record
        y.fill_(-.0625)
        setupfun();t.cuda.synchronize()
        assert name in jobs
        gem.launch_kernel=launch
        if name=='base':
            ref=y.clone()
            assert t.isfinite(y).all() and (y!=-.0625).any()
        assert t.equal(ref.view(t.int16),y.view(t.int16))
    samples={x:[] for x in jobs}
    for i in range(32):
        order=list(jobs)
        rand.shuffle(order)
        for k in order:
            y.fill_(-.0625)
            a=t.cuda.Event(enable_timing=True);b=t.cuda.Event(enable_timing=True)
            a.record()
            for j in range(6):jobs[k]()
            b.record();b.synchronize()
            val=a.elapsed_time(b)*1000/6
            assert t.equal(ref.view(t.int16),y.view(t.int16))
            if i>=6:
                samples[k].append(val);out.writerow([sub,i,k,val,0])
    print(sub,'us',{k:round(st.median(x),2) for k,x in samples.items()},flush=True)
with (f/'data'/f'indices-{dev}.csv').open('w') as dest:
    out=csv.writer(dest,lineterminator='\n');out.writerow(['sub','i','method','us','changed'])
    for sub in ('w2','w13'):run(sub)
print('COMPLETE')
