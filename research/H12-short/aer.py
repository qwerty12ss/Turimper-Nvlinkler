from pathlib import Path
import os,time,csv,shutil
src=Path(__file__).parent.resolve()
logs=Path(os.environ['h12'])
pool=Path(os.environ['p'])
devices=['83:00.0','84:00.0','84:00.1','84:00.2','84:00.3']
with (src/'aer.csv').open('x') as out:
    w=csv.writer(out)
    w.writerow(['time','job','ssd_available','syslog','kern.log']+devices+['fatal','uncorrected'])
    while time.time()<1797397140 and not (logs/'STOP').exists():
        tag='idle'
        for i in [4,5,6,7,8,9]:
            e=pool/f'tp2-H12-round{i}-engine-1216'
            if (e/'job').is_file() and not (e/'STOP').exists():tag=f'{i}-'+(e/'job').read_text().strip();break
        telemetry=[]
        for addr in devices:
            pp=Path('/sys/bus/pci/devices')/('0000:'+addr)
            def value(file,key):
                return int(dict(i.split() for i in (pp/file).read_text().splitlines())[key])
            telemetry.append(value('aer_dev_correctable','RxErr'))
            if addr=='84:00.0':a,b=value('aer_dev_fatal','TOTAL_ERR_FATAL'),value('aer_dev_nonfatal','TOTAL_ERR_NONFATAL')
        w.writerow([round(time.time(),4),tag,shutil.disk_usage(src).free,*[(Path('/var/log')/f).stat().st_size for f in ['syslog','kern.log']],*telemetry,a,b])
        out.flush()
        time.sleep(1)
