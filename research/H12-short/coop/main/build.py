from pathlib import Path
src=Path(__file__).parent.resolve()
for fname in ['gen.py','bench.py','install.py']:
    out=(src.parent/fname).read_text().replace('576','2304').replace('npage=925','npage=284').replace('pitch=6635520','pitch=13271040')
    out=out.replace('j*page*256','j*page*512').replace('pitch,256,256,1','pitch,512,256,1').replace('pitch,256,.0625','pitch,512,.0625')
    out=out.replace('j*page*512','(j//2)*page*512+256*(j%2)')
    (src/fname).write_text(out)
