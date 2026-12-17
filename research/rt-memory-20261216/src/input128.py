from pathlib import Path
src=Path('src/make.py').read_text().replace('in (128,256,512)','in (128,)').replace('n=(N//1152)*576+min(576,N%1152)','n=N').replace("+'bin'", "+'bin'").replace("str(ctx)+name","str(ctx)+'B'+name")
exec(compile(src,'inputB','exec'))
