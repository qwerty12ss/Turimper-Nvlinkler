"""Client-side D2 identity separate from H19 optimistic transaction counters."""
import secrets
from types import SimpleNamespace
import session14 as auth
from bank18 import Bank as BaseBank

class Bank(BaseBank):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._d2_epoch=secrets.token_bytes(32)
    def reset(self,*args,**kwargs):
        super().reset(*args,**kwargs)
        self._d2_epoch=secrets.token_bytes(32)
    def begin(self,*args,**kwargs):
        t=super().begin(*args,**kwargs)
        # H19's generation increments on every successful write. The D2 epoch lasts
        # through all successful turns of this controller and changes on reset.
        t.d2=SimpleNamespace(nonce=t.nonce,project=auth.mac(self._d2_epoch,'h22/proj',t.project),
            session=auth.mac(self._d2_epoch,'h22/session',t.session),generation=0)
        return t
