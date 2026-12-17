"""Private client side diagnostic. Uses only current task text, never any replies."""
from unicodedata import name
def choose(message):
    # Current turn only. Defer to the previous unmodified head for messages with little script evidence.
    letters=[x for x in message[-2048:] if x.isalpha()]
    n=sum(name(x,'').startswith('CYRILLIC ') for x in letters)
    if n>=8 and n*3>=len(letters)*2:return 'p138_r4z0a'
    if n>=4 and n*4>=len(letters):return 'p238_r4z0a'
    return 'p38_r4z0a'
if __name__=='__main__':
    assert choose('Можно ответить по-русски?')=='p138_r4z0a'
    assert choose('SQL путь access')=='p238_r4z0a'
    assert choose('HTTP 429')==choose('请发一条消息')==choose('')=='p38_r4z0a'
