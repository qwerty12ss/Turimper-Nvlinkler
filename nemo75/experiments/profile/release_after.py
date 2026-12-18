# Verify changed prefix contents against a full recomputation.
r262=continuity(session,'packed262')
assert not any(r['different'] for r in r262.values())
assert all(r['sha256']==json.loads((here/'experiments/long/norm262.json').read_text())[name]['sha256'] for name,r in r262.items())
run('experiments/profile/new_ahead.py')
run('experiments/profile/release_matrix.py')
