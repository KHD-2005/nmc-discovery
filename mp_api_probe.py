import mp_api, traceback
from mp_api.client import MPRester

API_KEY = 'sbAMq9ZFjGU46BiH0YL1FqzCC7caSqGC'
print('mp_api version:', getattr(mp_api, '__version__', 'unknown'))
try:
    with MPRester(API_KEY) as mpr:
        print('MPRester created OK')
        print('mpr top-level members:', [n for n in dir(mpr) if not n.startswith('_')])
        if hasattr(mpr, 'materials'):
            print('\nmaterials members:', [n for n in dir(mpr.materials) if not n.startswith('_')])
            if hasattr(mpr.materials, 'search'):
                try:
                    docs = mpr.materials.search(elements=['Li','Ni','Mn','Co','O'], limit=1)
                    print('mpr.materials.search returned', len(docs))
                except Exception:
                    print('mpr.materials.search raised:')
                    traceback.print_exc()
            if hasattr(mpr.materials, 'summary'):
                print('\nmaterials.summary members:', [n for n in dir(mpr.materials.summary) if not n.startswith('_')])
                try:
                    docs2 = mpr.materials.summary.search(elements=['Li','Ni','Mn','Co','O'], limit=1)
                    print('mpr.materials.summary.search returned', len(docs2))
                except Exception:
                    print('mpr.materials.summary.search raised:')
                    traceback.print_exc()
        else:
            print('mpr has no materials attribute')
except Exception:
    print('Failed to create or query MPRester:')
    traceback.print_exc()
