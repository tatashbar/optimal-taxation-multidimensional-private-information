"""Build and run the exact verifiers for three and four sources (Theorem 3, Proposition 16), then the scalar checks.
Needs a C++17 compiler, OpenMP, GMP with its C++ interface, and a 64-bit long (Linux, macOS or WSL).
"""
from pathlib import Path
import os,subprocess as sp,sys,tempfile
path=Path(__file__).resolve().parent
def call(*args,**kw):
    sp.run(list(map(str,args)),check=True,cwd=path,**kw)
if __name__=='__main__':
    if not __debug__:raise RuntimeError("Use assertions")
    with tempfile.TemporaryDirectory() as wd:
        w=Path(wd)
        flags=['-O3','-fopenmp','-std=c++17']
        if '--sanitize' in sys.argv:flags+=['-fsanitize=undefined','-fno-sanitize-recover=all']
        for d,name,h in [(3,'three',4),(4,'four',3)]:
            with (w/'data').open('w') as out:
                call(sys.executable,'-B','expand.py',name,stdout=out)
            call(os.environ.get('CXX','g++'),*flags,'-DDIM='+str(d),'dimension.cpp','-lgmpxx','-lgmp','-o',w/'check')
            with (w/'data').open('r') as inp:
                call(w/'check',h,12,stdin=inp,env={**os.environ,'OMP_NUM_THREADS':os.getenv('OMP_NUM_THREADS','6')})
    for p in ['dimension_constants.py','scalar.py']:
        call(sys.executable,'-B',p)
