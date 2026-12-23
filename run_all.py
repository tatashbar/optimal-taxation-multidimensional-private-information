"""Run the programs and compare what they print with the saved outputs in the folders "expected".

python run_all.py             all exact programs in Python (some minutes)
python run_all.py --cpp       also the C++ program for three and four sources (needs a compiler and GMP)
python run_all.py --all       also the ball arithmetic (needs python-flint) and the floating-point programs
"""
import os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXACT = [
    ('two_sources', 'constants.py', 'constants.txt'),
    ('two_sources', 'certify.py', 'certify.txt'),
    ('two_sources', 'tax.py type 6/5 9/5', 'tax_type.txt'),
    ('two_sources', 'tax.py bill 5/4 2.9', 'tax_bill.txt'),
    ('threshold', 'weight_box.py', 'weight_box.txt'),
    ('threshold', 'cut4_check.py', 'cut4_check.txt'),
    ('threshold', 'flux9_check.py', 'flux9_check.txt'),
    ('dimensions', 'dimension_constants.py', 'dimension_constants.txt'),
    ('dimensions', 'scalar.py', 'scalar.txt'),
    ('dimensions', 'four_bound.py', 'four_bound.txt'),
    ('separate_taxes', 'verify.py', 'verify.txt'),
    ('separate_taxes', 'policy.py 1.2 1.8 1', 'policy.txt'),
    ('separate_taxes', 'crosscheck.py', 'crosscheck.txt'),
    ('many_sources', 'highdim.py', 'highdim.txt'),
    ('many_sources', 'polynomial8_check.py', 'polynomial8_check.txt'),
    ('many_sources', 'transport8_check.py', 'transport8_check.txt'),
    ('annex_checks', 'extensions.py', 'extensions.txt'),
]
CPP = [('dimensions', 'dimensions.py', 'dimensions.txt')]
OTHER = [
    ('two_sources/enclosure/code', 'prove_convexity.py', None),
    ('prices', 'separable.py', None),
    ('prices', 'ge_example.py', None),
]


def norm(text):
    return text.replace('\r\n', '\n').rstrip('\n')


def run(folder, command, expected):
    """True if the program ends normally and, where an output is saved, prints exactly that output."""
    where = ROOT / folder
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONOPTIMIZE'}
    r = subprocess.run([sys.executable, '-B', *command.split()], cwd=where, env=env,
                       stdout=subprocess.PIPE, text=True, encoding='utf-8')
    ok = r.returncode == 0
    if ok and expected:
        ok = norm(r.stdout) == norm((where / 'expected' / expected).read_text(encoding='utf-8'))
    print('OK    ' if ok else 'FAILED', folder, command, '' if expected else '(output not compared)', flush=True)
    return ok


if __name__ == '__main__':
    jobs = list(EXACT)
    if '--cpp' in sys.argv or '--all' in sys.argv:
        jobs += CPP
    if '--all' in sys.argv:
        jobs += OTHER
    failed = sum(not run(*job) for job in jobs)
    print('All outputs agree.' if not failed else '%d of %d failed.' % (failed, len(jobs)))
    sys.exit(bool(failed))
