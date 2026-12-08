import numpy as np
import sys

z = np.load('test_results/dimer_matrix_errors_37_60.npz')
print('KEYS:', list(z.keys()))
for k in z.keys():
    a = z[k]
    print(repr(k), a.shape, a.dtype)
    if a.size <= 30:
        print(a)
print('DONE', file=sys.stderr)