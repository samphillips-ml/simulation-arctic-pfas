# check_correlation_definitions.py
import numpy as np

for horizon in [6, 12]:
    data = np.load(f'validation/transport_connectivity_{horizon}mo.npz')
    conn = data['conn']
    dist = data['dist']
    n = conn.shape[0]
    upper = np.triu_indices(n, k=1)

    d = dist[upper]
    c = conn[upper]

    r_linear = np.corrcoef(d, c)[0, 1]
    r_log = np.corrcoef(d, np.log10(c + 1e-10))[0, 1]
    frac_zero = (c <= 1e-10).mean()

    print(f'--- {horizon} month horizon ---')
    print(f'  r (linear conn vs dist):     {r_linear:.4f}')
    print(f'  r (log10 conn vs dist):      {r_log:.4f}')
    print(f'  fraction ~zero connectivity: {frac_zero:.1%}')
    print()