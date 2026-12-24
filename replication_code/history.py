"""Reproduce Raviv (2018) from the public file linked under his research note."""
import argparse
import gzip
import hashlib
import struct
from pathlib import Path
from urllib.request import urlopen
import numpy as np
import pandas as pd

URL = 'https://www.dropbox.com/scl/fi/w8epw3o8zb559rsjg4edz/prlev2.RData?rlkey=r5qymmtvqqrm96a3ujp8lrnlh&dl=1'
EXPECTED = 'fd8c4850635d1134f162b42c145b0f6f8152884a24b3f8426be5828919a1c088'


def get_returns(path):
    if not path.exists():
        with urlopen(URL, timeout=60) as response:
            raw = response.read(2_000_000)
        if hashlib.sha256(raw).hexdigest() != EXPECTED:
            raise ValueError('Unexpected download. Check the data link in the source note.')
        path.write_bytes(raw)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == EXPECTED
    # This specific RDX2 file stores one uncompressed XDR double array inside gzip.
    # Check the object name, element count and dimensions before reading its payload.
    data = gzip.decompress(path.read_bytes())
    assert data.startswith(b'RDX2\nX\n') and data[35:40] == b'prlev'
    dim = struct.unpack('>3i',data[-20:-8])
    assert dim == (390, 8, 250)
    size = struct.unpack('>i',data[44:48])[0]
    assert size == np.prod(dim)
    values = np.frombuffer(data, dtype='>f8', offset=48, count=size).reshape(dim, order='F')
    closes = values[:, 3, :]
    x = closes[29,1:] / closes[389,:-1] - 1
    y = closes[389,1:] / closes[359,1:] - 1
    return pd.DataFrame({'day_number':np.arange(2,251), 'r1':x, 'SPY':y})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', type=Path, default=Path('prlev2.RData'))
    ap.add_argument('--out', type=Path, default=Path('historical_returns.csv'))
    args = ap.parse_args()
    get_returns(args.input).to_csv(args.out,index=False,float_format='%.15g')

