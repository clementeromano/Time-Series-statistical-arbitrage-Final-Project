"""Convert TAQ snapshots into the daily return panel used by analysis.py."""
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
import pandas as pd
from extract import YEARS, STOCKS, clock


def read_symbol(folder, symbol):
    fields = ['timestamp', 'trade_price', 'trade_volume', 'bid_price', 'ask_price']
    raw = pd.concat([pd.read_csv(folder / f'{symbol}_{year}.csv', usecols=fields)
                     for year in YEARS], ignore_index=True)
    raw['date'] = pd.to_datetime(raw.timestamp.str[:10])
    raw['stamp'] = raw.timestamp.str[11:]
    assert raw.timestamp.is_monotonic_increasing
    table = raw.drop(columns='timestamp').set_index(['date', 'stamp']).unstack()
    px = table.trade_price
    assert len(px) == 3017 and '2016-11-30' not in px.index
    full = px['16:00:00'].notna()
    assert full.sum() == 2991
    # Shift BEFORE filtering short sessions. Dec 1 follows a missing session.
    prev = px['16:00:00'].fillna(px['13:00:00']).shift()
    keep = full & prev.notna() & (px.index != '2016-12-01')
    assert keep.sum() == 2989
    p = px.loc[keep]
    bid = table.bid_price.loc[keep]
    ask = table.ask_price.loc[keep]
    vol = table.trade_volume.loc[keep]
    daily = pd.DataFrame(index=p.index)
    daily[symbol] = p['16:00:00']/p['15:30:00'] - 1
    daily[symbol+'_delay'] = p['15:59:59']/p['15:30:01'] - 1
    mids, spreads = [], []
    for start in [21601, 23369]:
        stamps = [clock(i).decode() for i in range(start, start+31)]
        b, a = bid[stamps], ask[stamps]
        valid = (b > 0) & (a >= b)
        assert valid.sum(axis=1).min() >= 16
        m = (b+a).where(valid)/2
        mids.append(m.median(axis=1))
        spreads.append(((a-b)/m).median(axis=1))
    # A robust, descriptive spread penalty. No claim of execution at these quotes.
    daily[symbol+'_spread'] = (spreads[0]+spreads[1])/2
    if symbol != 'SPY':
        daily[symbol+'_window'] = mids[1]/mids[0]-1
        daily[symbol+'_no_volume'] = vol['15:30:00'].eq(0)
    if symbol == 'SPY':
        daily['r1'] = p['10:00:00']/prev[keep] - 1
        daily['r12'] = p['15:30:00']/p['15:00:00'] - 1
        daily['close_close'] = p['16:00:00']/prev[keep] - 1
        daily['open_only'] = p['10:00:00']/p['09:30:01'] - 1
        stamps = [clock(s).decode() for s in [1] + list(range(60,1801,60))]
        prices = p[stamps].to_numpy()
        daily['rv'] = np.sqrt(np.sum((prices[:,1:]/prices[:,:-1] - 1)**2, axis=1))
        daily['positive_volume'] = (vol[['10:00:00','15:30:00','16:00:00']] > 0).all(axis=1)
        daily['longer_delay'] = p['15:59:00']/p['15:31:00'] - 1
        daily['window_mid'] = mids[1]/mids[0]-1
        for tag, stamp in [('in','15:30:01'), ('out','15:59:59')]:
            daily['raw_spread_'+tag] = (ask[stamp]-bid[stamp])*2/(ask[stamp]+bid[stamp])
        daily['raw_mid'] = ((ask['15:59:59']+bid['15:59:59']) /
                            (ask['15:30:01']+bid['15:30:01'])) - 1
    assert np.isfinite(daily.to_numpy(dtype=float)).all()
    return daily


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=Path('snapshots'))
    parser.add_argument('--panel', type=Path, default=Path('panel.csv'))
    args = parser.parse_args()
    series = [read_symbol(args.folder, s) for s in ['SPY'] + STOCKS]
    panel = pd.concat(series, axis=1)
    assert len(panel) == 2989 and not panel.isna().any().any()
    panel.to_csv(args.panel, float_format='%.15g')
    print(f'{len(panel)} complete dated observations -> {args.panel}')

