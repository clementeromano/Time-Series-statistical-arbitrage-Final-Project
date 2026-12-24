"""Reduce annual one-second TAQ grids to the timestamps used in this study."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
from pathlib import Path

STOCKS = 'AAPL BAC CAT FCX HD JNJ JPM MSFT PG SO SPG VZ WMT XOM'.split()
YEARS = range(2014, 2026)


def clock(seconds):
    h, rem = divmod(9*3600 + 1800 + seconds, 3600)
    return f'{h:02d}:{rem//60:02d}:{rem%60:02d}'.encode()


def reduce_year(root, out, symbol, year):
    folder = root if symbol == 'SPY' else root / symbol
    stem = f'{symbol}_trades_quotes_1s_{year}'
    meta = json.loads((folder / '.wrds_taq_tq_metadata' / (stem+'.json')).read_text())
    target = out / f'{symbol}_{year}.csv'
    if target.exists():
        return f'Cached {target.name}'
    # Seconds since 09:30. 12,600 is the final observation on short sessions.
    points = {1, 60, 1800, 12600, 19800, 21600, 21660, 23340, 23400}
    points.update(range(21601, 21632))
    points.update(range(23369, 23400))
    if symbol == 'SPY':
        points.update(range(60, 1801, 60))
        points.update(range(1800, 23401, 1800))
        points.update(range(21600, 23401, 60))
    marks = {s: clock(s) for s in sorted(points)}
    count = days = 0
    last_date = b''
    with gzip.open(folder / (stem+'.csv.gz'), 'rb') as f, target.with_suffix('.part').open('wb') as dst:
        header = f.readline()
        assert header.strip().split(b',') == (b'timestamp,trade_price,trade_volume,trade_return,'
            b'trade_sigma2,bid_price,ask_price,bid_size,ask_size,midquote,quoted_spread').split(b',')
        dst.write(header)
        # Preserve the last incomplete session across block boundaries.
        pending = b''
        while True:
            chunk = f.read(8*1024*1024)
            block = pending + chunk
            if not block:
                break
            lines = block.split(b'\n')
            if not lines[-1]:
                lines.pop()
            start = 0
            while len(lines)-start >= 23401 or (not chunk and start < len(lines)):
                date = lines[start][:10]
                assert date > last_date and date.startswith(str(year).encode()), (date, last_date)
                last_date = date
                n = 12600 if lines[start+12599][11:19] == b'13:00:00' and (
                    start+12600 == len(lines) or lines[start+12600][:10] != date) else 23400
                # A second with positive volume implies at least one trade.
                # Check the paper's 500-trade screen without needing tick IDs.
                if symbol == 'SPY':
                    active = 0
                    for j in range(start, start+n):
                        if float(lines[j].split(b',', 3)[2] or 0) > 0:
                            active += 1
                        if active >= 500:
                            break
                    assert active >= 500, (stem, date, active)
                for s, stamp in marks.items():
                    if s > n:
                        break
                    row = lines[start+s-1]
                    assert row[:20] == date+b' '+stamp+b',', (stem, s, row[:20])
                    dst.write(row+b'\n')
                start += n
                count += n
                days += 1
            pending = b'\n'.join(lines[start:])
            if pending and block.endswith(b'\n'):
                pending += b'\n'
    assert count == meta['rows'], (stem, count, meta['rows'])
    target.with_suffix('.part').replace(target)
    return f'{target.name} {count} rows, {days} sessions, skipped {meta.get("skipped_dates", [])}'


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path, help='Directory containing SPY archives and stock subfolders')
    ap.add_argument('--out', type=Path, default=Path('snapshots'))
    ap.add_argument('--jobs', type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    failed = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        tasks = {ex.submit(reduce_year, args.root, args.out, s, y):(s,y)
                 for s in ['SPY'] + STOCKS for y in YEARS}
        for task in as_completed(tasks):
            try:
                print(task.result(), flush=True)
            except Exception as err:
                print(tasks[task], repr(err), flush=True)
                failed += 1
    if failed:
        raise SystemExit(f'{failed} failed extractions')

