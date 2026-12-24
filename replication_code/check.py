"""Independently check the report's main numbers using the daily results."""
from pathlib import Path
import csv
import math
import statistics as st
from argparse import ArgumentParser


def check(folder):
    def read(name):
        with (folder / (name + '.csv')).open(newline='', encoding='utf-8') as f:
            return list(csv.DictReader(f))

    def match(value, target, tol=1e-7):
        if abs(value-target)>tol or not math.isfinite(value):
            raise ValueError(f'{value} differs from {target}')

    def slope(x,y):
        return st.covariance(x,y) / st.variance(x)

    d = read('daily')
    dates = [row['date'] for row in d]
    assert len(set(dates)) == len(dates) == 2989
    assert dates == sorted(dates) and '2016-12-01' not in dates
    assert dates[0]=='2014-01-03' and dates[-1]=='2025-12-31'
    x = [float(row['r1']) for row in d]
    y = [float(row['r13']) for row in d]
    p = [yy if xx > 0 else -yy for xx,yy in zip(x,y)]
    assert sum(xx>0 for xx in x)==1627 and x.count(0.)==4
    for ret,row in zip(p,d):
        match(ret,float(row['strategy']),1e-12)
        match(ret-.001,float(row['net_5bp']),1e-11)
    match(st.mean(p)*10000,-.2221165192)
    pnl = [10_000*r for r in p]
    match(st.median(pnl),-.403,0.001)
    assert sum(a>0 for a in pnl)==1446 and pnl.count(0.)==25
    assert sum(a<0 for a in pnl)==1518
    assert sum(a< -100 for a in pnl)==14 and sum(a>=100 for a in pnl)==22
    assert sum(day.startswith("2020-03") and abs(a)>100 for day,a in zip(dates,pnl))==16
    assert dates[pnl.index(max(pnl))]=="2020-03-13"
    assert dates[pnl.index(min(pnl))]=="2020-03-18"
    net=[10_000*float(row["spread_proxy_net"]) for row in d]
    assert sum(a>0 for a in net)==1420
    match(st.mean(net),-.831206404)
    match(st.mean(p)*25200,-.5597336284)
    match(math.sqrt(252)*st.mean(p)/st.stdev(p),-.1163467014)
    beta=slope(x,y)
    match(beta,.0156496214)
    match(st.correlation(x,y)**2,.0013887029)
    # Scalar, demeaned form of the Bartlett sandwich for the slope.
    mx,my = st.mean(x),st.mean(y)
    score = [(a-mx)*(b-my-beta*(a-mx)) for a,b in zip(x,y)]
    meat = sum(s*s for s in score)
    for k in range(1,6):
        meat += 2*(1-k/6)*sum(a*b for a,b in zip(score,score[k:]))
    match(beta*sum((a-mx)**2 for a in x)/math.sqrt(meat),.576205252)
    match(slope(y,p),-.1541573361)
    match(100*math.prod(1+r for r in p),92.3035016586)
    match(st.mean(float(row['basket']) for row in d)*10000,-.2427754685)
    match(st.mean(float(row['spread_proxy_net']) for row in d)*25200,-2.094640,0.0001)
    months=sorted({v[:7] for v in dates})
    assert len(months)==144
    for m in months:
        keep=[i for i,dt in enumerate(dates) if not dt.startswith(m)]
        assert st.mean(p[i] for i in keep)<0
        b=slope([x[i] for i in keep],[y[i] for i in keep])
        assert (b<0)==(m=='2020-03')
    # Confirm the entry decision and the prior-only tercile with independent arithmetic.
    rv = [float(row['rv']) for row in d]
    agree,high=[],[]
    for i,row in enumerate(d):
        pos=1 if x[i]>0 else -1
        conf=pos if ((float(row['r12'])>0)==(pos>0)) else 0
        assert conf==int(row['agreement_position'])
        agree.append(conf*float(row['delayed_return']))
        if i<252:
            assert not row['threshold']
            continue
        q=st.quantiles(rv[i-252:i],n=3,method='inclusive')[1]
        match(q,float(row['threshold']),1e-12)
        volpos=pos if rv[i]>q else 0
        assert volpos==int(float(row['high_rv_position']))
        high.append(volpos*float(row['delayed_return']))
    match(st.mean(agree)*10000, .158744362)
    match(st.mean(high)*10000, -.16783228)
    old=read('historical_check')
    match(float(old[0]['b1']),.061214283)
    print('Checks passed for dates, positions, daily profits, returns, risk, omissions and timing variants.')


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path,nargs='?',default=Path('results'))
    check(parser.parse_args().folder)

