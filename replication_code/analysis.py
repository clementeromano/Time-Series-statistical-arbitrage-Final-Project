"""Market intraday momentum. All returns are simple decimal returns unless labeled."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
from extract import STOCKS

BP = 10000
ANN = 252
LAGS = 5


def ols(y, *xs, lags=LAGS, classical=False):
    """Least squares with intercept and Bartlett HAC, with no df correction for HAC."""
    y = np.asarray(y, dtype=float)
    X = np.column_stack([np.ones(len(y)), *xs])
    assert np.isfinite(X).all() and np.isfinite(y).all()
    inv = np.linalg.inv(X.T @ X)
    b = np.linalg.lstsq(X,y,rcond=None)[0]
    u = y-X@b
    if classical:
        cov = (u@u)/(len(y)-len(b))*inv
    else:
        scores = X*u[:,None]
        meat = scores.T@scores
        for k in range(1,lags+1):
            cross = scores[k:].T@scores[:-k]
            meat += (1-k/(lags+1))*(cross+cross.T)
        cov = inv@meat@inv
    se = np.sqrt(np.diag(cov))
    result = dict(n=len(y), r2_pct=100*(1-u@u/np.sum((y-y.mean())**2)))
    for i in range(len(b)):
        result.update({f'b{i}':b[i], f'se{i}':se[i], f't{i}':b[i]/se[i]})
    return result


def sign(x):
    return 2*(x > 0).astype(int)-1


def stats(p):
    v = np.asarray(p)
    m, sd = v.mean(), v.std(ddof=1)
    se = ols(v)['se0']
    w = np.r_[1.,np.cumprod(1+v)]
    return dict(n=len(p), mean_bp=m*BP, se_bp=se*BP, t=m/se,
                lo_bp=(m-1.96*se)*BP, hi_bp=(m+1.96*se)*BP,
                annual_pct=ANN*m*100, vol_pct=sd*np.sqrt(ANN)*100,
                sharpe=m/sd*np.sqrt(ANN), nonneg_pct=100*(v>=-1e-13).mean(),
                compounded_pct=100*(w[-1]-1), max_dd_pct=100*np.min(w/np.maximum.accumulate(w)-1))


def fit_history(frame):
    """The untrimmed fit uses complete pairs. Replicate separate NA omission only for audit."""
    complete = frame.dropna()
    x, y = complete.r1.to_numpy(), complete.SPY.to_numpy()
    assert len(x)==245
    tests = {'untrimmed':ols(y,x,classical=True)}
    for method, a, b in [('separate', frame.r1.dropna().to_numpy(), frame.SPY.dropna().to_numpy()),
                         ('paired',x,y)]:
        for percent in [3,5]:
            low, high = np.quantile(b,[percent/100,1-percent/100])
            take = (low < b) & (b < high)
            tests[f'{method}_{percent}'] = ols(b[take],a[take],classical=True)
    return tests, stats(sign(x)*y)


def forecast(d):
    """Expanding forecast vs prior sample mean, with 2014-18 as initial history."""
    x,y=d.r1,d.SPY
    beta = (x.expanding().cov(y)/x.expanding().var()).shift()
    mean = y.expanding().mean().shift()
    fitted = mean+beta*(x-x.expanding().mean().shift())
    test = d.index.year >= 2019
    return dict(n=test.sum(), r2_pct=100*(1-((y-fitted)[test]**2).sum()/((y-mean)[test]**2).sum()))


def run(d, hist, out):
    out.mkdir(parents=True,exist_ok=True)
    def save(name,values):
        frame = (values if isinstance(values,pd.DataFrame)
                 else pd.DataFrame.from_dict(values,orient='index'))
        frame.to_csv(out/(name+'.csv'),float_format='%.12g')

    assert len(d)==2989 and d.index.is_unique and d.index.is_monotonic_increasing
    assert not d.isna().any().any()
    assert pd.Timestamp('2016-12-01') not in d.index
    history, old = fit_history(hist)
    save('historical_check',history)
    x, y = d.r1, d.SPY
    s = sign(x)
    p = s*y
    late = sign(d.r12)
    confirm = s.where(s==late,0)
    basket = d[STOCKS].mean(axis=1)
    basket_p = s*basket
    basket_mid = s*d[[k+'_window' for k in STOCKS]].mean(axis=1)
    no_volume = d[[k+'_no_volume' for k in STOCKS]].to_numpy().sum()
    print(f'{no_volume} of {len(d)*len(STOCKS)} stock entries with zero volume in the marked second.')
    ix = d.index
    mar = (ix.year==2020) & (ix.month==3)
    fit = {'morning':ols(y,x), 'twelfth':ols(y,d.r12),'joint':ols(y,x,d.r12),
           'without_march':ols(y[~mar], x[~mar]),'expanding':forecast(d)}
    for lag in [0,10,20]:
        fit['morning_lag'+str(lag)]=ols(y,x,lags=lag)
    save('predictability',fit)

    strategies = {'historical':old,'baseline':stats(p),'always_long':stats(y),
                  'minus_always_long':stats(p-y),'twelfth_instant':stats(late*y),
                  'joint_instant':stats(confirm*y),'no_overnight':stats(sign(d.open_only)*y),
                  'basket':stats(basket_p),'basket_window_mid':stats(basket_mid),
                  'basket_minus_SPY':stats(basket_p-p),
                  'march_2020':stats(p[mar]),'other_dates':stats(p[~mar]),
                  'long_days':stats(p[s==1]),'short_days':stats(p[s==-1]),
                  'positive_volume_only':stats(p[d.positive_volume]),
                  'pre_2020':stats(p[ix.year<2020]),'post_2020':stats(p[ix.year>2020])}
    save('strategies',strategies)
    save('yearly',{k:stats(v) for k,v in p.groupby(ix.year)})
    bets = {'SPY_window':ols(p,y), 'SPY_daily':ols(p,d.close_close),
            'SPY_5bp_window':ols(p-10/BP,y),'basket_window':ols(basket_p,y),
            'basket_daily':ols(basket_p,d.close_close),
            'basket_unsigned_window':ols(basket,y),'basket_difference':ols(basket_p-p,y)}
    save('exposures',bets)
    save('stocks',{k:stats(s*d[k]) for k in STOCKS})
    leave = {}
    month = ix.to_period('M')
    for m in month.unique():
        keep = month!=m
        slope = ols(y[keep], x[keep])
        leave[str(m)] = dict(b=slope['b1'],t=slope['t1'], retained_bp=p[keep].mean()*BP,
                             omitted_n=(~keep).sum(),omitted_bp=p[~keep].mean()*BP,
                             leverage_pct=((x[~keep]-x.mean())**2).sum()/((x-x.mean())**2).sum()*100)
    save('omissions',leave)
    assert len(leave)==144

    # Use a trailing threshold. The main variant window is 15:31 to 15:59.
    # Include the one-second and median quote alternatives for every row.
    threshold = d.rv.rolling(252).quantile(2/3).shift(1)
    warm = threshold.notna()
    high = s.where(d.rv>threshold,0)
    variants = {}
    for name, position, mask in [('delayed',s,ix.year>0),('confirm',confirm,ix.year>0),
                                 ('delayed_warm',s,warm), ('high_rv',high,warm)]:
        pos = position[mask]
        z = pos*d.longer_delay[mask]
        difference = z-s[mask]*d.longer_delay[mask]
        variants[name] = dict(**stats(z),trades=pos.abs().sum(),
                              per_trade_bp=z.sum()/pos.abs().sum()*BP,
                              breakeven_side_bp=z.sum()/pos.abs().sum()*BP/2,
                              sec_bp=(pos*d.SPY_delay[mask]).mean()*BP,
                              med_bp=(pos*d.window_mid[mask]).mean()*BP,
                              net025_pct=(z-0.5/BP*pos.abs()).mean()*ANN*100,
                              net5_pct=(z-10/BP*pos.abs()).mean()*ANN*100,
                              net5_sharpe=stats(z-10/BP*pos.abs())['sharpe'],
                              delta_bp=difference.mean()*BP,
                              delta_t=stats(difference)['t'] if difference.std()>0 else np.nan)
    save('variants',variants)

    daily_cost = d.SPY_spread
    basket_cost = d[[k+'_spread' for k in STOCKS]].mean(axis=1)
    raw_fee = (d.raw_spread_in+(1+d.raw_mid)*d.raw_spread_out)/2
    fees = {}
    for cost in [0,.25,.5,1,5]:
        for name,ret in [('spy',p),('basket',basket_p)]:
            fees[f'{name}_{cost}'] = stats(ret-2*cost/BP)
    fees.update({'spy_proxy':stats(p-daily_cost),'basket_proxy':stats(basket_p-basket_cost),
                 'delay':stats(s*d.SPY_delay), 'one_minute':stats(s*d.longer_delay),
                 'window_mid':stats(s*d.window_mid),'window_mid_proxy':stats(s*d.window_mid-daily_cost),
                 'raw_mid':stats(s*d.raw_mid),'raw_cross':stats(s*d.raw_mid-raw_fee)})
    save('costs',fees)
    def describe(z):
        return dict(mean_bp=z.mean()*BP,median_bp=z.median()*BP,p95_bp=z.quantile(.95)*BP,
                    max_bp=z.max()*BP,over10=(z>10/BP).sum())
    save('spreads',{'in':describe(d.raw_spread_in),'out':describe(d.raw_spread_out),
                    'raw_fee':describe(raw_fee),'spy':describe(daily_cost),
                    'basket':describe(basket_cost)})
    save('daily',pd.DataFrame({'r1':x,'r12':d.r12,'r13':y,'position':s,'strategy':p,
        'net_5bp':p-10/BP,'spread_proxy_net':p-daily_cost,'basket':basket_p,
        'agreement_position':confirm,'rv':d.rv,'threshold':threshold,
        'high_rv_position':high.where(warm),'delayed_return':d.longer_delay,
        'wealth':(1+p).cumprod(),'basket_wealth':(1+basket_p).cumprod()}))
    print(f'Long {(s==1).sum()}, short {(s==-1).sum()} (incl. {(x==0).sum()} ties).')
    print(f'{p.mean()*BP:.5f} bp/day, {p.mean()*ANN*100:.4f}% annualized. Output in {out}')


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--panel',type=Path,default=Path('panel.csv'))
    ap.add_argument('--history',type=Path,default=Path('historical_returns.csv'))
    ap.add_argument('--out',type=Path,default=Path('results'))
    args = ap.parse_args()
    run(pd.read_csv(args.panel,index_col=0,parse_dates=True), pd.read_csv(args.history),args.out)

