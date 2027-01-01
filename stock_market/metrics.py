import numpy as np
import pandas as pd
from pandas.tseries.offsets import YearBegin, BYearEnd, BDay, BMonthEnd, MonthBegin, QuarterEnd, YearEnd
import pandas_datareader.data as web
from math import sqrt, isclose
from collections import defaultdict
from datetime import date, time, datetime
import os
import warnings

import yfinance as yfin


class Metrics:
    """
    Metrics such as market capitalization, value of stocks traded, turnover ratio to capitalization, volatility.
    """

    ADJ_CLOSE = 'Close'
    CLOSE = 'Close'
    VOLUME = 'Volume'
    CAPITALIZATION = 'Capitalization'
    TOTAL_VALUE = 'Total value'
    TURNOVER = 'Turnover ratio'
    MKT_SHARE = 'Market share (%)'
    VOLATILITY = 'Volatility'
    TRADING_DAYS_IN_YEAR = 252
    TO_ANNUAL_MULTIPLIER = sqrt(TRADING_DAYS_IN_YEAR)
    INDEX_TO_VOLATILITY_MAP = {
        '^GSPC': '^VIX'
    }
    UNIDENTIFIED_SECTOR = 'unidentified'
    BANKING_INDUSTRIES = {'capital-markets', 'banks-diversified', 'banks-regional'}

    WIKIPEDIA_HEADERS = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                      '(KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }

    def __init__(self, tickers, additional_share_classes=None, stock_index=None, start=None, hist_shares_outs=None,
                 tickers_to_correct_for_splits=None, currency_conversion_df=None):
        """
        Constructs a Metrics object out of a list of ticker symbols and an optional index ticker

        :param tickers: a dictionary representing all the ticker symbols making up a stock market that this class
                        derives metrics for. Each key represents a ticker symbol. Each value designates a list of pairs,
                        each pair representing the dates of inclusion and exclusion from the index during a specific
                        period (the inclusion period includes the exclusion date). A start date of 'None' in a pair
                        means the ticker was part of the market before 'start'. An end date of 'None' means
                        the ticker is still part of the market.
        :param additional_share_classes: a dictionary whose keys are additional share classes of companies
                                         that have multiple share classes and where they all are part of the market,
                                         the values are the first share class (typically class A)
        :param stock_index: an optional ticker symbol of the index that corresponds to the market represented
                            by the 'tickers' parameter
        :param start: (string, int, date, datetime, Timestamp) – Starting date. Parses different kinds of date
                       representations (e.g., ‘JAN-01-2010’, ‘1/1/10’, ‘Jan, 1, 1980’). Defaults to 5 years before
                       current date.
        :param hist_shares_outs: a dictionary representing historical shares outstanding for delisted tickers.
                            Each key represents a ticker symbol. Each value is a panda Series designating shares
                            outstanding on certain days.
        :param tickers_to_correct_for_splits: Yahoo-Finance sometimes incorrectly reports close price by automatically
                                              adjusting it for splits, this list contains ticker symbols for which
                                              a correction is required.
        :param currency_conversion_df: for heterogeneous markets made up of stocks priced in different currencies,
                                       a DataFrame whose columns are suffixes such as '.L', '.SW', '.CO', etc. and whose
                                       rows are the corresponding conversion rates.
        """
        self.ticker_symbols = tickers
        self.tickers = yfin.Tickers(list(self.ticker_symbols.keys()))
        # When calculating market capitalization and trading volumes, we need to use nominal close prices
        # and not adjusted close prices
        self.data = self.tickers.download(start=start, auto_adjust=False, actions=False, ignore_tz=True)
        self.data = self.data.loc[:, ([Metrics.CLOSE, Metrics.VOLUME])]

        # Required until the 'ignore_tz' parameter in the 'download' method starts working again
        # self.data.index = self.data.index.tz_localize(

        # If some stocks that are no longer part of the index and are no longer listed were traded over the counter,
        # while stocks still in the index were not traded, we need to make an adjustment
        idx = self.data.loc[:, (Metrics.CLOSE, self.get_current_components())].dropna(how='all').index
        if len(idx) < len(self.data):
            self.data = self.data.loc[idx]

        # For markets composed of stocks traded on different exchanges such as SX7V, it can happen that some stocks
        # were not traded on the last trading day. In this case forward-fill their prices and trading volumes
        # from the last trading day
        col_idx = self.data.isna().iloc[-1]
        if len(self.data.loc[self.data.index[-1], ~col_idx]) and len(self.data.loc[self.data.index[-1], col_idx]):
            self.data.loc[self.data.index[-1], col_idx] = self.data.loc[self.data.index[-2], col_idx]

        # In case some stocks captured in the tickers list were not trading during the date range,
        # I assume they were trading using their first price.
        self.data.bfill(inplace=True)

        # Unfortunately Yahoo-Finance provides dividend yield only for the most recent trading day
        self.dividend_yield = {}
        self.pe = {}
        self.eps = {}
        for ticker in self.get_current_components():
            info = self.tickers.tickers[ticker].info
            dividend_yield = info.get('dividendYield')
            pe = info.get('forwardPE')
            eps = Metrics.get_forward_eps(self.tickers.tickers[ticker], info)

            # A kludge for London Stock Exchange, Yahoo-Finance sometimes reports incorrect forwardPEs
            sfx = self.get_exchange_suffix(ticker)
            if sfx == '.L':
                trailing_pe = info.get('trailingPE')
                if trailing_pe is not None:
                    if trailing_pe / pe < .05:
                        trailing_eps = info.get('trailingEps')
                        if trailing_eps is not None and eps is not None:
                            pe = trailing_pe * trailing_eps / eps
                    elif pe / trailing_pe < .05:
                        pe *= 100.

            self.dividend_yield[ticker] = 0. if dividend_yield is None else dividend_yield
            self.pe[ticker] = 0. if pe is None else pe
            self.eps[ticker] = 0. if eps is None else eps

        # Inplace setting is perfectly fine
        warnings.filterwarnings('ignore', message='In a future version, `df.+` will attempt to set the values inplace',
                                category=FutureWarning)
        subset = self.data.loc[:, (self.CLOSE,)]
        delisted_tickers = subset.columns[subset.isna().all()]
        for delisted_ticker in delisted_tickers:
            if os.path.isfile(os.path.expanduser(f'./stock_market/historical_equity_data/{delisted_ticker}.cvs')):
                f = pd.read_csv(f'./stock_market/historical_equity_data/{delisted_ticker}.cvs', index_col=0)
            else:
                # Filling in the gaps with Alpha Vantage API for close prices and volumes of delisted shares
                # Please request your own API Key in order to make the below call work
                print(f'About to download historical daily closing prices for {delisted_ticker}')
                f = web.DataReader(delisted_ticker, 'av-daily', start=start, api_key=os.getenv('ALPHAVANTAGE_API_KEY'))
                f.to_csv(f'./stock_market/historical_equity_data/{delisted_ticker}.cvs')

            f = f.set_axis(pd.DatetimeIndex(f.index, self.data.index.freq))
            f = f.loc[self.data.index[0]:, ['close', 'volume']]
            f.columns = pd.MultiIndex.from_tuples(list(zip([self.CLOSE, self.VOLUME], [delisted_ticker]*2)))
            self.data.loc[f.index, ([self.CLOSE, self.VOLUME], delisted_ticker)] = f

        # Walk through all tickers that are no longer part of S&P 500 and fill in missing prices (if any) for
        # those that have been delisted
        for delisted_ticker in [k for (k, periods) in tickers.items() if periods[-1][1] is not None]:
            ed = min(tickers[delisted_ticker][-1][1], self.data.index[-1])
            f = self.data.loc[:, (self.CLOSE, delisted_ticker)]
            st = f.last_valid_index()
            # In case delisting took place before a formal removal from the market, I replicate the last closing price
            # and assign a volume of 0 to the trading days leading up to the delisting
            if st < ed:
                self.data.loc[st + BDay(1):ed, ([self.CLOSE, self.VOLUME], delisted_ticker)] = (f.loc[st], 0.)

        if tickers_to_correct_for_splits:
            # Ensure we don't bother with tickers that are not part of the market
            tickers_to_correct_for_splits = set(tickers_to_correct_for_splits) & self.ticker_symbols.keys()
            for ticker in tickers_to_correct_for_splits:
                if os.path.isfile(os.path.expanduser(f'./stock_market/historical_equity_data/{ticker}.cvs')):
                    f = pd.read_csv(f'./stock_market/historical_equity_data/{ticker}.cvs', index_col=0)
                else:
                    f = web.DataReader(ticker, 'av-daily', start=start, api_key=os.getenv('ALPHAVANTAGE_API_KEY'))
                    f.to_csv(f'./stock_market/historical_equity_data/{ticker}.cvs')

                f = f.set_axis(pd.DatetimeIndex(f.index, self.data.index.freq))
                if len(f.index.intersection(self.data.index)):
                    f = f.loc[self.data.index[0]:, ['close', 'volume']]
                    f.columns = pd.MultiIndex.from_tuples(list(zip([self.CLOSE, self.VOLUME], [ticker]*2)))
                    self.data.loc[max(self.data.index[0],f.index[0]):f.index[-1], ([self.CLOSE, self.VOLUME], ticker)] = f

        # Safety net for stock-splits
        if tickers_to_correct_for_splits is not None:
            tickers_not_to_correct_for_splits = self.ticker_symbols.keys() - tickers_to_correct_for_splits -\
                    set(delisted_tickers)
            for ticker in tickers_not_to_correct_for_splits & set(self.get_current_components()):
                splits = self.tickers.tickers[ticker].splits
                if splits is not None and len(splits) > 0 and splits.index[-1].tz_localize(None) > self.data.index[0]:
                    split_date = splits.index[-1].tz_localize(None)
                    (st, ed) = self.get_first_entry_last_exit(ticker)
                    if st < split_date and (ed is None or ed > split_date):
                        print(f'\tProcessing a stock split reported by Yahoo-Finance API on {split_date:%Y-%m-%d} for {ticker}')
                        volume_key = (self.VOLUME, ticker)
                        # Perform adjustment as float, then round and cast back to int64
                        adjusted_volume = self.data.loc[:split_date - BDay(1), volume_key].astype(float) / splits.iloc[-1]
                        self.data.loc[:split_date-BDay(1), (self.CLOSE, ticker)] *= splits.iloc[-1]
                        self.data.loc[:split_date-BDay(1), volume_key] = adjusted_volume.round().astype('int64')

        # Currency conversion
        if currency_conversion_df is not None:
            cur_comps_set = set(self.get_current_components())
            for ticker in self.ticker_symbols.keys():
                currency = self.tickers.tickers[ticker].info.get('currency')
                if currency in currency_conversion_df.columns:
                    self.data.loc[:, (self.CLOSE, ticker)] *= currency_conversion_df.loc[self.data.index, currency]
                    if ticker in cur_comps_set:
                        self.eps[ticker] *= currency_conversion_df.loc[self.data.index[-1], currency]

        self.shares_outstanding = {}
        for ticker in self.ticker_symbols.keys():

            # For delisted shares, Yahoo-Finance doesn't report any data
            if ticker in delisted_tickers:
                if hist_shares_outs is None or ticker not in hist_shares_outs:
                    raise ValueError(f'No data on shares outstanding for {ticker}')
                shares_outst = hist_shares_outs[ticker]

            # In case the historical shares outstanding dictionary has an entry, use it in preference to
            # Yahoo-Finance's API
            # elif hist_shares_outs is not None and ticker in hist_shares_outs \
            #         and (tickers_to_correct_for_splits is None or ticker not in tickers_to_correct_for_splits):
            #     shares_outst = hist_shares_outs[ticker]

            else:
                shares_outst = self.tickers.tickers[ticker].get_shares_full(start=start)
                if shares_outst is None or shares_outst.empty:
                    if hist_shares_outs is None or ticker not in hist_shares_outs:
                        raise ValueError(f'No data on shares outstanding for {ticker}')
                    # A special case where Yahoo Finance doesn't report any shares outstanding for a valid ticker
                    shares_outst = hist_shares_outs[ticker]
                else:
                    shares_outst = shares_outst.tz_localize(None)
                    # Unfortunately Yahoo-Finance occasionally reports duplicate values for shares outstanding
                    # for the same date. In such cases I take the most recent value.
                    shares_outst = shares_outst.groupby(level=0).last()
    
                    # Correction for the shares outstanding for companies that have multiple classes of shares that
                    # are listed, e.g. Alphabet's Class A 'GOOGL' and Class C 'GOOG' stocks or 'BRK-A' and 'BRK-B'
                    shares_outstanding = self.tickers.tickers[ticker].info.get('sharesOutstanding')
    
                    # Check if shares_outstanding is valid and significantly lower than the latest reported value
                    if shares_outstanding and shares_outstanding * 1.2 < shares_outst.iloc[-1].item():
                        shares_outstanding2 = self.tickers.tickers[ticker].info.get('impliedSharesOutstanding')\
                                              or shares_outst.iloc[-1].item()
                        print('Correcting the number of shares outstanding for {:s} from {:d} to {:d}'
                              .format(ticker, shares_outst.iloc[-1].item(),
                                      int(shares_outst.iloc[-1].item() * shares_outstanding / shares_outstanding2)))
    
                        shares_outst *= shares_outstanding / float(shares_outstanding2)
                        shares_outst = shares_outst.astype('int64')

                # Correcting for shares outstanding based on the override in hist_shares_outs (if any).
                # Only doing it Yahoo Finance reports a non-None shares outstanding.
                if hist_shares_outs is not None and ticker in hist_shares_outs\
                        and shares_outst is not hist_shares_outs[ticker]:
                    correction = hist_shares_outs[ticker]
                    missing_dates_back = shares_outst.loc[:correction.index[-1]].index.difference(correction.index)
                    missing_dates_back = missing_dates_back.union(
                        self.data.loc[:correction.index[-1]].index.difference(correction.index))
                    correction = pd.concat([correction, pd.Series(np.nan, index=missing_dates_back)]).sort_index()
                    correction = correction.bfill()

                    # As of late Yahoo-Finance reports correct shares outstanding data for some delisted shares.
                    # I use these data from Yahoo-Finance in preference to more coarse-grained data from overrides
                    # when it is clear that it is more accurate
                    overlap_idx = shares_outst.index.intersection(correction.index)
                    if len(overlap_idx) < 5  or  ((shares_outst.loc[overlap_idx] - correction[overlap_idx])
                                                   / shares_outst.loc[overlap_idx]).abs().mean() > 0.02:
                        shares_outst.update(correction)
                        print('\tExtra correction for the number of shares outstanding for {:s} '
                              'from {:%Y-%m-%d} to {:%Y-%m-%d}'.format(ticker, self.data.index[0], correction.index[-1]))

            # Yahoo-Finance doesn't report shares outstanding for each trading day. I compensate for it by rolling
            # forward the most recent reported value and then rolling backward the earliest available number.
            missing_dates = self.data.index.difference(shares_outst.index)
            shares_outst = pd.concat([shares_outst, pd.Series(np.nan, index=missing_dates)]).sort_index()
            shares_outst = shares_outst.ffill().bfill()

            # Getting rid of extraneous dates
            self.shares_outstanding[ticker] = shares_outst.loc[self.data.index]

        num_countries = len({self.get_exchange_suffix(ticker) for ticker in self.get_current_components()})
        warnings.filterwarnings('ignore', message='DataFrame is highly fragmented',
                                category=pd.errors.PerformanceWarning)
        self.capitalization = pd.DataFrame(0., index=self.data.index,
                                           columns=[Metrics.CAPITALIZATION, Metrics.TURNOVER])
        self.forward_dividend_yield = 0.
        self.forward_PE = 0.
        for ticker in self.ticker_symbols.keys():
            # print('Processing {:s}'.format(ticker))
            # df's first column is the closing price and the second is the volume
            df = self.data.loc(axis=1)[:, ticker].droplevel(1, axis=1)

            for (st, ed) in self.ticker_symbols[ticker]:
                # Turnover = Closing price x Volume
                self.capitalization.loc[st:ed, Metrics.TURNOVER]\
                    += df.loc[st:ed,Metrics.CLOSE] * df.loc[st:ed,Metrics.VOLUME]

                # Capitalization = Closing price x Shares outstanding.
                self.capitalization.loc[st:ed, Metrics.CAPITALIZATION]\
                    += df.loc[st:ed,Metrics.CLOSE] * self.shares_outstanding[ticker].loc[st:ed]
                self.capitalization.loc[st:ed, ticker]\
                    = df.loc[st:ed,Metrics.CLOSE] * self.shares_outstanding[ticker].loc[st:ed]

                # Most recent forward dividend yield and forward P/E
                if ticker in self.get_current_components():
                    self.forward_dividend_yield += (df.iloc[:,0] * self.shares_outstanding[ticker]).iloc[-1]\
                        * self.dividend_yield[ticker]

                    # Calculating forward P/E for the whole market using a capitalization-weighted approach
                    self.forward_PE += self.shares_outstanding[ticker].iloc[-1] * self.eps[ticker]

        self.forward_dividend_yield /= self.capitalization.iloc[-1,0]
        self.forward_PE = self.capitalization.iloc[-1,0] / self.forward_PE

        # Given that a stock index is used for calculating volatility, we need to use adjusted close prices.
        self.stock_index_data = stock_index
        if stock_index is not None:
            # Handy to get earlier data for the index for more accurate estimate of volatility
            self.stock_index_data = yfin.download(
                stock_index, start=start - pd.DateOffset(years=3), auto_adjust=True, actions=False, ignore_tz=True)\
                        .loc[:, (Metrics.ADJ_CLOSE, stock_index)]
            #        .loc[:, Metrics.ADJ_CLOSE], worked in older versions of yfinance
            
            # Required until the 'ignore_tz' parameter in the 'download' method starts working again
            self.stock_index_data = self.stock_index_data.tz_localize(None)
        
        # Must be initialized in a subclass
        self.riskless_rate = None
        
        # Required for the 'get_quarterly_stmt_data' and get_top_n_capitalization_for_x methods 
        if additional_share_classes is None:
            additional_share_classes = {}
        self.additional_share_classes = additional_share_classes

    @staticmethod
    def validate_method(method):
        allowed_methods = {'mean', 'first', 'last', 'min', 'max'}
        if method not in allowed_methods:
            raise ValueError(f"Method '{method}' not supported. Choose from: {', '.join(allowed_methods)}")

    def validate_tickers_in_market(self, tickers):
        if tickers is None or not set(tickers) <= self.ticker_symbols.keys():
            raise ValueError("Ticker symbols passed don't represent a subset of the market. "
                             'The following ticker symbols are not part of the market: '
                             f'{set(tickers) - self.ticker_symbols.keys()}')

    @staticmethod
    def get_forward_eps(ticker_obj, info):
        """
        Returns the best available forward EPS estimate.
        Priority:
          1. info['forwardEps']
          2. earnings_estimate average for +1y (or 0y)
          3. Derive from forwardPE + current price
        """
        # 1. Primary field
        eps = info.get('forwardEps')
        if eps is not None and not pd.isna(eps):
            return float(eps)

        # 2. Consensus from earnings_estimate
        est = ticker_obj.get_earnings_estimate()
        if est is not None and not est.empty:
            # Prefer next fiscal year (+1y), fall back to current year (0y)
            for period in ['+1y', '0y']:
                if period in est.index and 'avg' in est.columns:
                    val = est.loc[period, 'avg']
                    if pd.notna(val):
                        return float(val)

        # 3. Derive from forwardPE and price
        forward_pe = info.get('forwardPE')
        price = info.get('currentPrice') or info.get('regularMarketPrice') or info.get('previousClose')
        if forward_pe is not None and price is not None and forward_pe > 0 and price > 0:
            return float(price) / float(forward_pe)

        return None

    def get_capitalization(self, frequency='ME', method='mean', tickers=None):
        """
        Calculates the capitalization of a given market or a subset of stocks over time.
        If a frequency less granular than daily is provided, the data is downsampled accordingly.
        For the 'mean' method, the result is the average capitalization over each period.
        For other supported methods ('first', 'last', 'min', 'max'), the capitalization is derived
        from the respective day or value within each period.

        :param frequency: a standard Pandas frequency designator
            https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#timeseries-offset-aliases
        :param method: aggregation strategy applied during resampling, one of 'mean', 'first', 'last', 'min', 'max'
        :param tickers: a list of one or more ticker symbols
        :returns: a pd.Series object capturing the capitalization of the market
        """
        self.validate_method(method)
        if tickers is None:
            return self.capitalization.loc[:, Metrics.CAPITALIZATION].resample(frequency).agg(method).dropna()
        else:
            ret = pd.Series(0., index=self.data.index)
            for ticker in tickers:
                for (st, ed) in self.ticker_symbols[ticker]:
                    ret += self.capitalization.loc[st:ed, ticker]
            return ret if frequency in ['B', 'D', 'C'] else ret.resample(frequency).agg(method).dropna()

    def get_capitalization_for_industries(self, frequency='ME', method='mean'):
        """
        Calculates the capitalization of a given market per constituent industry.
        If a frequency less granular than daily is provided, the data is downsampled accordingly.
        For the 'mean' method, the result is the average capitalization over each period.
        For other supported methods ('first', 'last', 'min', 'max'), the capitalization is derived
        from the respective day or value within each period.
        """
        self.validate_method(method)
        ret = defaultdict(lambda: pd.Series(0., index=self.capitalization.index))
        for ticker in self.ticker_symbols:
            raw = self.tickers.tickers[ticker].info.get('industryKey')
            industry_key = raw if raw else self.get_industry_keys().get(ticker, Metrics.UNIDENTIFIED_SECTOR)
            ret[industry_key] = ret[industry_key].add(self.capitalization.loc[:, ticker], fill_value=0)
        ret = pd.DataFrame(ret).sort_index(axis=1)

        return ret if frequency in ['B', 'D', 'C'] else ret.resample(frequency).agg(method).dropna()

    def get_capitalization_for_sectors(self, frequency='ME', method='mean'):
        """
        Calculates the capitalization of a given market per constituent sector.
        If a frequency less granular than daily is provided, the data is downsampled accordingly.
        For the 'mean' method, the result is the average capitalization over each period.
        For other supported methods ('first', 'last', 'min', 'max'), the capitalization is derived
        from the respective day or value within each period.
        """
        industries_cap_df = self.get_capitalization_for_industries(frequency, method)
        ret = defaultdict(lambda: pd.Series(0., index=industries_cap_df.index))
        
        sector_cache = {}
        for industry_key, industry_cap in industries_cap_df.items():
            sector_key = sector_cache.setdefault(
                industry_key,
                yfin.Industry(industry_key).sector_key
            )
            ret[sector_key] += industry_cap
        return pd.DataFrame(ret).sort_index(axis=1)

    def adjust_for_additional_share_classes(self, cap_series):
        for additional_share_class, main_share_class in self.additional_share_classes.items():
            cap_series.loc[main_share_class] += cap_series.loc[additional_share_class]
            cap_series = cap_series.drop(additional_share_class)
        return cap_series

    def get_capitalization_for_companies(self, tickers, frequency='ME', method='mean',
                                         merge_additional_share_classes=True):
        """
        Calculates the capitalization of stocks represented by the 'tickers' parameter.
        If a frequency less granular than daily is provided, the data is downsampled accordingly.
        For the 'mean' method, the result is the average capitalization over each period.
        For other supported methods ('first', 'last', 'min', 'max'), the capitalization is derived
        from the respective day or value within each period.

        :param tickers: a list of one or more ticker symbols
        :param frequency: a standard Pandas frequency designator
            https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#timeseries-offset-aliases
        :param method: aggregation strategy applied during resampling, one of 'mean', 'first', 'last', 'min', 'max'
        :param merge_additional_share_classes: for companies that have multiple share classes listed (e.g. Google),
                                               indicates whether to merge the capitalization of different share classes
                                               into one
        :returns: a pd.DataFrame object capturing the capitalization of the companies represented by the 'tickers' parameter
        """
        self.validate_tickers_in_market(tickers)
        self.validate_method(method)
        cap_df = self.capitalization.loc[:, [self.CAPITALIZATION] + tickers]
        if merge_additional_share_classes and len(self.additional_share_classes) > 0\
                and set(tickers) & self.additional_share_classes.keys():
            cap_df = cap_df.copy()
            for additional_share_class, main_share_class in self.additional_share_classes.items():
                if additional_share_class in tickers and main_share_class in tickers:
                    cap_df.loc[:, main_share_class] += cap_df.loc[:, additional_share_class]
                    cap_df.drop(additional_share_class, axis=1, inplace=True)
        return cap_df if frequency in ['B', 'D', 'C'] else cap_df.resample(frequency).agg(method)

    def get_top_n_capitalization_companies_for_day(self, n, dt=None, merge_additional_share_classes=True):
        """
        Calculates the top-n capitalization companies for the market.

        :param n: the number of maximum capitalization companies to return
        :param dt: (string, int, date, datetime, Timestamp) – the date for which to return the top-n capitalization,
                   if None, the most recent business day is used
        :param merge_additional_share_classes: for companies that have multiple share classes listed (e.g. Google),
                                               indicates whether to merge the capitalization of different share classes
                                               into one
        :returns: a pd.Series object capturing the top-n capitalization companies for the market along with the
                  percentage share of their capitalization in the market. The pd.Series is indexed by the ticker
                  symbols.
        """
        if dt is None:
            dt = self.data.index[-1]
        idx = -1
        dt = BDay(0).rollback(dt) if BDay(0).rollback(dt) <= self.data.index[idx] else self.data.index[idx]
        while np.isnan(self.capitalization.loc[dt, self.CAPITALIZATION]):
            idx -= 1
            dt = self.data.index[idx]

        cap_series = self.capitalization.loc[dt, self.capitalization.columns[2:]]
        if merge_additional_share_classes and len(self.additional_share_classes) > 0:
            cap_series = cap_series.copy()
            cap_series = self.adjust_for_additional_share_classes(cap_series)

        topn = cap_series.nlargest(n).to_frame(self.CAPITALIZATION)
        topn[self.MKT_SHARE] = topn.iloc[:, 0] / self.capitalization.loc[dt, self.CAPITALIZATION]

        return topn

    def get_top_n_capitalization_companies_for_month(self, n, dt=None, method='mean',
                                                     merge_additional_share_classes=True):
        """
        Calculates the top-n capitalization companies for the market taking the average for the month specified.

        :param n: the number of maximum capitalization companies to return
        :param dt: (string, int, date, datetime, Timestamp) – the date for whose month to return the topn capitalization
                    if None, the most recent business day is used
        :param method: aggregation strategy applied during resampling, one of 'mean', 'first', 'last', 'min', 'max'
        :param merge_additional_share_classes: for companies that have multiple share classes listed (e.g. Google),
                                               indicates whether to merge the capitalization of different share classes
                                               into one
        :returns: a pd.Series object capturing the top-n capitalization companies for the market along with the
                  percentage share of their capitalization in the market. The pd.Series is indexed by the ticker
                  symbols.
        """
        self.validate_method(method)
        if dt is None:
            dt = self.data.index[-1]
        dt = MonthBegin(0).rollback(dt) if MonthBegin(0).rollback(dt) <= self.data.index[-1]\
            else MonthBegin(0).rollback(self.data.index[-1])
        resampled_cap = self.capitalization.resample('MS').agg(method)
        cap_series = resampled_cap.loc[dt, resampled_cap.columns[2:]]
        if merge_additional_share_classes and len(self.additional_share_classes) > 0:
            cap_series = self.adjust_for_additional_share_classes(cap_series)
        topn = cap_series.nlargest(n).to_frame(self.CAPITALIZATION)
        topn[self.MKT_SHARE] = topn.iloc[:, 0] / resampled_cap.loc[dt, self.CAPITALIZATION]
        return topn

    def get_top_n_capitalization_companies_for_year(self, n, dt=None, method='mean',
                                                    merge_additional_share_classes=True):
        """
        Calculates the top-n capitalization companies for the market taking the average for the year specified.

        :param n: the number of maximum capitalization companies to return
        :param dt: (string, int, date, datetime, Timestamp) – the date for whose year to return the topn capitalization
                    if None, the current year is used
        :param method: aggregation strategy applied during resampling, one of 'mean', 'first', 'last', 'min', 'max'
        :param merge_additional_share_classes: for companies that have multiple share classes listed (e.g. Google),
                                               indicates whether to merge the capitalization of different share classes
                                               into one
        :returns: a pd.Series object capturing the top-n capitalization companies for the market along with the
                  percentage share of their capitalization in the market. The pd.Series is indexed by the ticker
                  symbols.
        """
        self.validate_method(method)
        if dt is None:
            dt = self.data.index[-1]
        dt = YearBegin(0).rollback(dt) if YearBegin(0).rollback(dt) <= self.data.index[-1]\
            else YearBegin(0).rollback(self.data.index[-1])
        resampled_cap = self.capitalization.resample('YS').agg(method)
        cap_series = resampled_cap.loc[dt, resampled_cap.columns[2:]]
        if merge_additional_share_classes and len(self.additional_share_classes) > 0:
            cap_series = self.adjust_for_additional_share_classes(cap_series)
        topn = cap_series.nlargest(n).to_frame(self.CAPITALIZATION)
        topn[self.MKT_SHARE] = topn.iloc[:, 0] / resampled_cap.loc[dt, self.CAPITALIZATION]
        return topn

    def get_daily_trading_value_ds(self, tickers=None):
        if tickers is None:
            daily_turnover = self.capitalization.loc[:, Metrics.TURNOVER].copy()
        else:
            daily_turnover = pd.Series(0., index=self.data.index)
            for ticker in tickers:
                for (st, ed) in self.ticker_symbols[ticker]:
                    daily_turnover += self.data.loc[st:ed, (Metrics.CLOSE, ticker)]\
                        * self.data.loc[st:ed, (Metrics.VOLUME, ticker)]
        return daily_turnover

    def get_daily_trading_value(self, frequency='ME', tickers=None):
        """
        Calculates a total daily trading value of stocks in the market implied by this object.
        Downsamples if a less granular frequency than daily is specified. Takes a cumulative turnover over periods
        implied by the 'frequency' parameter and then annualizes it.

        :param frequency: a standard Pandas frequency designator
            https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#timeseries-offset-aliases
        :param tickers: a list of one or more ticker symbols
        :returns: a pd.Series object capturing the turnover
        """
        return self.get_daily_trading_value_ds(tickers).resample(frequency).mean().dropna().rename(self.TOTAL_VALUE)

    def get_annual_trading_value(self, frequency='ME', tickers=None):
        """
        Calculates the annual trading value of stocks based on resampled daily trading data.

        The method resamples daily trading values to the specified frequency, computing an annualized total.
        For monthly-like frequencies ('ME', 'MS', 'BMS', 'BME'), it sums the monthly averages and multiplies by 12.
        For year-end frequencies ('YS', 'YE', 'BYS', 'BYE'), it directly sums the yearly values.
        If the final period does not cover a complete month or year, the method estimates the last value
        using the most recent average trading activity.

        :param frequency: Pandas offset alias indicating the desired resampling frequency
            (e.g., 'ME' for month-end, 'YE' for year-end).
            See: https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#timeseries-offset-aliases
        :param tickers: Optional list of ticker symbols to filter daily trading value calculations.
        :returns: pd.Series of annualized trading value per period at the specified frequency.
        """
        tmp = self.get_daily_trading_value_ds(tickers)
        ret = tmp.resample(frequency).mean().dropna().rename(self.TOTAL_VALUE) * self.TRADING_DAYS_IN_YEAR
        if frequency in ['ME', 'MS', 'BMS', 'BME']:
            ret2 = tmp.resample(frequency).sum().rename(self.TOTAL_VALUE) * 12
            # In case it's not a full month, use an estimate from daily value traded
            if tmp.index[-1] < tmp.index[-1] + BMonthEnd(0):
                ret2.iloc[-1] = ret.iloc[-1]
            return ret2
        elif frequency in ['YS', 'YE', 'BYS', 'BYE']:
            ret2 = tmp.resample(frequency).sum().rename(self.TOTAL_VALUE)
            # In case it's not a full year, use an estimate from daily value traded
            if tmp.index[-1] < tmp.index[-1] + BYearEnd(0):
                ret2.iloc[-1] = ret.iloc[-1]
            return ret2
        return ret

    def get_daily_turnover(self, frequency='ME', tickers=None):
        """
        Calculates a daily turnover ratio of stocks in the market implied by this object to its capitalization.
        Downsamples if a less granular frequency than daily is specified. Takes an average turnover over periods
        implied by the 'frequency' parameter.

        :param frequency: a standard Pandas frequency designator
            https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#timeseries-offset-aliases
        :param tickers: a list of one or more ticker symbols
        :returns: a pd.Series object capturing the turnover
        """
        daily_turnover = self.get_daily_trading_value_ds(tickers)
        daily_turnover /= self.get_capitalization('B', tickers=tickers) if tickers\
            else self.capitalization.loc[:, Metrics.CAPITALIZATION]
        return daily_turnover.resample(frequency).mean().dropna()

    def get_annual_turnover(self, frequency='ME', method='mean', tickers=None):
        """
        Calculates an annual turnover ratio of stocks in the market implied by this object to its capitalization.
        If a frequency less granular than daily is specified, data is downsampled accordingly.
        The annual trading value is divided by capitalization resampled to the target frequency and
        aggregated using the specified method.

        :param frequency: a standard Pandas frequency designator
            https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#timeseries-offset-aliases
        :param method: aggregation strategy applied during resampling, one of 'mean', 'first', 'last', 'min', 'max'
        :param tickers: a list of one or more ticker symbols
        :returns: a pd.Series object capturing the turnover
        """
        self.validate_method(method)
        if frequency in ['ME', 'MS', 'BMS', 'BME', 'YS', 'YE', 'BYS', 'BYE']:
            ret = self.get_annual_trading_value(frequency, tickers)
            if tickers is None:
                ret /= self.capitalization.loc[:, Metrics.CAPITALIZATION].resample(frequency).agg(method)
            else:
                ret /= self.get_capitalization('B', tickers=tickers).resample(frequency).agg(method)
            return ret
        return self.get_daily_turnover(frequency, tickers) * self.TRADING_DAYS_IN_YEAR

    def get_annual_volatility(self, alpha=1-.94453, frequency='ME', include_next_month=False):
        """
        Calculates an annual volatility of a market represented by the stock market index used when constructing
        this instance of Metrics. It uses an exponentially weighted moving average (EWMA) with a given smoothing factor
        alpha. It downsamples it if a less granular frequency than daily is specified. When downsampling it takes
        an average volatility over periods implied by the 'frequency' parameter.

        :param alpha: a smoothing factor alpha. Then calculating the EWMA, the most recent observation will be
                      multiplied by 'alpha', while the previous estimate of EMWA by '(1-alpha)'
        :param frequency: a standard Pandas frequency designator
            https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#timeseries-offset-aliases
        :param include_next_month: indicates if the implied volatility for the next month derived from index options
                                   should be included
        :returns: a pd.Series object capturing the volatility
        """
        if self.stock_index_data is None:
            return None
        vol = self.stock_index_data.pct_change().ewm(alpha=alpha).std() * self.TO_ANNUAL_MULTIPLIER
        st = MonthBegin(0).rollback(self.data.index[0])
        ret = vol.resample(frequency).mean().dropna().rename(self.VOLATILITY).loc[st:]
        idx_name = self.stock_index_data.name[1] if self.stock_index_data.name is not None else None
        if include_next_month and idx_name is not None and idx_name in self.INDEX_TO_VOLATILITY_MAP\
                and frequency in ['ME', 'MS']:
            impl_volatility = yfin.Ticker(self.INDEX_TO_VOLATILITY_MAP[idx_name]).history(period='5d')
            impl_volatility = impl_volatility.loc[:, self.CLOSE].resample(frequency).last() / 100.
            impl_volatility.index = impl_volatility.index.shift(1)
            ret = pd.concat([ret, impl_volatility.tz_localize(None).iloc[-1:]])
        return ret

    def get_current_components(self):
        """
        Returns the current set of components in a given stock market.
        """
        return [k for k, periods in self.ticker_symbols.items() if periods[-1][1] is None]

    def get_beta(self, tickers, weights=None, years=5, use_adjusted_close=False):
        """
        Calculates the Capital Asset Pricing Model beta of a group of stocks represented by 'tickers' relative to the
        market portfolio represented by 'self.stock_index_data', if any. It uses prices at the beginning of each
        month and goes back to min('years', start-date-used-to-construct-this-object). When multiple tickers are
        specified, assumes an equal allocation of funds to each stock unless overridden with the 'weights' parameter.

        :param tickers: a list of one or more ticker symbols
        :param weights: a list of float numbers summing up to 1. If more than one ticker symbol is specified, it
                        determines how much to allocate to a particular stock in a portfolio made up of 'tickers'
        :param years: an integer designating how many years in the past to go to calculate the beta of the portfolio
                      made up of 'tickers'
        :param use_adjusted_close: indicates whether to use adjusted closing prices, which produces more accurate
                                   results at the expense of extra network calls to Yahoo-Finance APIs
        :returns: a pd.Series object capturing the beta or None if self.stock_index_data
        """
        if self.stock_index_data is None:
            return None
        n = len(tickers)
        st = MonthBegin(0).rollback(self.stock_index_data.index[-1] - pd.DateOffset(years=years))
        if use_adjusted_close:
            tickers = yfin.Tickers(tickers) if n > 1 else yfin.Ticker(tickers[0])
            # When calculating the Beta of a portfolio relative to the market, it's better to use adjusted close prices
            # and not close prices
            if n > 1:
                portfolio = tickers.download(start=MonthBegin(0).rollback(self.data.index[0]),
                                             auto_adjust=True, actions=False, ignore_tz=True)
                # Required until the 'ignore_tz' parameter in the 'download' method starts working again
                portfolio.index = portfolio.index.tz_localize(None)
            else:
                portfolio = tickers.history(start=MonthBegin(0).rollback(self.data.index[0]),
                                            auto_adjust=True, actions=False)
                portfolio.index = portfolio.index.tz_localize(None)
            portfolio = portfolio.loc[:, Metrics.CLOSE]
        else:
            portfolio = self.data.loc[:, (Metrics.CLOSE, tickers)]
        if n > 1:
            if weights is None:
                weights = pd.Series([1. / n] * n, index=portfolio.columns)
            else:
                if len(weights) != n or not isclose(sum(weights), 1.):
                    raise ValueError('Weights are not specified correctly')
                if not isinstance(weights, pd.Series):
                    weights = pd.Series(weights, index=portfolio.columns)
                else:
                    weights.index = portfolio.columns
            weights = weights.div(portfolio.iloc[0, :])
            portfolio = portfolio.mul(weights, axis=1)
            portfolio = portfolio.sum(axis=1)
        portfolio = portfolio.resample('MS').first().pct_change().loc[st:].dropna().squeeze()
        market = self.stock_index_data.resample('MS').first().pct_change().loc[st:].dropna()
        common_index = portfolio.index.intersection(market.index)
        portfolio = portfolio.loc[common_index[0]:]
        market = market.loc[common_index[0]:]
        return market.cov(portfolio) / market.var()
    
    def get_excess_return_helper(self, years=2, frequency='ME', sharpe_ratio=False):
        """
        Calculates either an excess return of the marker over the riskless rate or ex-post Sharpe ratio
        of the market represented by this object.

        :param years: an integer designating how many years in the past to go to calculate the volatility of the market
                      that this object represents
        :param frequency: a standard Pandas frequency designator
            https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#timeseries-offset-aliases must
            be limited to ME, BME, MS, or BMS.
        :param sharpe_ratio: a boolean indicating what to return: if False calculate excess returns, if True the
                             Sharpe ratio
        :returns: a pd.Series object capturing the Sharpe ratio of the market represented by this object
        """
        if self.stock_index_data is None or self.riskless_rate is None:
            return None
        if frequency not in ['ME', 'BME', 'MS', 'BMS']:
            raise ValueError(f'Frequency {frequency} is not supported')
        if frequency in ['MS', 'BMS']:
            riskless_rate = self.riskless_rate.resample(frequency).first()
            market = self.stock_index_data.resample(frequency).first()
        else:
            riskless_rate = self.riskless_rate.resample(frequency).last()
            market = self.stock_index_data.resample(frequency).last()
        market = market.pct_change(12).dropna()
        riskless_rate = riskless_rate.shift(12).dropna()
        volatility = market.rolling(12 * years).std().dropna()

        common_index = volatility.index.intersection(market.index).intersection(riskless_rate.index)
        st = max(MonthBegin(0).rollback(self.data.index[0]), common_index[0])
        volatility = volatility.loc[st:]
        market = market.loc[st:]
        riskless_rate = riskless_rate.loc[st:]
        return (market - riskless_rate) / volatility if sharpe_ratio else market - riskless_rate

    def get_excess_return(self, years=2, frequency='ME'):
        """
        Calculates ex-post excess annual return of the market represented by this object over 1-year riskless rate.
        """
        return self.get_excess_return_helper(years, frequency, False)

    def get_sharpe_ratio(self, years=2, frequency='ME'):
        """
        Calculates ex-post Sharpe ratio of the market represented by this object.

        :param years: an integer designating how many years in the past to go to calculate the volatility of the market
                      that this object represents
        :param frequency: a standard Pandas frequency designator
            https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#timeseries-offset-aliases must
            be limited to M, BM, MS, or BMS.
        :returns: a pd.Series object capturing the Sharpe ratio of the market represented by this object
        """
        return self.get_excess_return_helper(years, frequency, True)

    def get_roe_and_pb(self, tickers, forward_horizon: str="current",
                       quarter_end: date | pd.Timestamp | str | None = None):
        """
        Constructs a DataFrame indexed by tickers with the following columns:
          - ROE              : current reported ROE (TTM) from yfinance.info
          - P/B              : current Price-to-Book from yfinance.info (when quarter_end=None)
                               or historical P/B from get_valuation_measures() (when quarter_end provided)
          - Forward ROE      : projected ROE for the selected fiscal year
          - Forward P/B      : projected P/B for the selected fiscal year, assumes markets already
                               take into account projected earnings growth and the current price reflects it

        Parameters
        ----------
        forward_horizon : str, default "current"
            "current" → uses current fiscal year ('0y')
            "next"    → uses next fiscal year ('+1y')
        quarter_end : date | pd.Timestamp | str | None, default None
            Quarter-end date for which to fetch P/B from get_valuation_measures().
            If None, falls back to current behavior (latest from .info).
            The date will be normalized to the nearest calendar quarter end if needed.
        """
        ret = pd.DataFrame(index=tickers, columns=['ROE', 'P/B', 'Forward ROE'])

        period_map = {"current": "0y", "next": "+1y"}
        target_period = period_map.get(forward_horizon.lower(), "0y")

        for ticker in tickers:
            t = self.tickers.tickers[ticker]
            info = t.info

            # === CURRENT ROE & P/B ===
            if all(k in info for k in ('returnOnEquity', 'priceToBook')):
                ret.loc[ticker, 'ROE'] = info['returnOnEquity']
                ret.loc[ticker, 'P/B'] = info['priceToBook']

                # No longer needed
                # if ticker.endswith('.L'):
                #     ret.loc[ticker, 'P/B'] /= 100.

            # A more accurate value of P/B
            if quarter_end:
                ret.loc[ticker, 'P/B'] = np.nan
                val_measures = t.get_valuation_measures()

                # Normalize quarter_end to QuarterEnd if needed
                if not isinstance(quarter_end, pd.Timestamp):
                    quarter_end = pd.Timestamp(quarter_end).normalize()
                # Always apply rollforward
                quarter_end = pd.offsets.QuarterEnd(0).rollforward(quarter_end)

                # Depending on the exact shape of val_measures (it can vary by yfinance version)
                # Typical cases: multi-index, columns as dates, or rows as periods
                if not val_measures.empty:
                    val_measures = val_measures.iloc[:, 1:].set_axis(pd.DatetimeIndex(val_measures.columns[1:]), axis=1)
                    pb_idx = 'Price/Book' if 'Price/Book' in val_measures.index else 'priceToBook'
                    try:
                        ret.loc[ticker, 'P/B'] = pd.to_numeric(val_measures.loc[pb_idx, quarter_end], errors='coerce')
                    except (KeyError, IndexError):
                        pass

            # ------------------------------------------------------------------
            # Forward ROE & Forward P/B
            # ------------------------------------------------------------------
            try:
                earnings_est = t.get_earnings_estimate()

                eps_0y = (earnings_est.loc["0y", "avg"]
                          if "0y" in earnings_est.index else None)
                eps_target = (earnings_est.loc[target_period, "avg"]
                              if target_period in earnings_est.index else None)

                if pd.isna(eps_target) or eps_target == 0:
                    continue

                # --------------------------------------------------------------
                # 1. Reliable beginning-of-current-fiscal-year BVPS (BV₀)
                # --------------------------------------------------------------
                BV0 = None
                shares_series = self.shares_outstanding.get(ticker)

                bs = t.balance_sheet
                if bs is not None and not bs.empty\
                        and shares_series is not None and not shares_series.empty:

                    equity_candidates = [
                        'Stockholders Equity',
                        'Total Stockholders Equity',
                        'Common Stock Equity',
                        'Total Equity Gross Minority Interest',
                        'Total Equity'
                    ]
                    equity_row = next((r for r in equity_candidates if r in bs.index), None)

                    if equity_row is not None:
                        last_fy_end = info.get('lastFiscalYearEnd')
                        col = None

                        if last_fy_end is not None:
                            last_fy_end = pd.Timestamp(last_fy_end, unit='s').normalize()
                            cols = pd.DatetimeIndex(bs.columns)
                            # Accept a column within ±15 days of the reported FY end
                            candidates = cols[(cols >= last_fy_end - pd.Timedelta(days=15)) &
                                              (cols <= last_fy_end + pd.Timedelta(days=15))]
                            if len(candidates) > 0:
                                col = candidates[-1]  # most recent acceptable
                            else:
                                # nearest column that is not after the FY end
                                earlier = cols[cols <= last_fy_end + pd.Timedelta(days=15)]
                                if len(earlier) > 0:
                                    col = earlier[-1]

                        # Fallback: second-most-recent annual column
                        # (normally the prior year-end when the latest column is still intra-year)
                        if col is None and len(bs.columns) >= 2:
                            col = bs.columns[1]

                        if col is not None:
                            equity = bs.loc[equity_row, col]
                            if pd.notna(equity):
                                # Look up shares outstanding on (or nearest to) that date
                                # from the class’s already-cleaned historical series
                                try:
                                    # Exact match or nearest prior trading day
                                    if col in shares_series.index:
                                        shares = shares_series.loc[col]
                                    else:
                                        # asof / nearest previous
                                        shares = shares_series.asof(col)
                                    if pd.notna(shares) and shares > 0:
                                        BV0 = float(equity) / float(shares)
                                except Exception:
                                    pass

                # Ultimate fallback – only safe early in the fiscal year
                if BV0 is None or pd.isna(BV0) or BV0 <= 0:
                    BV0 = info.get('bookValue', 0.0) or 0.0
                    if pd.isna(BV0):
                        BV0 = 0.0

                payout = info.get('payoutRatio', 0.0) or 0.0
                if pd.isna(payout):
                    payout = 0.0

                # --------------------------------------------------------------
                # 2. Clean-surplus projection – correct branching for both horizons
                # --------------------------------------------------------------
                retained_0y = (eps_0y * (1.0 - payout)) if pd.notna(eps_0y) else 0.0
                BV_end_current = BV0 + retained_0y

                if target_period == "0y":
                    BV_begin_target = BV0
                    retained_target = retained_0y
                else:  # "+1y"
                    BV_begin_target = BV_end_current
                    retained_target = eps_target * (1.0 - payout)

                BV_end_target = BV_begin_target + retained_target

                # --------------------------------------------------------------
                # 3. Forward ROE (average equity) and Forward P/B
                # --------------------------------------------------------------
                avg_BV = (BV_begin_target + BV_end_target) / 2.0
                if avg_BV > 0:
                    ret.loc[ticker, 'Forward ROE'] = eps_target / avg_BV

                price = info.get('currentPrice') or info.get('regularMarketPrice')
                if ticker.endswith('.L') and price is not None:
                    price = price / 100.0

                if pd.notna(price) and price > 0 and BV_end_target > 0:
                    ret.loc[ticker, 'Forward P/B'] = price / BV_end_target

            except Exception:
                # Leave Forward ROE / Forward P/B as NaN
                pass

        return ret

    def get_banking_sector_components(self):
        """
        Returns a list of ticker symbols from the market this object represents that belong to the banking sector.
        The banking sector is defined as companies belonging to the 'Financial Services' sector and one of the following
        three industries: banks-regional, banks-diversified, capital-markets. The latter represents banks such as
        The Goldman Sachs and Morgan Stanley.
        """
        ret = []
        for ticker in self.get_current_components():
            if ticker in self.additional_share_classes:
                # Ignoring additional share class for {ticker} to avoid double counting'
                continue
            if self.tickers.tickers[ticker].info.get('industryKey') in self.BANKING_INDUSTRIES:
                ret.append(ticker)
        return ret

    def get_sector_breakdown_for_day(self, dt=None):
        """
        Compute the sector breakdown for the market on a specified day, based on relative capitalization.
        
        Parameters:
            dt (str | int | date | datetime | pd.Timestamp, optional): 
                The date for which to compute the sector breakdown. 
                If None, defaults to the most recent business day available.
        
        Returns:
            pd.Series: A series representing the market breakdown by sector, 
                       with values proportional to each sector's total market capitalization.
        """
        if dt is None:
            dt = self.data.index[-1]
        idx = -1
        dt = BDay(0).rollback(dt) if BDay(0).rollback(dt) <= self.data.index[idx] else self.data.index[idx]
        while np.isnan(self.capitalization.loc[dt, self.CAPITALIZATION]):
            idx -= 1
            dt = self.data.index[idx]

        ret = defaultdict(float)

        sectors_dict = self.get_sector_keys()
        for ticker in self.ticker_symbols.keys():
            if not self.is_ticker_in_market(ticker, dt): continue
            raw = self.tickers.tickers[ticker].info.get('sectorKey')
            sector_key = raw if raw else sectors_dict.get(ticker, Metrics.UNIDENTIFIED_SECTOR)
            ret[sector_key] += self.capitalization.loc[dt, ticker]

        return pd.Series(ret) / self.capitalization.loc[dt, Metrics.CAPITALIZATION]

    def tickers_to_display_names(self, tickers, max_len=15):
        """
        Returns displayable names for ticker symbols passed via the 'tickers' parameter.

        :param tickers: an iterable object containing ticker symbols whose display names need to be looked up
        :param max_len: designates the maximum length of a name, in case a name is longer than 'max_len' it gets
                        trimmed to 'max_len' with the last two symbols being '..', it must be at least 7 symbols long.
                        If you want a shorter name, just use the ticker symbol.
        :returns: a list object having the same length as the 'tickers' parameter and containing the corresponding
                  displayable names for each ticker
        """
        if max_len < 7:
            raise ValueError(f"max_len of {max_len} is too short, you'd better use ticker symbols directly")
        ret = []
        market_comps = self.ticker_symbols.keys()
        for ticker in tickers:
            if ticker in market_comps and self.tickers.tickers[ticker]:
                dn = self.tickers.tickers[ticker].info.get('displayName')\
                      or self.tickers.tickers[ticker].info.get('shortName')\
                      or self.tickers.tickers[ticker].info.get('longBusinessSummary')
                if dn.lower().startswith('the '):
                    dn = dn[4:]
                if len(dn) > max_len:
                    dn = dn[:max_len].rstrip()
                    dn = dn[:len(dn)-2] + '..'
                ret.append(dn)
        return ret

    @staticmethod
    def get_exchange_suffix(ticker):
        comps = ticker.split('.')
        sfx = '.' + comps[-1]
        return None if len(comps) == 1 else sfx

    @staticmethod
    def tickers_to_dict(tickers, st):
        """
        Converts a list of ticker symbols into a dictionary whose keys are the same ticker symbols and whose values
        are lists with one (start-date, end-date) pair indicating since when a particular ticker has been part of
        the market
        """
        return {ticker: [(st, None)] for ticker in tickers}

    def is_ticker_in_market(self, ticker, dt):
        """
        Check if the given ticker is part of the market on the specified date.

        :param ticker: str, the ticker symbol to check
        :param dt: str, datetime, or Timestamp, the date to check
        :return: bool, True if the ticker is in the market on the date, False otherwise
        """
        # Convert the input date to a pandas Timestamp
        dt = pd.to_datetime(dt)

        # Check each period
        for entry, exit in self.ticker_symbols[ticker]:
            if entry <= dt and (exit is None or dt <= exit):
                return True

        # No matching period found
        return False

    def get_first_entry_last_exit(self, ticker):
        """
        Retrieve the first entry date and the last exit date for a ticker as a tuple.

        Args:
            ticker (str): The ticker symbol to query.

        Returns:
            tuple: (first_entry, last_exit) where first_entry is the earliest entry date
                   and last_exit is the most recent exit date (or None if still active).
        """
        periods = self.ticker_symbols[ticker]
        first_entry = periods[0][0]  # Entry date of the first period
        last_exit = periods[-1][1]  # Exit date of the last period
        return (first_entry, last_exit)

    def get_industry_keys(self):
        """
        Returns a dictionary whose keys are delisted tickers that were once part of this market and whose values
        are their corresponding industry keys.
        """
        return {}

    def get_sector_keys(self):
        """
        Returns a dictionary whose keys are delisted tickers that were once part of this market and whose values
        are their corresponding sector keys.
        """

        # Cache Industry → sector_key lookups
        sector_cache = {}

        return {
            ticker: sector_cache.setdefault(
                industry_key,
                yfin.Industry(industry_key).sector_key
            )
            for ticker, industry_key in self.get_industry_keys().items()
        }

    def calculate_financial_metrics(self, tickers: list, expected_market_return: float = .05,
                                    statutory_tax_rate: float = .21, currency_conversion_df = None,
                                    include_operating_metrics: bool = False) -> pd.DataFrame:
        """
        Takes a list of ticker symbols and returns a pandas DataFrame with efficiency metrics (ROIC, WACC, ROE, Cost of Equity)

        All  calculations (NOPAT, ROIC, after-tax cost of debt, Invested Capital, etc.)
        are aligned with the INSEAD IDP lectures.
        """
        self.validate_tickers_in_market(tickers)
        risk_free_rates = self.riskless_rate.resample('ME').last()
        market_caps = self.get_capitalization_for_companies(tickers, 'ME', 'last').iloc[:,1:].T

        def get_value(df, date, possible_keys):
            """Helper: returns first non-NaN value from possible_keys, else 0."""
            if date not in df.columns:
                return 0
            for key in possible_keys:
                if key in df.index:
                    val = df.loc[key, date]
                    if pd.notna(val):
                        return val
            return 0

        def sum_values(df, date, possible_keys):
            """Sum all non-NaN values from the list of possible keys (used for NOWC and NOLTA)."""
            if date not in df.columns:
                return 0.0
            total = 0.0
            for key in possible_keys:
                if key in df.index:
                    val = df.loc[key, date]
                    if pd.notna(val):
                        total += val
            return total

        rows = []

        for symbol in tickers:
            ticker = self.tickers.tickers[symbol]
            try:
                income_stmt = ticker.income_stmt
                balance_sheet = ticker.balance_sheet
                quarterly_income = ticker.quarterly_income_stmt  # for TTM fallback
            except Exception as e:
                print(f'Warning: failed to fetch IS or BS for {symbol}: {e}')

            # Latest beta (used for all years)
            beta = ticker.info.get("beta")
            if beta is None or pd.isna(beta):
                beta = self.get_beta([symbol])

            # === COMPUTE CURRENT TTM EFFECTIVE TAX RATE (ultimate fallback) ===
            ttm_tax_rate = statutory_tax_rate
            try:
                if not quarterly_income.empty:
                    tax_prov_ttm = get_value(quarterly_income, quarterly_income.columns[0],
                                             ["Tax Provision", "Income Tax Expense"])
                    pretax_ttm = get_value(quarterly_income, quarterly_income.columns[0],
                                           ["Pretax Income", "Income Before Tax"])
                    if pd.notna(pretax_ttm) and pretax_ttm != 0:
                        ttm_tax_rate = tax_prov_ttm / pretax_ttm
            except:
                pass

            income_dates = sorted(income_stmt.columns)

            prev_total_equity = None
            prev_net_debt = None
            prev_ic = None
            prev_gross_debt = None
            prev_effective_tax_rate = None

            for date in income_dates:
                year = date.year

                # === INCOME STATEMENT ===
                tax_provision = get_value(income_stmt, date,
                                          ["Tax Provision", "Income Tax Expense", "Provision for Income Taxes",
                                           "Provision For Income Taxes", "Taxes"])
                pretax_income = get_value(income_stmt, date, ["Pretax Income", "Income Before Tax",
                                                              "Pretax Income From Continuing Operations",
                                                              "Income Before Tax And Minority Interest",
                                                              "Earnings Before Taxes"])
                net_income = get_value(income_stmt, date, ["Net Income", "Net Income Common Stockholders",
                                                           "Net Income From Continuing Operations",
                                                           "Net Income From Continuing Ops"])

                raw_net_interest = get_value(income_stmt, date, ["Interest Expense", "Interest Expense Non Operating",
                                                                 "Interest Expense - Net",
                                                                 "Non Operating Interest Expense",
                                                                 "Net Non Operating Interest Income Expense",
                                                                 "Finance Costs", "Interest and Other Expense",
                                                                 "Interest Expense And Other"])
                net_interest = abs(raw_net_interest)

                non_recurring_items = get_value(income_stmt, date, ["Non Recurring", "Non Recurring Items",
                                                                    "Other Non-Operating Income (Expense)",
                                                                    "Non-operating Income (Expense)",
                                                                    "Total Unusual Items"])

                effective_tax_rate = tax_provision / pretax_income\
                    if pd.notna(pretax_income) and pretax_income != 0 else pd.NA

                # Fallback order: previous year → current TTM → 21%
                if pd.isna(effective_tax_rate) or effective_tax_rate == 0:
                    effective_tax_rate = prev_effective_tax_rate\
                        if prev_effective_tax_rate is not None else ttm_tax_rate

                effective_tax_rate = max(0.0, min(1.0, effective_tax_rate))

                nopat = net_income + net_interest * (1 - effective_tax_rate)
                recurring_nopat = nopat + non_recurring_items * (1 - effective_tax_rate)
                recurring_net_income = net_income + non_recurring_items * (1 - effective_tax_rate)

                # Sales
                sales = get_value(income_stmt, date, ["Total Revenue", "Revenue", "Sales", "Net Sales"])

                # === BALANCE SHEET ===
                current_total_equity = get_value(balance_sheet, date,
                                                 ["Total Equity Gross Minority Interest", "Total Equity",
                                                  "Stockholders Equity", "Equity Attributable to Parent",
                                                  "Total Stockholder Equity", "Common Stock Equity"])

                # Net Debt
                current_net_debt = 0
                if date in balance_sheet.columns:
                    if "Net Debt" in balance_sheet.index and pd.notna(balance_sheet.loc["Net Debt", date]):
                        current_net_debt = balance_sheet.loc["Net Debt", date]
                    else:
                        cash = get_value(balance_sheet, date, ["Cash And Cash Equivalents",
                                                               "Cash Cash Equivalents And Short Term Investments",
                                                               "Cash And Short Term Investments"])
                        short_term_invest = get_value(balance_sheet, date, ["Short Term Investments"])
                        total_cash = cash + short_term_invest
                        current_debt = get_value(balance_sheet, date, ["Current Debt", "Short Term Debt",
                                                                       "Current Debt And Capital Lease Obligation",
                                                                       "Current Debt And Capital Lease Obligations",
                                                                       "Short/Current Long Term Debt"])
                        long_term_debt = get_value(balance_sheet, date,
                                                   ["Long Term Debt", "Long Term Debt And Capital Lease Obligation",
                                                    "Long Term Debt (Excluding Capital Lease)"])
                        total_debt = current_debt + long_term_debt
                        if total_debt == 0:
                            total_debt = get_value(balance_sheet, date, ["Total Debt"])
                        current_net_debt = total_debt - total_cash

                # Gross Debt (for after-tax cost of debt)
                current_gross_debt = 0
                if date in balance_sheet.columns:
                    current_gross_debt = abs(get_value(balance_sheet, date, ["Total Debt"]))
                    if current_gross_debt == 0:
                        current_debt = abs(get_value(balance_sheet, date, ["Current Debt", "Short Term Debt",
                                                                           "Current Debt And Capital Lease Obligation",
                                                                           "Current Debt And Capital Lease Obligations",
                                                                           "Short/Current Long Term Debt",
                                                                           "Current Portion Of Long Term Debt"]))
                        long_term_debt = abs(get_value(balance_sheet, date,
                                                       ["Long Term Debt", "Long Term Debt And Capital Lease Obligation",
                                                        "Long Term Debt (Excluding Capital Lease)", "Long-term Debt"]))
                        current_gross_debt = current_debt + long_term_debt
                    if current_gross_debt == 0:
                        for idx in balance_sheet.index:
                            if "Debt" in idx and "Net" not in idx:
                                val = balance_sheet.loc[idx, date]
                                if pd.notna(val):
                                    current_gross_debt += abs(val)
                    if current_gross_debt == 0 and "Net Debt" in balance_sheet.index and pd.notna(
                            balance_sheet.loc["Net Debt", date]):
                        cash = get_value(balance_sheet, date, ["Cash And Cash Equivalents",
                                                               "Cash Cash Equivalents And Short Term Investments",
                                                               "Cash And Short Term Investments"])
                        short_term_invest = get_value(balance_sheet, date, ["Short Term Investments"])
                        total_cash = cash + short_term_invest
                        current_gross_debt = abs(balance_sheet.loc["Net Debt", date]) + total_cash

                # For banks ROIC and invested capital are less clearly defined as for non-financial companies
                if ticker.info['industryKey'] in self.BANKING_INDUSTRIES:
                    invested_capital = current_total_equity + current_gross_debt
                else:
                    # Some cash-rich companies such as Adyen might have large negative net debt,
                    # taking it into account...
                    invested_capital = current_total_equity + max(0, current_net_debt)

                # === OPERATING ASSETS (NOWC + NOLTA) ===
                if include_operating_metrics:
                    # Net Operating Working Capital (NOWC)
                    op_current_assets = sum_values(balance_sheet, date, [
                        "Accounts Receivable", "Receivables", "Net Receivables",
                        "Inventory", "Inventories", "Prepaid Expenses", "Other Current Assets"
                    ])
                    op_current_liab = sum_values(balance_sheet, date, [
                        "Accounts Payable", "Payables", "Accrued Expenses", "Accrued Liabilities",
                        "Deferred Revenue", "Other Current Liabilities"
                    ])
                    nowc = op_current_assets - op_current_liab

                    # Net Operating Long-Term Assets (NOLTA)
                    op_lt_assets = sum_values(balance_sheet, date, [
                        "Property Plant and Equipment Net", "Net PPE",
                        "Operating Lease Right of Use Assets", "ROU Assets",
                        "Goodwill", "Intangible Assets", "Capitalized Software"
                    ])
                    op_lt_liab = sum_values(balance_sheet, date, [
                        "Operating Lease Liabilities", "Asset Retirement Obligations",
                        "Other Long-term Liabilities"
                    ])
                    nolta = op_lt_assets - op_lt_liab
                else:
                    nowc = nolta = pd.NA

                # === Averages & ROIC & ROE ===
                if prev_ic is not None and prev_ic != 0:
                    avg_invested_capital = (invested_capital + prev_ic) / 2
                    avg_net_debt = (prev_net_debt + current_net_debt) / 2
                else:
                    avg_invested_capital = invested_capital
                    avg_net_debt = current_net_debt if current_net_debt != 0 else pd.NA

                avg_gross_debt = (current_gross_debt + prev_gross_debt) / 2\
                    if prev_gross_debt is not None else current_gross_debt
                avg_total_equity = (current_total_equity + prev_total_equity) / 2\
                    if prev_total_equity is not None and prev_total_equity != 0 else current_total_equity

                roic = nopat / avg_invested_capital\
                    if pd.notna(avg_invested_capital) and avg_invested_capital != 0 else pd.NA
                recurring_roic = recurring_nopat / avg_invested_capital\
                    if pd.notna(avg_invested_capital) and avg_invested_capital != 0 else pd.NA
                roe = net_income / avg_total_equity if pd.notna(avg_total_equity) and avg_total_equity != 0 else pd.NA
                recurring_roe = recurring_net_income / avg_total_equity\
                    if pd.notna(avg_total_equity) and avg_total_equity != 0 else pd.NA

                # === AFTER-TAX COST OF DEBT ===
                if pd.notna(avg_gross_debt) and avg_gross_debt > 0 and net_interest > 0:
                    after_tax_cost_of_debt = max((net_interest / avg_gross_debt * (1 - effective_tax_rate)), 0)
                else:
                    after_tax_cost_of_debt = pd.NA

                # === COST OF EQUITY ===
                rf = risk_free_rates.loc[date]
                cost_of_equity = rf + beta * expected_market_return

                # === WACC ===
                market_equity = market_caps.loc[symbol, date]
                market_debt = current_gross_debt
                total_capital = market_equity + market_debt
                if total_capital > 0:
                    w = market_equity / total_capital
                    if pd.notna(after_tax_cost_of_debt):
                        wacc = w * cost_of_equity + (1 - w) * after_tax_cost_of_debt
                    else:
                        wacc = cost_of_equity
                else:
                    wacc = cost_of_equity

                # === EVA and MVA ===
                if ticker.info['industryKey'] in self.BANKING_INDUSTRIES:
                    eva = (roe - cost_of_equity) * avg_total_equity
                else:
                    eva = (roic - wacc) * avg_invested_capital
                # mva = market_debt + market_equity - current_gross_debt - invested_capital
                # mva = market_debt + market_equity - current_gross_debt - current_total_equity
                mva = market_debt + market_equity - invested_capital

                # Currency conversion if required
                currency = ticker.info.get('financialCurrency')
                if currency_conversion_df is not None and currency in currency_conversion_df.columns:
                    convs = currency_conversion_df.loc[date, currency]
                    eva *= convs
                    mva *= convs

                row = {
                    "symbol": symbol,
                    "year": year,
                    "Effective tax rate": effective_tax_rate,
                    "ROIC": roic,
                    "Recurring ROIC": recurring_roic,
                    "ROE": roe,
                    "Recurring ROE": recurring_roe,
                    "Cost of equity": cost_of_equity,
                    "After tax cost of debt": after_tax_cost_of_debt,
                    "WACC": wacc,
                    "EVA": eva,
                    "MVA": mva,
                }

                if include_operating_metrics:
                    row.update({
                        "Sales": sales,
                        "NOPAT": nopat,
                        "Recurring NOPAT": recurring_nopat,
                        "Interest/Avg. net debt": net_interest / avg_net_debt,
                        "NOWC": nowc,
                        "NOLTA": nolta,
                        "Equity": current_total_equity,
                        "Invested capital": invested_capital,
                    })

                rows.append(row)

                prev_total_equity = current_total_equity
                prev_ic = invested_capital
                prev_net_debt = current_net_debt
                prev_gross_debt = current_gross_debt
                prev_effective_tax_rate = effective_tax_rate

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        df = df.set_index(["symbol", "year"])
        df = df.sort_index()
        return df

    @staticmethod
    def get_historical_components(cur_components, file_name, start=None):
        """
        Returns a dictionary whose keys are ticker symbols representing companies that were part of a market
        at any time since 'start' and whose values are lists of pairs, each pair representing the dates of
        inclusion and exclusion from the index during a specific period (the inclusion period includes
        the exclusion date). A start date of 'None' in a pair
        means the ticker was part of the index before 'start'. An end date of 'None' means the ticker is
        still part of the index.

        :param cur_components: list of current ticker symbols in the market.
        :param file_name: str, path to the CSV file with historical changes.
        :param start: an int, float, str, datetime, or date object designating the starting time.
        """
        from datetime import date
        if type(start) is date:
            start = datetime.combine(start, time())
        start = pd.to_datetime(start)
        if pd.isna(start):
            start = pd.to_datetime('1900-01-01')  # Use an early date if start is None

        # Read and filter CSV data
        df = pd.read_csv(file_name, index_col=0)
        df.index = pd.to_datetime(df.index)
        df = df[df.index >= start].sort_index()  # Sort chronologically

        # Collect all tickers involved
        all_tickers = set(cur_components)
        for _, row in df.iterrows():
            if not pd.isnull(row.iloc[0]):
                all_tickers.update(row.iloc[0].split(','))
            if not pd.isnull(row.iloc[1]):
                all_tickers.update(row.iloc[1].split(','))

        # Initialize periods dictionary
        periods = {ticker: [] for ticker in all_tickers}

        # Collect events for each ticker
        events = {ticker: [] for ticker in all_tickers}
        for date, row in df.iterrows():
            if not pd.isnull(row.iloc[0]):  # Process additions
                for ticker in row.iloc[0].split(','):
                    if ticker in all_tickers:
                        events[ticker].append((date, 'add'))
            if not pd.isnull(row.iloc[1]):  # Process removals
                for ticker in row.iloc[1].split(','):
                    if ticker in all_tickers:
                        events[ticker].append((date, 'remove'))

        # Sort events chronologically for each ticker
        for ticker in events:
            events[ticker].sort(key=lambda x: x[0])

        # Build periods for each ticker
        for ticker in all_tickers:
            ticker_events = events[ticker]
            if not ticker_events:  # No events since start
                if ticker in cur_components:
                    periods[ticker].append((start, None))
                continue

            # If first event is 'remove', ticker was in index at start
            if ticker_events[0][1] == 'remove':
                remove_date = ticker_events[0][0]
                periods[ticker].append((start, remove_date - BDay(1)))
                start_idx = 1
            else:
                start_idx = 0

            # Process subsequent events in pairs
            i = start_idx
            while i < len(ticker_events):
                if ticker_events[i][1] == 'add':
                    add_date = ticker_events[i][0]
                    i += 1
                    if i < len(ticker_events) and ticker_events[i][1] == 'remove':
                        remove_date = ticker_events[i][0]
                        periods[ticker].append((add_date, remove_date - BDay(1)))
                        i += 1
                    else:
                        # No subsequent 'remove'
                        if ticker in cur_components:
                            periods[ticker].append((add_date, None))
                        else:
                            raise ValueError(
                                f"Ticker {ticker} has an 'add' without a 'remove' but is not in cur_components")
                else:
                    # Unexpected 'remove' without preceding 'add'
                    i += 1  # Skip to next event

        return periods

    def get_quarterly_stmt_data(self, quarters=5, currency_conversion_df=None, tickers=None):
        """
        Calculates a cumulative value of a subset of quarterly income and cashflow statements' lines for all companies
        making up the market represented by this object.

        :param quarters: Number of trailing quarters to include in the aggregation
        :param currency_conversion_df: for heterogeneous markets made up of stocks priced in different currencies,
                       a DataFrame whose columns are suffixes such as '.L', '.SW', '.CO', etc. and whose
                       rows are the corresponding conversion rates.
        :param tickers: a list of one or more ticker symbols, if None the whole market implied by this object
                        is analyzed
        :returns: Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
        - The first DataFrame contains market-wide cumulative values.
        - The second maps sector keys to their respective cumulative DataFrames.
        """
        if tickers:
            self.validate_tickers_in_market(tickers)
        last_qe = QuarterEnd(0).rollback(self.data.index[-1] - pd.Timedelta(days=1))
        first_qe = QuarterEnd(0).rollback(max(self.data.index[0], last_qe - pd.DateOffset(months=(quarters-1)*3)))

        # Unfortunately 'Operating Income', 'Interest Expense', 'EBITDA', 'EBIT' are too frequently missing
        # => not worthwhile adding them
        # From cashflow statements only taking 'Capital Expenditure' and  'Cash Dividends Paid'
        idx = pd.Index(['Total Revenue', 'Pretax Income', 'Net Income', 'Tax Provision',
                        'Capital Expenditure', 'Purchase Of Business', 'Cash Dividends Paid'])
        idx_istmt = idx[0:4]
        df_factory = lambda: pd.DataFrame(0., index=idx, columns=pd.date_range(first_qe, last_qe, freq='QE')[::-1])
        result = df_factory()
        result_sectors = defaultdict(df_factory)
        for ticker in (tickers or self.ticker_symbols.keys()):
            if ticker in self.additional_share_classes:
                print(f'Ignoring additional share class for {ticker} to avoid double counting')
                continue

            # Only looking at the last period of being part of the market
            (st, ed) = self.ticker_symbols[ticker][-1]
            st = pd.Timestamp(st)

            # The company fell out of the market before the start of the timeframe under analysis
            if ed is not None and pd.Timestamp(ed) < first_qe:
                continue

            # To ensure we are able to compare 'ed' with Timestamps
            if ed is None:
                ed = last_qe
            else:
                ed = pd.Timestamp(ed)

            istmt = self.tickers.tickers[ticker].quarterly_income_stmt
            cfstmt = self.tickers.tickers[ticker].quarterly_cash_flow

            if len(istmt.columns) == 0:
                print(f"Yahoo Finance doesn't have income statement for {ticker} for the following quarters")
                print(result.columns[(result.columns >= st) & (result.columns <= ed)])
                continue

            if len(cfstmt.columns) == 0:
                print(f"Yahoo Finance doesn't have cashflow statement for {ticker} for the following quarters")
                print(result.columns[(result.columns >= st) & (result.columns <= ed)])

            # Currency conversion if required
            currency = self.tickers.tickers[ticker].info.get('financialCurrency')
            if currency_conversion_df is not None and currency in currency_conversion_df.columns:
                convs = currency_conversion_df.loc[istmt.columns, currency]
                istmt *= convs

                if len(cfstmt.columns) != 0:
                    convs = currency_conversion_df.loc[cfstmt.columns, currency]
                    cfstmt *= convs

            # Make sure we align on calendar quarter end for those companies whose financial quarters
            # are not calendar-aligned
            istmt = istmt.rename(QuarterEnd(0).rollforward, axis=1)
            cfstmt = cfstmt.rename(QuarterEnd(0).rollforward, axis=1)

            # Remove duplicate columns due to data quality issues
            istmt = istmt.loc[:, ~istmt.columns.duplicated()]
            cfstmt = cfstmt.loc[:, ~cfstmt.columns.duplicated()]

            if istmt.columns[0] > last_qe and (result.columns[quarters-1] not in istmt.columns
                                               or (istmt.loc[idx_istmt, result.columns[quarters-1]]).isna().all()):
                print(f'Need to provide values for {ticker} for {result.columns[quarters-1]:%Y-%m-%d}')

            if istmt.columns[0] < last_qe <= ed:
                print(f'Need to provide values for {ticker} for {last_qe:%Y-%m-%d}')

            istmt = istmt.loc[:, last_qe:].astype('float64')
            cfstmt = cfstmt.loc[:, last_qe:].astype('float64')

            # Make sure that we trim to the end of the last calendar quarter
            common_quarters = result.columns.intersection(istmt.columns)
            if len(cfstmt.columns) != 0:
                common_quarters = common_quarters.intersection(cfstmt.columns)
            common_idx = istmt.index.intersection(idx)
            common_idx_cf = cfstmt.index.intersection(idx)

            # Adjusting for when the company's stock was part of the market
            common_quarters = common_quarters[(common_quarters >= st) & (common_quarters <= ed)]
            if len(common_quarters) == 0:
                # The stock wasn't part of the market during the timeframe under analysis
                continue

            if len(common_idx) < len(idx_istmt):
                print(f'For {ticker} missing the following income statement lines:')
                print(idx_istmt.difference(common_idx))
            if istmt.loc[common_idx, common_quarters].loc[:, common_quarters[0]].isna().any():
                print(f'Missing {common_quarters[0]:%Y-%m-%d} quarter data for {ticker}'
                      ' for the following income statement lines:')
                print(common_idx[istmt.loc[common_idx, common_quarters].loc[:, common_quarters[0]].isna()])

            sector_key = self.tickers.tickers[ticker].info.get('sectorKey', Metrics.UNIDENTIFIED_SECTOR)
            istmt_values = istmt.loc[common_idx, common_quarters].fillna(0.)
            result.loc[common_idx, common_quarters] += istmt_values
            result_sectors[sector_key].loc[common_idx, common_quarters] += istmt_values
            if len(cfstmt.columns) != 0:
                cfstmt_values = cfstmt.loc[common_idx_cf, common_quarters].fillna(0.)
                result.loc[common_idx_cf, common_quarters] += cfstmt_values
                result_sectors[sector_key].loc[common_idx_cf, common_quarters] += cfstmt_values

        return result, result_sectors

    def get_annual_stmt_data(self, years=5, currency_conversion_df=None, tickers=None, ignore_past_composition=True):
        """
        Calculates a cumulative value of a subset of annual income and cashflow statements' lines for all companies
        making up the market represented by this object.

        :param years: Number of trailing years to include in the aggregation
        :param currency_conversion_df: for heterogeneous markets made up of stocks priced in different currencies,
                       a DataFrame whose columns are suffixes such as '.L', '.SW', '.CO', etc. and whose
                       rows are the corresponding conversion rates.
        :param tickers: a list of one or more ticker symbols, if None the whole market implied by this object
                        is analyzed
        :param ignore_past_composition: a boolean indicating if analysis is based on the current composition of
                                        the market (True)
        :returns: Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
        - The first DataFrame contains market-wide cumulative values.
        - The second maps sector keys to their respective cumulative DataFrames.
        """
        if tickers:
            self.validate_tickers_in_market(tickers)
        last_ye = YearEnd(0).rollback(self.data.index[-1])
        first_ye = YearEnd(0).rollback(max(self.data.index[0], last_ye - pd.DateOffset(years=years-1)))

        # Unfortunately 'Operating Income', 'Interest Expense', 'EBITDA', 'EBIT' are too frequently missing
        # => not worthwhile adding them
        # From cashflow statements only taking 'Capital Expenditure' and  'Cash Dividends Paid'
        idx = pd.Index(['Total Revenue', 'Pretax Income', 'Net Income', 'Tax Provision',
                        'Capital Expenditure', 'Purchase Of Business', 'Cash Dividends Paid'])
        idx_istmt = idx[0:4]
        df_factory = lambda: pd.DataFrame(0., index=idx, columns=pd.date_range(first_ye, last_ye, freq='YE')[::-1])
        result = df_factory()
        result_sectors = defaultdict(df_factory)
        for ticker in (tickers or
                       self.get_current_components() if ignore_past_composition else self.ticker_symbols.keys()):
            if ticker in self.additional_share_classes:
                print(f'Ignoring additional share class for {ticker} to avoid double counting')
                continue

            # Only looking at the last period of being part of the market
            (st, ed) = self.ticker_symbols[ticker][-1]
            st = pd.Timestamp(st)

            # The company fell out of the market before the start of the timeframe under analysis
            if ed is not None and pd.Timestamp(ed) < first_ye:
                continue

            # To ensure we are able to compare 'ed' with Timestamps
            if ed is None:
                ed = last_ye
            else:
                ed = pd.Timestamp(ed)

            istmt = self.tickers.tickers[ticker].income_stmt
            cfstmt = self.tickers.tickers[ticker].cash_flow

            if len(istmt.columns) == 0:
                print(f"Yahoo Finance doesn't have income statement for {ticker} for the following quarters")
                print(result.columns[(result.columns >= st) & (result.columns <= ed)])
                continue

            if len(cfstmt.columns) == 0:
                print(f"Yahoo Finance doesn't have cashflow statement for {ticker} for the following quarters")
                print(result.columns[(result.columns >= st) & (result.columns <= ed)])

            # Currency conversion if required
            currency = self.tickers.tickers[ticker].info.get('financialCurrency')
            if currency_conversion_df is not None and currency in currency_conversion_df.columns:
                convs = currency_conversion_df.loc[istmt.columns, currency]
                istmt *= convs

                if len(cfstmt.columns) != 0:
                    convs = currency_conversion_df.loc[cfstmt.columns, currency]
                    cfstmt *= convs

            # Make sure we align on calendar year-end for those companies whose financial years
            # are not calendar-aligned
            istmt = istmt.rename(QuarterEnd(0).rollback, axis=1)
            cfstmt = cfstmt.rename(QuarterEnd(0).rollback, axis=1)
            istmt = istmt.rename(YearEnd(0).rollforward, axis=1)
            cfstmt = cfstmt.rename(YearEnd(0).rollforward, axis=1)

            # Remove duplicate columns due to data quality issues
            istmt = istmt.loc[:, ~istmt.columns.duplicated()]
            cfstmt = cfstmt.loc[:, ~cfstmt.columns.duplicated()]

            if istmt.columns[0] > last_ye and (result.columns[years-1] not in istmt.columns
                                               or (istmt.loc[idx_istmt, result.columns[years-1]]).isna().all()):
                print(f'Need to provide values for {ticker} for {result.columns[years-1]:%Y-%m-%d}')

            if istmt.columns[0] < last_ye <= ed:
                print(f'Need to provide values for {ticker} for {last_ye:%Y-%m-%d}')

            istmt = istmt.loc[:, last_ye:].astype('float64')
            cfstmt = cfstmt.loc[:, last_ye:].astype('float64')

            # Make sure that we trim to the end of the last calendar year
            common_years = result.columns.intersection(istmt.columns)
            if len(cfstmt.columns) != 0:
                common_years = common_years.intersection(cfstmt.columns)
            common_idx = istmt.index.intersection(idx)
            common_idx_cf = cfstmt.index.intersection(idx)

            # Adjusting for when the company's stock was part of the market
            if not ignore_past_composition:
                common_years = common_years[(common_years >= st) & (common_years <= ed)]
            if len(common_years) == 0:
                # The stock wasn't part of the market during the timeframe under analysis
                continue

            if len(common_idx) < len(idx_istmt):
                print(f'For {ticker} missing the following income statement lines:')
                print(idx_istmt.difference(common_idx))
            if istmt.loc[common_idx, common_years].loc[:, common_years[0]].isna().any():
                print(f'Missing {common_years[0]:%Y-%m-%d} quarter data for {ticker}'
                      ' for the following income statement lines:')
                print(common_idx[istmt.loc[common_idx, common_years].loc[:, common_years[0]].isna()])

            sector_key = self.tickers.tickers[ticker].info.get('sectorKey', Metrics.UNIDENTIFIED_SECTOR)
            istmt_values = istmt.loc[common_idx, common_years].fillna(0.)
            result.loc[common_idx, common_years] += istmt_values
            result_sectors[sector_key].loc[common_idx, common_years] += istmt_values
            if len(cfstmt.columns) != 0:
                cfstmt_values = cfstmt.loc[common_idx_cf, common_years].fillna(0.)
                result.loc[common_idx_cf, common_years] += cfstmt_values
                result_sectors[sector_key].loc[common_idx_cf, common_years] += cfstmt_values

        return result, result_sectors


class USStockMarketMetrics(Metrics):
    def __init__(self, tickers, additional_share_classes=None, stock_index='^GSPC', start=None, hist_shares_outs=None):
        """
        Constructs a Metrics object out of a list of ticker symbols and an optional index ticker

        :param tickers: a dictionary representing all the ticker symbols making up a stock market that this class
                        derives metrics for. Each key represents a ticker symbol, each value the start and end day of
                        the stock represented by the ticker being added or removed. An end value of None implies it's
                        still part of the market, a start value of None designates it becoming part of the market
                        before 'start'
        :param additional_share_classes: a dictionary whose keys are additional share classes of companies
                                         that have multiple share classes and where they all are part of the market,
                                         the values are the first share class (typically class A)
        :param stock_index: an optional ticker symbol of the index that corresponds to the market represented
                            by the 'tickers' parameter
        :param start: (string, int, date, datetime, Timestamp) – Starting date. Parses many kinds of date
                       representations (e.g., ‘JAN-01-2010’, ‘1/1/10’, ‘Jan, 1, 1980’). Defaults to 5 years before
                       current date.
        :param hist_shares_outs: a dictionary representing historical shares outstanding for delisted tickers.
                            Each key represents a ticker symbol. Each value is a panda Series designating shares
                            outstanding on certain days.
        """
        # Unfortunately Yahoo-Finance reports incorrect closing prices for shares before they had a stock split
        # or an implicit stock split when a firm spins off one of its units into an independent entity, e.g. recent
        # IBM and T splits.
        super().__init__(tickers, additional_share_classes, stock_index, start, hist_shares_outs,
                         ['GOOG', 'GOOGL', 'AMZN', 'AAPL', 'NDAQ', 'AIV', 'ANET', 'TECH', 'COO', 'NVDA', 'TSLA', 'CPRT',
                          'CSGP', 'CSX', 'DXCM', 'EW', 'FTNT', 'ISRG', 'MNST', 'NEE', 'PANW', 'SHW', 'WMT', 'GE', 'LH',
                          'ODFL', 'MCHP', 'APH', 'DTE', 'FTV', 'MTCH', 'MKC', 'MRK', 'PFE', 'RJF', 'RTX', 'ROL', 'TT',
                          'SLG', 'FTI', 'NVDA', 'CMG', 'AVGO', 'WRB', 'EXC', 'BWA', 'K', 'IP', 'O', 'PCAR', 'DHR',
                          'BBWI', 'BDX', 'ZBH', 'SRE', 'MMM', 'IBM', 'T', 'CTAS', 'DECK', 'SMCI', 'LRCX', 'J', 'TSCO',
                          'ETR', 'LEN', 'WDC', 'FAST', 'ORLY', 'HON', 'DD', 'NFLX', 'NOW', 'TPL', 'CMCSA', 'AMCR',
                          'BKNG', 'CVNA', 'FDX', 'KLAC',
                          # The following stocks have actually been delisted but Yahoo-Finance doesn't detect it
                          # and delivers a wrong price, I force correct prices this way
                          'AES', 'ANSS', 'AVB', 'CMA', 'EA', 'INFO', 'KVUE', 'LEG', 'OGN', 'QRVO', 'SBNY', 'WBD'])

        # Using Market Yield on U.S. Treasury Securities at 1-Year Constant Maturity, as proxy for riskless rate
        # Handy to get earlier data for more accurate estimates of volatility
        try:
            self.riskless_rate = web.get_data_fred('DGS1', start - pd.DateOffset(years=3), timeout=90)
        except Exception as e:
            try:
                self.riskless_rate = web.get_data_fred('WGS1YR', start - pd.DateOffset(years=3), timeout=90)\
                    .resample('B').ffill()
            except Exception as e2:
                print(f"⚠️  FRED ReadTimeout / network error fetching DGS1/WGS1YR (riskless rate): {e2}\n"
                      f"   Proceeding with self.riskless_rate = None")
                self.riskless_rate = None

        # Convert into pd.Series and percentage points
        if self.riskless_rate is not None:
            self.riskless_rate = self.riskless_rate.dropna().iloc[:,0] / 100.

    @staticmethod
    def get_sp500_components():
        """
        Returns a pair whose first component is a list capturing the current constituent components of
        the S&P 500 Stock Index and whose second component is a dictionary of companies in S&P500 that have multiple
        share classes as part of the index, the keys are additional shares ticker symbols and values
        are the first share class (typically class A). Three corporations in the index have class B or class C shares.
        """
        table = pd.read_html('https://en.wikipedia.org/wiki/List_of_S%26P_500_companies',
                             storage_options=Metrics.WIKIPEDIA_HEADERS)
        
        TICKER_COLUMN = 'Symbol'
        df = table[0] if TICKER_COLUMN in table[0].columns else table[1]
        # Correction for Yahoo-Finance's representation of Class B shares
        sp500_components = [ticker.replace('.', '-') for ticker in df[TICKER_COLUMN].to_list()]
        # additional_share_classes = df.loc[df.loc[:, 'CIK'].duplicated(), 'Symbol'].to_list()
        dict = df.loc[df.loc[:, 'CIK'].duplicated(keep=False), [TICKER_COLUMN, 'CIK']].groupby('CIK')\
                [TICKER_COLUMN].apply(list).to_dict()
        additional_share_classes = {}
        for cik, share_classes in dict.items():
            # The list of share_classes is guaranteed to have more than one value
            main_share_class = share_classes[0]
            for additional_share_class in share_classes[1:]:
                additional_share_classes[additional_share_class] = main_share_class
        # additional_share_classes
        # {'NWS': 'NWSA', 'GOOG': 'GOOGL', 'FOX': 'FOXA'}

        return sp500_components, additional_share_classes

    @staticmethod
    def get_sp500_historical_components(start=None):
        """
        Returns a dictionary whose keys are ticker symbols representing companies that were part of the S&P 500 Index
        at any time since 'start' and whose values are pairs representing the dates of inclusion and exclusion from
        the index. A start date of 'None' means the ticker was part of the index before 'start'. An end date of 'None'
        implies the ticker is still part of the index.

        :param start: an int, float, str, datetime, or date object designating the starting time for calculating the
                      history of the constituent components of the S&P 500 Index.
        """
        return Metrics.get_historical_components(USStockMarketMetrics.get_sp500_components()[0],
                                                 './stock_market/sp500_changes_since_2019.csv', start)

    @staticmethod
    def get_sp500_historical_shares_outstanding():
        """
        Returns a dictionary whose keys are ticker symbols representing companies that were part of the S&P 500 Index
        at any time since of 2020 and whose values are pd.Series objects representing the number of shares outstanding
        on a given reporting date. I obtained the numbers by going through the quarterly and annual reports of the
        respective companies.
        """
        last_bd = BDay(0).rollback
        return {'ABMD': pd.Series([45062665, 44956959, 45047262, 45189883, 45230966, 45295979, 45380233, 45497490,
                                   45516200, 45563937, 45460884, 45091184],
                                  index=pd.DatetimeIndex(['2020-01-30', '2020-05-14', '2020-07-30', '2020-10-22',
                                                          '2021-01-25', '2021-05-14', '2021-07-30', '2021-10-21',
                                                          '2022-01-27', '2022-05-13', '2022-07-29', '2022-10-28'])
                                  .map(last_bd)),
                'AGN': pd.Series([329002015, 329805791],
                                 index=pd.DatetimeIndex(['2020-02-12', '2020-05-01']).map(last_bd)),
                'ALXN': pd.Series([221400872, 220827431, 218845432, 219847960, 221019230],
                                  index=pd.DatetimeIndex(['2020-01-29', '2020-05-04', '2020-10-27', '2021-02-12',
                                                          '2021-04-21']).map(last_bd)),
                'ANSS': pd.Series([85914375, 85595438, 85789237, 85884127, 86751764, 87151573, 87252523, 87252950,
                                   87229991, 86990120, 87068665, 87112235, 87085890, 86661338, 86791073, 86872803,
                                   87017807, 87299981, 87386644, 87449954, 87651781, 87916143],
                                  index=pd.DatetimeIndex(['2020-02-27', '2020-05-06', '2020-08-05', '2020-11-04',
                                                          '2021-02-24', '2021-05-05', '2021-08-04', '2021-11-03',
                                                          '2022-02-23', '2022-05-04', '2022-08-03', '2022-11-02',
                                                          '2023-02-22', '2023-05-03', '2023-08-02', '2023-11-01',
                                                          '2024-02-21', '2024-05-01', '2024-07-31', '2024-11-01',
                                                          '2024-02-14', '2025-04-25']).map(last_bd)),
                'ATVI': pd.Series([769221524, 770485455, 772857185, 777016759, 782306592, 782625319, 784274126,
                                   786158727, 786798320],
                                  index=pd.DatetimeIndex(['2020-02-20', '2020-04-28', '2020-10-22', '2021-04-27',
                                                          '2022-07-25', '2022-10-31', '2023-02-16', '2023-04-28',
                                                          '2023-07-24']).map(last_bd)),
                'BNY': pd.Series([900683008, 885051008, 886136000, 878515008, 875481024, 863174016, 876185024,
                                  825820992, 835950016, 804145024, 807798016, 808280000, 808444992, 789134016,
                                  778782016, 769073024, 759344000, 752870976, 747816000, 737956992, 727078016,
                                  717680000, 715433984, 705241024, 697349000, 686379000, 686379045],
                                  index=pd.DatetimeIndex(['2020-01-01', '2020-03-01', '2020-10-01', '2021-02-01',
                                                          '2021-04-01', '2021-07-01', '2021-09-01', '2021-10-01',
                                                          '2021-11-01', '2022-01-01', '2022-05-01', '2022-10-01',
                                                          '2023-01-01', '2023-04-01', '2023-07-01', '2023-11-01',
                                                          '2024-01-01', '2024-03-01', '2024-04-01', '2024-07-01',
                                                          '2024-10-01', '2025-01-01', '2025-04-01', '2025-07-01',
                                                          '2025-10-01', '2026-04-01', '2026-05-21']).map(last_bd)),
                'BRK-B': pd.Series([1385994959, 1401356454, 1390707370, 1370951744, 1336348609, 1326572128, 1325373100,
                                    1303476707, 1291212661, 1285751332, 1301126370, 1301981370, 1301100243, 1295970861,
                                    1308070268, 1308414093, 1310805008, 1311384883, 1325192508, 1328446516, 1338051639,
                                    1342836639, 1378545639, 1372820139],
                                   index=pd.DatetimeIndex(['2020-02-13', '2020-07-30', '2020-08-23', '2020-10-26',
                                                           '2021-02-16', '2021-04-22', '2021-07-26', '2021-10-27',
                                                           '2022-02-14', '2022-04-20', '2022-07-26', '2022-10-26',
                                                           '2023-02-13', '2023-04-25', '2023-07-26', '2023-10-24',
                                                           '2024-02-12', '2024-04-19', '2024-07-23', '2024-10-21',
                                                           '2025-02-10', '2025-04-21', '2025-07-21', '2025-10-20'])
                                   .map(last_bd)),
                'CERN': pd.Series([311937692, 304348600, 305381551, 306589898, 301317068, 294222760, 294098094],
                                  index=pd.DatetimeIndex(['2020-01-28', '2020-04-23', '2020-07-22', '2020-10-21',
                                                          '2021-04-30', '2021-10-25', '2022-04-26']).map(last_bd)),
                'CMA': pd.Series([144154334, 141346049, 139034717, 139039348, 139087862, 139286040, 139612779,
                                  133923650, 131148664, 131078743, 130760307, 130819770, 130952419, 131352922,
                                  131669861, 131776523, 131872812, 132489667, 132587251],
                                 index=pd.DatetimeIndex(['2019-10-25', '2020-02-07', '2020-04-24', '2020-07-27',
                                                         '2020-10-28', '2021-02-05', '2021-04-26', '2021-07-27',
                                                         '2021-10-27', '2022-02-14', '2022-04-25', '2022-07-26',
                                                         '2022-10-26', '2023-02-10', '2023-04-26', '2023-07-24',
                                                         '2023-10-26', '2024-02-26', '2024-04-24']).map(last_bd)),
                'CTLT': pd.Series([164697598, 170226514, 170341553, 170787238, 171188042, 179104173, 179213237,
                                   179895677, 179963589, 180090483, 180271741,
                                   180641272, 180737675, 180979849, 181511586],
                                  index=pd.DatetimeIndex(['2020-10-29', '2021-01-25', '2021-04-27', '2021-08-23',
                                                          '2021-10-26', '2022-01-25', '2022-04-26', '2022-08-25',
                                                          '2022-10-27', '2023-01-31', '2023-05-31', '2023-11-30',
                                                          '2024-01-31', '2024-04-25', '2024-10-28']).map(last_bd)),
                'CTRA': pd.Series([398575510, 398575510, 398579881, 398579881, 399419748, 399419748, 399664181,
                                   813577639, 813757948, 805805159, 795595177, 788467351, 768258911, 757453231,
                                   755045540, 752191690, 751847432, 744232925, 739274446, 736613020, 764151477,
                                   763260740, 763139972, 761377552, 759272715, 759358254],
                                  index=pd.DatetimeIndex(['2020-02-19', '2020-04-28', '2020-07-29', '2020-10-28',
                                                          '2021-02-22', '2021-04-28', '2021-07-28', '2021-11-01',
                                                          '2022-02-24', '2022-05-02', '2022-08-02', '2022-11-02',
                                                          '2023-02-24', '2023-05-03', '2023-08-04', '2023-11-03',
                                                          '2024-02-21', '2024-05-01', '2024-07-31', '2024-10-29',
                                                          '2025-02-14', '2025-04-30', '2025-07-31', '2025-10-30',
                                                          '2026-02-13', '2026-04-30']).map(last_bd)),
                'CTXS': pd.Series([123450644, 123123572, 124167045, 124230000, 124722872, 126579926, 126885081],
                                  index=pd.DatetimeIndex(['2020-04-28', '2020-10-23', '2021-04-29', '2021-06-30',
                                                          '2021-11-01', '2022-04-27', '2022-07-18']).map(last_bd)),
                'CXO': pd.Series([201028695, 196706121, 196701580, 196707339, 196304640],
                                 index=pd.DatetimeIndex(['2019-10-28', '2020-02-14', '2020-04-27',
                                                         '2020-07-26', '2020-10-23']).map(last_bd)),
                'DAY': pd.Series([151331281, 152049674, 152644831, 153057180, 153594867, 154106560, 155030843,
                                  155612552, 156127011, 159600000, 157900000, 158100000, 157700000, 158921563,
                                  159881069, 159692530, 160034963],
                                 index=pd.DatetimeIndex(['2021-10-27', '2022-02-18', '2022-04-27', '2022-07-28',
                                                         '2022-10-27', '2023-02-20', '2023-04-15', '2023-07-26',
                                                         '2023-11-02', '2024-02-23', '2024-04-24', '2024-07-24',
                                                         '2024-10-23', '2025-02-21', '2025-04-30', '2025-07-30',
                                                         '2025-10-22']).map(last_bd)),
                'DFS': pd.Series([313468253, 308337638, 306300776, 306421150, 306496332, 306691722, 304887527,
                                  299468440, 293075754, 284903687, 280965096, 273171312, 273225765, 261934442,
                                  253946033, 249947996, 250057955, 250555294, 250599037, 251071540, 251226920,
                                  251605294, 251653378],
                                 index=pd.DatetimeIndex(['2019-10-25', '2020-02-21', '2020-02-24', '2020-07-22',
                                                         '2020-10-21', '2021-02-12', '2021-04-28', '2021-07-23',
                                                         '2021-10-22', '2022-02-18', '2022-04-22', '2022-07-22',
                                                         '2022-10-21', '2023-02-17', '2023-04-20', '2023-07-21',
                                                         '2023-10-20', '2024-02-16', '2024-04-26', '2024-07-26',
                                                         '2024-12-13', '2025-02-28', '2025-04-25']).map(last_bd)),
                'DISCA': pd.Series([158566403, 160019717, 160205701, 160318208, 162490752, 169207249, 169580151],
                                   index=pd.DatetimeIndex(['2020-02-13', '2020-04-22', '2020-07-24', '2020-10-26',
                                                           '2021-02-08', '2021-10-22', '2022-02-10']).map(last_bd)),
                'DISCK': pd.Series([355843540, 340161506, 340170764, 324172931, 318331065, 330146263, 330153753],
                                   index=pd.DatetimeIndex(['2020-02-13', '2020-04-22', '2020-07-24', '2020-10-26',
                                                           '2021-02-08', '2021-10-22', '2022-02-10']).map(last_bd)),
                'DISH': pd.Series([284612148, 285722326, 286869973, 287530751, 287734942, 288909818, 289454037,
                                   290357069, 290571195, 291559614, 291869693, 292270989, 292716859, 294172528],
                                  index=pd.DatetimeIndex(['2020-02-10', '2020-04-27', '2020-07-31', '2020-10-22',
                                                          '2021-02-10', '2021-04-19', '2021-07-26', '2021-10-25',
                                                          '2022-02-14', '2022-04-25', '2021-07-22', '2022-10-24',
                                                          '2023-02-14', '2023-04-25']).map(last_bd)),
                'DRE': pd.Series([368382161, 370561785, 371951171, 374985270, 378340411, 380850300, 382767539,
                                  384455127, 384992716],
                                 index=pd.DatetimeIndex(['2020-04-29', '2020-07-29', '2020-10-27', '2021-04-28',
                                                         '2021-07-28', '2021-10-27', '2022-02-16', '2022-04-27',
                                                         '2022-08-04']).map(last_bd)),
                'EL': pd.Series([222319332, 224763197, 225569212, 226538215, 229736467, 231894845, 233045213],
                                index=pd.DatetimeIndex(['2020-01-30', '2020-04-24', '2020-08-20', '2020-10-26',
                                                        '2021-01-29', '2021-04-26', '2021-08-20']).map(last_bd)),
                'ETFC': pd.Series([221750841, 221046419, 221096380],
                                  index=pd.DatetimeIndex(['2020-02-14', '2020-04-30', '2020-08-03']).map(last_bd)),
                'FLIR': pd.Series([134455332, 130842358, 131121965, 131144505, 131238445, 131932461],
                                  index=pd.DatetimeIndex(['2020-02-25', '2020-05-01', '2020-07-31', '2020-10-23',
                                                          '2021-02-19', '2021-04-30']).map(last_bd)),
                'GOOG': pd.Series([340979832, 336162278, 333631113, 329867212, 327556472, 323580001, 320168491,
                                   317737778, 315639479, 313376417, 311278353, 6163000000, 6086000000, 5968000000,
                                   5801000000, 5725000000, 5671000000, 5617000000, 5585000000, 5534000000, 5497000000],
                                  index=pd.DatetimeIndex(['2020-01-27', '2020-04-21', '2020-07-23', '2020-10-22',
                                                          '2021-01-26', '2021-04-20', '2021-07-20', '2021-10-19',
                                                          '2022-01-25', '2022-04-19', '2022-07-15', '2022-07-22',
                                                          '2022-10-18', '2023-01-26', '2023-07-18', '2023-10-17',
                                                          '2024-01-23', '2024-04-18', '2024-07-16', '2024-10-22',
                                                          '2025-01-28']).map(last_bd)),
                'GOOGL': pd.Series([299895185, 300050444, 300471156, 300643829, 300737081, 300746844, 301084627,
                                    300809676, 300754904, 300763622, 300446626, 5996000000, 5973000000, 5956000000,
                                    5933000000, 5918000000, 5893000000, 5874000000, 5859000000, 5843000000, 5833000000],
                                   index=pd.DatetimeIndex(['2020-01-27', '2020-04-21', '2020-07-23', '2020-10-22',
                                                           '2021-01-26', '2021-04-20', '2021-07-20', '2021-10-19',
                                                           '2022-01-25', '2022-04-19', '2022-07-15', '2022-07-22',
                                                           '2022-10-18', '2023-01-26', '2023-07-18', '2023-10-17',
                                                           '2024-01-23', '2024-04-18', '2024-07-16', '2024-10-22',
                                                           '2025-01-28']).map(last_bd)),
                'HBI': pd.Series([362455755, 348035310, 348160775, 348324092, 348804893, 349115441, 349151708,
                                  349204513],
                                 index=pd.DatetimeIndex(['2020-01-31', '2020-04-24', '2020-07-24', '2020-10-30',
                                                         '2021-01-29', '2021-05-07', '2021-07-30', '2021-10-29'])
                                 .map(last_bd)),
                'HES': pd.Series([305214587, 307158340, 307144424, 307077424, 306986553, 308436780, 309672952,
                                  309726894, 309745523, 311262547, 309614906, 308308466, 306180424, 307051889,
                                  307061031, 307151680, 307152064, 308111879, 308114909, 308118241, 308291660,
                                  309271043],
                                 index=pd.DatetimeIndex(['2020-02-20', '2020-05-07', '2020-08-06', '2020-11-05',
                                                         '2021-03-01', '2021-05-06', '2021-08-05', '2021-11-04',
                                                         '2022-03-01', '2022-05-05', '2022-08-04', '2022-11-03',
                                                         '2023-02-24', '2023-05-04', '2023-08-03', '2023-11-02',
                                                         '2024-02-26', '2024-05-07', '2024-08-08', '2024-11-06',
                                                         '2025-02-27', '2025-05-08']).map(last_bd)),
                'HOLX': pd.Series([263302012, 258205678, 258985242, 257009683, 257661792, 256233027, 253487389,
                                  251420529, 249984116, 249380946, 249653133, 245833759, 246554026, 246118192,
                                  244942081, 240002802, 234731521, 233376948, 232271906, 226941217, 224389612,
                                  222845246, 222419282, 222905228, 223244905],
                                 index=pd.DatetimeIndex(['2020-01-23', '2020-04-23', '2020-07-23', '2020-11-12',
                                                         '2021-01-21', '2021-04-22', '2021-07-22', '2021-11-11',
                                                         '2022-01-27', '2022-04-21', '2022-07-21', '2022-11-10',
                                                         '2023-01-26', '2023-04-25', '2023-07-25', '2023-11-14',
                                                         '2024-01-25', '2024-04-25', '2024-07-25', '2024-11-21',
                                                         '2025-01-31', '2025-04-25', '2025-07-25', '2025-11-13',
                                                         '2026-01-23']).map(last_bd)),
                'IBKR': pd.Series([445246976, 445363717, 445439458, 445484364],
                                  index=pd.DatetimeIndex(['2025-08-06', '2025-10-31', '2026-02-23', '2026-05-05'])
                                  .map(last_bd)),
                'INFO': pd.Series([392948672, 398916408, 396809671, 398358566, 398612292, 398841378, 399080370],
                                  index=pd.DatetimeIndex(['2019-12-31', '2020-02-29', '2020-05-31', '2020-08-31',
                                                          '2021-05-31', '2021-08-31', '2021-12-31']).map(last_bd)),
                'IPG': pd.Series([387824443, 389613926, 389922896, 390034693, 390677929, 393375648, 393620225,
                                  393755260, 393959960, 393664189, 391028246, 388524718, 385107739, 386032784,
                                  384934698, 383004131, 378725237, 377423506, 375590566, 372508618, 372649160,
                                  369734706, 366266390, 363328974],
                                  index=pd.DatetimeIndex(['2020-02-13', '2020-04-15', '2020-06-15', '2020-10-15',
                                                          '2021-02-11', '2021-04-15', '2021-06-15', '2021-10-15',
                                                          '2022-02-15', '2022-04-18', '2022-07-18', '2022-10-18',
                                                          '2023-02-15', '2023-04-18', '2023-07-18', '2023-10-18',
                                                          '2024-02-15', '2024-04-18', '2024-07-18', '2024-10-18',
                                                          '2025-02-14', '2025-04-17', '2025-07-18', '2025-10-31'])
                                 .map(last_bd)),
                'JNPR': pd.Series([334400000, 333200000, 333000000, 332800000, 332500000, 332300000, 332100000,
                                   331900000, 331700000, 331500000, 331300000, 331100000, 330900000, 330700000,
                                   330500000, 330300000,330100000, 329900000, 329700000, 329500000],
                                  index=pd.DatetimeIndex(['2020-02-14', '2020-04-30', '2020-07-31', '2020-10-30',
                                                          '2021-02-05', '2021-04-23', '2021-07-23', '2021-10-22',
                                                          '2022-02-04', '2022-04-22', '2022-07-22', '2022-10-21',
                                                          '2023-02-03', '2023-04-21', '2023-07-21', '2023-10-20',
                                                          '2024-02-02', '2024-04-19', '2024-07-19',
                                                          '2024-10-18']).map(last_bd)),
                'JWN': pd.Series([156346167, 157032858],
                                 index=pd.DatetimeIndex(['2020-03-11', '2020-05-30']).map(last_bd)),
                'K': pd.Series([342054365, 342670027, 342919265, 343712976, 343950311, 340496336, 340878954, 341122803,
                                341674873, 337872583, 340113095, 341281145, 341830292, 342758421, 342346679, 342519743,
                                340678265, 341883645, 342287795, 344697894, 345215923, 346939074, 347669200, 347932629],
                                 index=pd.DatetimeIndex(['2020-01-25', '2020-03-28', '2020-06-27', '2020-09-26',
                                                         '2021-01-30', '2021-04-03', '2021-07-03', '2021-10-02',
                                                         '2022-01-29', '2022-04-02', '2022-07-02', '2022-10-01',
                                                         '2023-01-28', '2023-04-01', '2023-07-01', '2023-10-28',
                                                         '2024-01-27', '2024-04-27', '2024-06-29', '2024-09-28',
                                                         '2025-01-25', '2025-03-29', '2025-06-28', '2025-09-27'])
                                 .map(last_bd)),
                'KSU': pd.Series([90964664, 90980440],
                                 index=pd.DatetimeIndex(['2021-07-09', '2021-10-12']).map(last_bd)),
                'MRO': pd.Series([795849999, 790312454, 789439221, 789391520, 789075988, 788153032, 788398843,
                                  778536897, 730765163, 707690859, 677583502, 635067840, 629654204, 617604314,
                                  605687177, 585247358, 577197369, 564035502, 559383423, 559410316],
                                  index=pd.DatetimeIndex(['2020-02-14', '2020-04-30', '2020-07-31', '2020-10-31',
                                                          '2021-02-12', '2021-04-30', '2021-07-31', '2021-10-29',
                                                          '2022-02-11', '2022-04-29', '2022-07-29', '2022-10-31',
                                                          '2023-02-10', '2023-04-28', '2023-07-31', '2023-10-31',
                                                          '2024-02-16', '2024-04-30', '2024-07-31', '2024-10-31'])
                                 .map(last_bd)),
                'MXIM': pd.Series([266625382, 266695209, 267301195, 268363654, 268566248],
                                  index=pd.DatetimeIndex(['2020-04-17', '2020-08-10', '2020-10-15',
                                                          '2021-04-16', '2021-08-10']).map(last_bd)),
                'NBL': pd.Series([479698676, 479768764],
                                 index=pd.DatetimeIndex(['2020-03-31', '2020-06-30']).map(last_bd)),
                'NLSN': pd.Series([356475591, 358497131, 359941875],
                                  index=pd.DatetimeIndex(['2020-03-31', '2021-03-31', '2022-09-30']).map(last_bd)),
                'PBCT': pd.Series([433739103, 424657609, 424777066, 428020009],
                                  index=pd.DatetimeIndex(['2020-02-14', '2020-04-30', '2020-07-31',
                                                          '2021-10-31']).map(last_bd)),
                'PXD': pd.Series([165714771, 164863215, 164276170, 164406947, 216580280, 243952401, 243959045,
                                  244133701, 242884015, 241958985, 238666954, 237598733, 235004153, 233735537,
                                  233141153, 233308884, 233623121, 233675158],
                                 index=pd.DatetimeIndex(['2020-02-18', '2020-05-07', '2020-08-04', '2020-11-04',
                                                         '2021-02-22', '2021-05-06', '2021-08-04', '2021-11-03',
                                                         '2022-02-18', '2022-05-04', '2022-07-29', '2022-10-27',
                                                         '2023-02-21', '2023-04-25', '2023-07-31', '2023-11-01',
                                                         '2024-02-20', '2024-05-01']).map(last_bd)),
                'RTN': pd.Series([278479000, 278441000],
                                 index=pd.DatetimeIndex(['2019-10-21', '2020-02-10']).map(last_bd)),
                'SBNY': pd.Series([60632000, 63065000, 62929000, 62927000, 62929000, 62250000],
                                  index=pd.DatetimeIndex(['2021-11-15', '2022-02-15', '2022-05-15', '2022-08-15',
                                                          '2022-11-15', '2023-01-31']).map(last_bd)),
                'SEE': pd.Series([154670740, 155662645, 155676478, 155153238, 154919232, 151989913, 149892825,
                                  148156720, 148158143, 146084428, 145227126, 144657522, 143961618, 144386418,
                                  144410149],
                                  index=pd.DatetimeIndex(['2020-02-21', '2020-04-30', '2020-07-31', '2020-10-23',
                                                          '2021-02-16', '2021-04-30', '2021-07-31', '2021-10-31',
                                                          '2022-02-15', '2022-04-29', '2022-07-29', '2022-10-28',
                                                          '2023-02-15', '2023-04-28', '2023-07-31']).map(last_bd)),
                'SIVB': pd.Series([51513227, 51796902, 54315140, 56436504, 58687392, 58802627, 58851167, 59082305,
                                   59104124, 59200925],
                                  index=pd.DatetimeIndex(['2020-04-30', '2020-10-31', '2021-04-30', '2021-07-31',
                                                          '2021-10-31', '2022-01-31', '2022-04-30', '2022-07-31',
                                                          '2022-10-31', '2023-01-31']).map(last_bd)),
                'TECH': pd.Series([39079539, 39295289, 39212033, 39222639, 158150379, 158216258, 158891800,
                                   155549587, 155812701, 156453292, 156568751, 156818238, 157090727],
                                  index=pd.DatetimeIndex(['2021-08-20', '2021-11-01', '2022-08-19', '2022-09-02',
                                                          '2023-11-07', '2024-06-30', '2024-10-31', '2025-08-18',
                                                          '2025-10-30', '2026-01-29', '2026-04-29', '2026-08-17',
                                                          '2026-11-02']).map(last_bd)),
                'TIF': pd.Series([121346674, 121368585, 121411166],
                                 index=pd.DatetimeIndex(['2020-04-30', '2020-07-31', '2020-10-31']).map(last_bd)),
                'TWTR': pd.Series([782287089, 784629121, 790948853, 795349591, 798152488, 798126631, 799609869,
                                   800641166, 764180688, 765246152],
                                  index=pd.DatetimeIndex(['2020-02-06', '2020-04-30', '2020-07-23', '2020-10-29',
                                                          '2021-02-09', '2021-04-23', '2021-10-22',
                                                          '2022-02-10', '2022-04-22', '2022-07-22']).map(last_bd)),
                'V': pd.Series([1706024403, 1687112437, 1686007156, 1692383762, 1696113603, 1691806129, 1687643027,
                                1669730762, 1658423632, 1645719350, 1635014650, 1628169181, 1624954064, 1618223392,
                                1606787603, 1580679900, 1581590212, 1574151974, 1670444965],
                               index=pd.DatetimeIndex(['2020-01-24', '2020-04-30', '2020-07-24', '2020-11-13',
                                                       '2021-01-22', '2021-04-23', '2021-07-23', '2021-11-10',
                                                       '2022-01-29', '2022-04-20', '2022-07-20', '2022-11-09',
                                                       '2023-01-18', '2023-04-19', '2023-07-19', '2023-11-08',
                                                       '2024-01-17', '2024-04-17', '2023-07-17']).map(last_bd)),
                'VAR': pd.Series([90814945, 90941138, 91355469, 91838813],
                                 index=pd.DatetimeIndex(['2020-05-01', '2020-07-31', '2020-11-13',
                                                         '2021-01-29']).map(last_bd)),
                'VMRK': pd.Series([371978449, 372125616, 372125616, 372253249, 372663215, 374005379, 374005379,
                                   375016222, 375917242, 376041849, 376118260, 377918920, 378602684, 378904669,
                                   379032411, 379724934, 379553591, 378971999, 379135883, 379429476, 379705225,
                                   379943670, 381898057, 377547108, 374671735, 374944409],
                                  index=pd.DatetimeIndex(['2020-02-14', '2020-04-30', '2020-07-28', '2020-10-27',
                                                          '2021-02-12', '2021-04-26', '2021-07-23', '2021-10-22',
                                                          '2022-02-11', '2022-04-22', '2022-07-22', '2022-10-21',
                                                          '2023-02-10', '2023-04-21', '2023-07-26', '2023-10-26',
                                                          '2024-02-08', '2024-04-25', '2024-07-25', '2024-10-28',
                                                          '2025-02-06', '2025-04-24', '2025-07-31', '2026-02-06',
                                                          '2026-04-24', '2026-07-24']).map(last_bd)),
                'WBA': pd.Series([880397199, 870178709, 866500000, 863901817, 864200000, 864882399, 865100000,
                                  863272027, 863773464, 864256651, 864500000, 862503554, 862600000, 863261413,
                                  862166970, 862500000, 863275037, 863700000, 864153468, 864737898, 865560675],
                                 index=pd.DatetimeIndex(['2020-04-02', '2020-07-09', '2020-10-15', '2021-01-07',
                                                         '2021-03-31', '2021-07-01', '2021-10-14', '2022-01-06',
                                                         '2022-03-31', '2022-06-30', '2022-10-13', '2023-01-05',
                                                         '2023-03-28', '2023-05-31', '2024-01-04', '2024-03-28',
                                                         '2024-06-27', '2024-10-15', '2025-01-03', '2025-04-01',
                                                         '2025-06-19']).map(last_bd)),
                'WCG': pd.Series([50312077, 50327612],
                                 index=pd.DatetimeIndex(['2019-07-26', '2019-10-28']).map(last_bd)),
                'WRK': pd.Series([258456273, 259255002, 259636357, 262653756, 263516869, 266116343, 267006103,
                                  265001543, 263214392, 254851968, 254298051, 254463987, 254651783, 256130237,
                                  256279376, 256469100, 256966731, 258148056],
                                 index=pd.DatetimeIndex(['2020-01-17', '2020-04-24', '2020-07-24', '2020-11-06',
                                                         '2021-01-22', '2021-04-23', '2021-07-23', '2021-11-05',
                                                         '2022-01-21', '2022-05-03', '2022-07-22', '2022-11-04',
                                                         '2023-01-20', '2023-04-21', '2023-07-21', '2023-11-03',
                                                         '2024-01-19', '2024-04-19']).map(last_bd)),
                'XEC': pd.Series([101810140, 102135577],
                                 index=pd.DatetimeIndex(['2019-10-31', '2020-01-31']).map(last_bd)),
                'XLNX': pd.Series([248836561, 243846000, 244314000, 245059000, 245277000, 245840000, 247468170,
                                   247880415, 248382008],
                                  index=pd.DatetimeIndex(['2020-01-10', '2020-04-24', '2020-07-10', '2020-10-09',
                                                          '2021-01-15', '2021-04-30', '2021-07-16', '2021-10-15',
                                                          '2022-01-14']).map(last_bd))}

    def get_industry_keys(self):
        return super().get_industry_keys() | \
            {'ABMD': 'medical-devices', 'AGN': 'drug-manufacturers-general', 'ALXN': 'drug-manufacturers-general',
             'ANSS': 'software-application', 'ATVI': 'electronic-gaming-multimedia',
             'CERN': 'health-information-services', 'CMA': 'banks-regional', 'CTLT': 'diagnostics-research',
             'CTRA': 'oil-gas-e-p', 'CTXS': 'software-application', 'CXO': 'oil-gas-e-p', 'DAY': 'software-application',
             'DFS': 'credit-services', 'DISCK': 'entertainment', 'DISH': 'entertainment', 'DRE': 'reit-industrial',
             'ETFC': 'capital-markets', 'FISV': 'information-technology-services',
             'FLIR': 'scientific-technical-instruments', 'HBI': 'luxury-goods', 'HES': 'oil-gas-e-p',
             'HOLX': 'medical-devices', 'INFO': 'financial-data-stock-exchanges', 'IPG': 'advertising-agencies',
             'JNPR': 'communication-equipment', 'JWN': 'department-stores', 'K': 'packaged-foods', 'KSU': 'railroads',
             'MRO': 'oil-gas-e-p', 'MXIM': 'semiconductors', 'NBL': 'oil-gas-e-p', 'NLSN': 'engineering-construction',
             'PBCT': 'banks-regional', 'PXD': 'oil-gas-e-p', 'RTN': 'aerospace-defense', 'SBNY': 'banks-regional',
             'SEE': 'packaging-containers',
             'SIVB': 'banks-regional', 'TECH': 'biotechnology', 'TIF': 'luxury-goods',
             'TWTR': 'internet-content-information',
             'VAR': 'medical-instruments-supplies', 'WBA': 'pharmaceutical-retailers',
             'WCG': 'healthcare-plans',
             'WRK': 'packaging-containers', 'XEC': 'oil-gas-e-p', 'XLNX': 'semiconductors'
             }


class EuropeBanksStockMarketMetrics(Metrics):
    def __init__(self, tickers, additional_share_classes=None, stock_index=None, start=None, hist_shares_outs=None,
                 currency_conversion_df=None):
        """
        Constructs a Metrics object out of a list of ticker symbols and an optional index ticker

        :param tickers: a dictionary representing all the ticker symbols making up a stock market that this class
                        derives metrics for. Each key represents a ticker symbol, each value the start and end day of
                        the stock represented by the ticker being added or removed. An end value of None implies it's
                        still part of the market, a start value of None designates it becoming part of the market
                        before 'start'
        :param additional_share_classes: a dictionary whose keys are additional share classes of companies
                                         that have multiple share classes and where they all are part of the market,
                                         the values are the first share class (typically class A)
        :param stock_index: an optional ticker symbol of the index that corresponds to the market represented
                            by the 'tickers' parameter
        :param start: (string, int, date, datetime, Timestamp) – Starting date. Parses many kinds of date
                       representations (e.g., ‘JAN-01-2010’, ‘1/1/10’, ‘Jan, 1, 1980’). Defaults to 5 years before
                       current date.
        :param hist_shares_outs: a dictionary representing historical shares outstanding for delisted tickers.
                            Each key represents a ticker symbol. Each value is a panda Series designating shares
                            outstanding on certain days.
        :param currency_conversion_df: for heterogeneous markets made up of stocks priced in different currencies,
                               a DataFrame whose columns are suffixes such as '.L', '.SW', '.CO', etc. and whose
                               rows are the corresponding conversion rates.
        """
        # Unfortunately Yahoo-Finance reports incorrect closing prices for shares before they had a stock split
        super().__init__(tickers, additional_share_classes, stock_index, start, hist_shares_outs,
                         None, currency_conversion_df)

        import eurostat
        # Using 1-Year spot rate of Eurozone AAA-rated government bonds as proxy for riskless rate
        euro_curves = eurostat.get_data_df('irt_euryld_d', filter_pars={
            'startPeriod': (start - pd.DateOffset(months=1)).date(), 'freq': 'D',
            'yld_curv': 'SPOT_RT',
            'maturity': 'Y1',
            'bonds': 'CGB_EA_AAA', 'geo': 'EA'})
        euro_curves = euro_curves.drop(euro_curves.columns[:2].append(euro_curves.columns[3:5]), axis=1)
        euro_curves = euro_curves.set_index(euro_curves.columns[0]).T / 100.
        euro_curves = euro_curves.set_axis(pd.DatetimeIndex(euro_curves.index))

        # Convert from continuous to annual compounding
        self.riskless_rate = np.exp(euro_curves.Y1.astype('float64')) - 1.

    @staticmethod
    def get_stoxx_europe_banks_components():
        """
        Returns a list of ticker symbols of Stoxx Europe 600 Banks Index.
        Based on rebalancing at YE 2026, 62 banks
        """
        return ['INGA.AS', 'ABN.AS', 'DBK.DE', 'CBK.DE', 'BNP.PA', 'ACA.PA', 'GLE.PA', 'KBC.BR', 'KBCA.BR',
                'BIRG.IR', 'A5G.IR',
                'BBVA.MC', 'BKT.MC', 'CABK.MC', 'SAB.MC', 'SAN.MC', 'UNI.MC', 'EBS.VI', 'BG.VI', 'RBI.VI', 'NDA-FI.HE',
                'ISP.MI', 'UCG.MI', 'FBK.MI', 'BAMI.MI', 'BPE.MI', 'BMPS.MI', 'BGN.MI', 'BCP.LS',
                'ETE.AT', 'EUROB.AT', 'TPEIR.AT', 'ALPHA.AT',
                'HSBA.L', 'BARC.L', 'LLOY.L', 'NWG.L', 'INVP.L', 'STAN.L', 'BGEO.L', 'TBCG.L',
                'BCVN.SW', 'CMBN.SW', 'VONN.SW', 'VATN.SW',
                'SEB-A.ST', 'SWED-A.ST', 'SHB-A.ST', 'AZA.ST',
                'DANSKE.CO', 'ALSYDB.CO', 'JYSK.CO', 'RILBA.CO',
                'DNB.OL', 'SB1NO.OL', 'SBNOR.OL',
                'PEO.WA', 'PKO.WA', 'EBP.WA', 'MBK.WA', 'ING.WA', 'MIL.WA']


class NLStockMarketMetrics(EuropeBanksStockMarketMetrics):
    def __init__(self, tickers, additional_share_classes=None, stock_index='^AEX', start=None, hist_shares_outs=None,
                 currency_conversion_df=None):
        super().__init__(tickers, additional_share_classes, stock_index, start, hist_shares_outs,
                         currency_conversion_df)

    @staticmethod
    def get_aex_components():
        # URL of the AEX index Wikipedia page
        url = 'https://en.wikipedia.org/wiki/AEX_index'
        try:
            # Fetch all tables from the Wikipedia page
            tables = pd.read_html(url, storage_options=Metrics.WIKIPEDIA_HEADERS)
            #print(f"Found {len(tables)} tables on the page")
        except Exception as e:
            #print(f"Error fetching tables: {e}")
            return None

            # Keywords to identify the correct table
        keywords = ['company', 'sector', 'ticker', 'weight']

        # Iterate through each table
        for i, df in enumerate(tables):
            # Check if all column names are strings
            if not all(isinstance(col, str) for col in df.columns):
                #print(f"Skipping table {i} due to non-string columns: {df.columns.tolist()}")
                continue

            # Look for columns matching our keywords (case-insensitive)
            # print(f"Table {i} columns: {df.columns.tolist()}")
            matching_cols = [col for col in df.columns if any(keyword in col.lower() for keyword in keywords)]

            # If at least 3 columns match, assume this is the composition table
            if len(matching_cols) >= 3:
                # Since Wikipedia doesn't yet reflect the extension of the index to 30 components, adjusting manually
                ret = [component for component in df.loc[:, 'Ticker']]
                ret.remove('RAND.AS')
                return  ret + ['CVC.AS', 'WDP.BR', 'MICC.AS', 'SBMO.AS', 'AALB.AS']

        return None

    @staticmethod
    def get_aex_historical_components(start=None):
        return Metrics.get_historical_components(NLStockMarketMetrics.get_aex_components(),
            './stock_market/aex_changes_since_2021.csv', start)

    @staticmethod
    def get_aex_historical_shares_outstanding():
        """
        Returns a dictionary whose keys are ticker symbols representing companies that were part of the AEX Index
        at any time since of 2021 and whose values are pd.Series objects representing the number of shares outstanding
        on a given reporting date. I populated the missing days by doing a forward fill followed by a backward fill.
        """
        last_bd = BDay(0).rollback
        return {'JDEP.AS': pd.Series([484637351, 484637351, 484950100, 485020731, 485020731, 485464923],
                                     index=pd.DatetimeIndex(['2025-09-26', '2025-10-31', '2025-11-17', '2025-12-19',
                                                             '2026-02-28', '2026-04-07']).map(last_bd)),
                'TKWY.AS': pd.Series([150056000, 148808992, 211620992, 221134000, 212620992, 214966000, 214966000,
                                      213476000, 15966000, 219966000, 219966000, 228942000, 214407008, 206252000,
                                      205955008, 205955008, 210923008, 197694000, 198302000, 199916234],
                                     index=pd.DatetimeIndex([
                                         '2020-12-31', '2021-03-31', '2021-06-30', '2021-09-30',
                                         '2021-12-31', '2022-03-31', '2022-06-30', '2022-09-30',
                                         '2022-12-30', '2023-03-31', '2023-06-30', '2023-09-29',
                                         '2023-12-29', '2024-03-28', '2024-06-28', '2024-09-30',
                                         '2024-12-31', '2025-03-31', '2025-06-30', '2025-09-30']).map(last_bd))}

    def get_industry_keys(self):
        return super().get_industry_keys() | \
            {'JDEP.AS': 'packaged-foods', 'TKWY.AS': 'internet-retail'}
