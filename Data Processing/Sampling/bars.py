from collections import deque
import pandas as pd
import numpy as np
from data_processing.misc import BaseBars

from scipy.stats import entropy, differential_entropy


try:
    import iisignature
except ImportError:
    iisignature = None

class TimeBars(BaseBars):
    def __init__(self, units, res, batch_size=int(2e7)):
        super().__init__(None, batch_size)
        # Determine seconds per bar based on resolution ('D', 'H', 'MIN', 'S')
        secs = {'D': 86400, 'H': 3600, 'MIN': 60, 'S': 1}[res]
        self.threshold = units * secs  # Total seconds for the bar
        self.next_ts = None  # Timestamp for the next bar close

    def _check_bar(self, t, p, bars):
        # Convert current trade timestamp to seconds
        ts = int(pd.to_datetime(t).timestamp())
        if self.next_ts is None:
            # Initialize the first bar's closing timestamp
            # It aligns to the next multiple of the threshold
            self.next_ts = ((ts // self.threshold) + 1) * self.threshold

        if ts >= self.next_ts:
            # Current trade's time is at or past the bar's closing time
            bars.append([
                pd.to_datetime(self.next_ts, unit='s'),  # Bar closing time
                self.stats['cum_ticks'], self.open, self.high,
                self.low, self.close, self.stats['cum_vol'],
                self.stats['cum_buy_vol'], self.stats['cum_ticks'],  # Redundant ticks?
                self.stats['cum_dollar']
            ])
            self.reset()  # Reset accumulated stats for the new bar
            # Set the next closing time
            self.next_ts += self.threshold

class DollarBars(BaseBars):
    def __init__(self, dollar_threshold, batch_size=int(2e7)):
        super().__init__('cum_dollar', batch_size) # metric is 'cum_dollar'
        self.threshold = dollar_threshold # Target dollar value per bar

    def _check_bar(self, t, p, bars):
        limit = self.threshold.loc[t] if hasattr(self.threshold, 'loc') else self.threshold
        # self.stats['cum_dollar'] is incremented in BaseBars.run()
        if self.stats['cum_dollar'] >= limit:
            bars.append([
                pd.to_datetime(t), # Timestamp of the trade that completed the bar
                self.stats['cum_ticks'],
                self.open, self.high, self.low, self.close,
                self.stats['cum_vol'],
                self.stats['cum_buy_vol'],
                self.stats['cum_ticks'],
                self.stats['cum_dollar'] # Actual dollar value in bar
            ])
            self.reset()


class VWAPBars(BaseBars):
    def __init__(self, volume_threshold, batch_size=int(2e7)):
        super().__init__(None, batch_size) # Metric for closing is volume based
        self.volume_threshold = volume_threshold

    def _check_bar(self, t, p, bars):
        if self.stats['cum_vol'] >= self.volume_threshold:
            # Calculate VWAP for the bar
            vwap = self.stats['cum_dollar'] / self.stats['cum_vol'] if self.stats['cum_vol'] > 0 else p
            bars.append([
                pd.to_datetime(t),
                self.stats['cum_ticks'],
                self.open, self.high, self.low, vwap, # VWAP is the close price
                self.stats['cum_vol'],
                self.stats['cum_buy_vol'],
                self.stats['cum_ticks'],
                self.stats['cum_dollar']
            ])
            self.reset()


class VolumeBars(BaseBars):
    def __init__(self, threshold, batch_size=int(2e7)):
        super().__init__('cum_vol', batch_size) # metric is 'cum_vol'
        self.threshold = threshold # Target volume per bar

    def _check_bar(self, t, p, bars):
        limit = self.threshold.loc[t] if hasattr(self.threshold, 'loc') else self.threshold
        # self.stats['cum_vol'] is incremented in BaseBars.run()
        if self.stats['cum_vol'] >= limit:
            bars.append([
                t, # Timestamp of the trade that completed the bar
                self.stats['cum_ticks'],
                self.open, self.high, self.low, self.close,
                self.stats['cum_vol'], # Actual volume in bar
                self.stats['cum_buy_vol'],
                self.stats['cum_ticks'],
                self.stats['cum_dollar']
            ])
            self.reset()


class TickBars(BaseBars):
    def __init__(self, threshold, batch_size=int(2e7)):
        super().__init__('cum_ticks', batch_size)  # metric is 'cum_ticks'
        self.threshold = threshold  # Number of ticks per bar

    def _check_bar(self, t, p, bars):
        # 'limit' can be a fixed threshold or a dynamic one (e.g., pd.Series)
        limit = self.threshold.loc[t] if hasattr(self.threshold, 'loc') else self.threshold

        # self.stats['cum_ticks'] is incremented in BaseBars.run()
        if self.stats['cum_ticks'] >= limit:
            # Threshold reached, form a new bar
            bars.append([
                t,  # Timestamp of the trade that completed the bar
                self.stats['cum_ticks'],  # Actual ticks in bar (could be > threshold)
                self.open, self.high, self.low, self.close,
                self.stats['cum_vol'], self.stats['cum_buy_vol'],
                self.stats['cum_ticks'],  # Actual ticks again
                self.stats['cum_dollar']
            ])
            self.reset()  # Reset for the next bar

class RangeBars(BaseBars):
    def __init__(self, threshold, batch_size=int(2e7)):
        super().__init__(None, batch_size)
        self.threshold = threshold

    def _check_bar(self, t, p, bars):
        if self.open is None:
            return
        if abs(self.close - self.open) >= self.threshold:
            bars.append([pd.to_datetime(t), self.stats['cum_ticks'],
                         self.open, self.high, self.low, self.close,
                         self.stats['cum_vol'], self.stats['cum_buy_vol'],
                         self.stats['cum_ticks'], self.stats['cum_dollar']])
            self.reset()

class RenkoBars(BaseBars):
    def __init__(self, brick_size, batch_size=int(2e7)):
        self.last_close = None
        super().__init__(None, batch_size)
        self.brick_size = brick_size

    def reset(self):
        super().reset()
        if self.last_close is not None:
            self.open = self.high = self.low = self.close = self.last_close

    def _check_bar(self, t, p, bars):
        if self.last_close is None:
            self.last_close = p
        diff = p - self.last_close
        direction = np.sign(diff)
        num = int(abs(diff) // self.brick_size)
        for _ in range(num):
            o = self.last_close
            c = o + direction * self.brick_size
            bars.append([pd.to_datetime(t), self.stats['cum_ticks'],
                         o, max(o, c), min(o, c), c,
                         self.stats['cum_vol'], self.stats['cum_buy_vol'],
                         self.stats['cum_ticks'], self.stats['cum_dollar']])
            self.last_close = c
            super().reset()
            self.open = self.high = self.low = self.close = c


class FilterBars(BaseBars):
    def __init__(self, threshold_pct, batch_size=int(2e7)):
        super().__init__(None, batch_size)
        self.threshold_pct = threshold_pct
        self.base = None

    def reset(self):
        super().reset()
        self.base = None

    def _check_bar(self, t, p, bars):
        if self.base is None:
            self.base = p
        move = abs(p - self.base) / self.base if self.base != 0 else 0
        if move >= self.threshold_pct:
            bars.append([pd.to_datetime(t), self.stats['cum_ticks'],
                         self.open, self.high, self.low, p,
                         self.stats['cum_vol'], self.stats['cum_buy_vol'],
                         self.stats['cum_ticks'], self.stats['cum_dollar']])
            self.reset()

class VolatilityBars(BaseBars):
    def __init__(self, vol_threshold, window, batch_size=int(2e7)):
        # initialize window first so reset can clear it
        self.window = deque(maxlen=window)
        super().__init__(None, batch_size)
        self.vol_threshold = vol_threshold

    def reset(self):
        super().reset()
        self.window.clear()

    def _check_bar(self, t, p, bars):
        self.window.append(p)
        if len(self.window) == self.window.maxlen:
            vol = float(np.std(np.array(self.window)))
            if vol >= self.vol_threshold:
                bars.append([pd.to_datetime(t), self.stats['cum_ticks'],
                             self.open, self.high, self.low, self.close,
                             self.stats['cum_vol'], self.stats['cum_buy_vol'],
                             self.stats['cum_ticks'], self.stats['cum_dollar']])
                self.reset()

class DeltaBars(BaseBars):
    def __init__(self, delta_threshold, batch_size=int(2e7)):
        super().__init__(None, batch_size)
        self.delta_threshold = delta_threshold

    def _check_bar(self, t, p, bars):
        delta = 2 * self.stats['cum_buy_vol'] - self.stats['cum_vol']
        if abs(delta) >= self.delta_threshold:
            bars.append([pd.to_datetime(t), self.stats['cum_ticks'],
                         self.open, self.high, self.low, self.close,
                         self.stats['cum_vol'], self.stats['cum_buy_vol'],
                         self.stats['cum_ticks'], self.stats['cum_dollar']])
            self.reset()

class EMAImbalanceBars(BaseBars):
    def __init__(self, metric, window, init_ticks, prev_bars, batch_size=int(2e7)):
        super().__init__(metric, batch_size)
        self.window = window
        self.prev_bars = prev_bars
        self.exp_ticks = init_ticks
        self.imbalance = []

    def _check_bar(self, t, p, bars):
        sig = self._sign(p)
        imb = sig * p if self.metric == 'dollar' else sig
        self.imbalance.append(imb)
        if len(self.imbalance) >= self.exp_ticks:
            ema = ewma(np.array(self.imbalance[-self.prev_bars:], float), self.prev_bars)[-1]
            if abs(sum(self.imbalance)) > self.exp_ticks * ema:
                bars.append([pd.to_datetime(t), self.stats['cum_ticks'],
                             self.open, self.high, self.low, self.close,
                             self.stats['cum_vol'], self.stats['cum_buy_vol'],
                             self.stats['cum_ticks'], self.stats['cum_dollar']])
                self.exp_ticks = int(ema)
                self.imbalance.clear()
                self.reset()

class QuantileBars(BaseBars):
    def __init__(self, metric, quantile, window, initial_threshold, batch_size=int(2e7)):
        super().__init__(metric, batch_size)
        self.quantile = quantile
        self.window = deque(maxlen=window)
        self.current_threshold = initial_threshold

    def _check_bar(self, t, p, bars):
        size = self.stats[self.metric]
        if size >= self.current_threshold:
            bars.append([pd.to_datetime(t), self.stats['cum_ticks'],
                         self.open, self.high, self.low, self.close,
                         self.stats['cum_vol'], self.stats['cum_buy_vol'],
                         self.stats['cum_ticks'], self.stats['cum_dollar']])
            self.window.append(size)
            if len(self.window) == self.window.maxlen:
                self.current_threshold = float(np.quantile(np.array(self.window), self.quantile))
            self.reset()

class RunBars(BaseBars):
    def __init__(self, run_length, batch_size=int(2e7)):
        super().__init__(None, batch_size)
        self.run_length = run_length
        self.current_run = 0
        self.prev_sign = None

    def reset(self):
        super().reset()
        self.current_run = 0
        self.prev_sign = None

    def _check_bar(self, t, p, bars):
        sign = self._sign(p)
        if self.prev_sign is None or sign != self.prev_sign or sign == 0:
            self.current_run = 1
        else:
            self.current_run += 1
        self.prev_sign = sign
        if self.current_run >= self.run_length and sign != 0:
            bars.append([pd.to_datetime(t), self.stats['cum_ticks'],
                         self.open, self.high, self.low, self.close,
                         self.stats['cum_vol'], self.stats['cum_buy_vol'],
                         self.stats['cum_ticks'], self.stats['cum_dollar']])
            self.reset()

class SignatureBars(BaseBars):
    def __init__(self, level, threshold, batch_size=int(2e7)):
        if iisignature is None:
            raise ImportError("SignatureBars requires the 'iisignature' package")
        self.level = level
        self.threshold = threshold
        self.path = []
        super().__init__(None, batch_size)

    def reset(self):
        super().reset()
        self.path.clear()

    def _check_bar(self, t, p, bars):
        self.path.append(p)
        if len(self.path) > 1:
            prep = iisignature.prepare(1, self.level)
            sig = iisignature.sig(np.array(self.path), prep)
            if np.linalg.norm(sig) >= self.threshold:
                bars.append([pd.to_datetime(t), self.stats['cum_ticks'],
                             self.open, self.high, self.low, self.close,
                             self.stats['cum_vol'], self.stats['cum_buy_vol'],
                             self.stats['cum_ticks'], self.stats['cum_dollar']])
                self.reset()

class EntropyBars(BaseBars):
    # type_ent = ['continuous', 'discrete']; method only for 'continuous'; num_bins only for 'discrete'
    def __init__(self, ent_threshold, window, type_ent='continuous', base=2, method='vasicek', num_bins=10, batch_size=int(2e7)):
        # initialize window first so reset can clear it
        self.window = deque(maxlen=window)
        super().__init__(None, batch_size)
        self.ent_threshold = ent_threshold
        self.type_ent = type_ent
        self.base = base
        
    def discrete_ent(self, values):        
        base = self.base
        num_bins = self.num_bins
        
        # Discretize the returns into bins
        bins = np.linspace(np.min(values), np.max(values), num_bins+1)
        symbols = np.digitize(values, bins) - 1       
        # Compute the probability distribution of symbols
        probs = np.bincount(symbols, minlength=num_bins) / len(values)
        return entropy(probs, base=base)
    
    def continuous_ent(self, values):
        return differential_entropy(values, method=self.method, base=self.base)
    
    def reset(self):
        super().reset()
        self.window.clear()
        
    def _check_bar(self, t, p, bars):
        self.window.append(p)
        if len(self.window) == self.window.maxlen:
            
            if self.type_ent == 'continuous':
                ent = float(self.continuous_ent(self.window))
            else:
                ent = float(self.discrete_ent(self.window))

            if ent >= self.ent_threshold:
                bars.append([pd.to_datetime(t), self.stats['cum_ticks'],
                             self.open, self.high, self.low, self.close,
                             self.stats['cum_vol'], self.stats['cum_buy_vol'],
                             self.stats['cum_ticks'], self.stats['cum_dollar']])
                self.reset()