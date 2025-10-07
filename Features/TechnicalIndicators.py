import numpy as np
import pandas as pd

class TechnicalIndicators:
    
    @staticmethod
    def ohlc4(X): # X must be an array n*4; output: array(n)
        return np.mean(X, axis=1)
    
    ''' Trend '''
    @staticmethod
    def SMA(X, period):
        sma = pd.Series(X).rolling(period).mean()
        return sma.to_numpy()
    
    @staticmethod
    def EMA(X, period):        
        serie = pd.Series(X)   
        ema = serie.ewm(span=period, min_periods=period, adjust=False).mean()
        return ema.to_numpy()
    
    ''' Volatility Measure '''
    @staticmethod
    def diff_sd(X, period):
        diff_X = np.diff(X)
        sd = pd.Series(diff_X).rolling(period).std()
        return np.insert(sd.to_numpy(), 0, np.nan)
    
    ''' Oscillators '''
    @staticmethod
    def BollingerBands(X, ma_period, sd_period, upper_mult, lower_mult, ema=True):
        
        ma = TechnicalIndicators.EMA(X, ma_period) if ema else TechnicalIndicators.SMA(X, ma_period)     
        sd = TechnicalIndicators.diff_sd(X, sd_period)
        
        return (ma, ma - lower_mult * sd, ma + upper_mult * sd)
    
    @staticmethod
    def RSI(X, period, ma_period, ema=True):
        X = pd.Series(X)
        delta = X.diff()
        
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)
        
        # médias móveis exponenciais (smoothed RSI)
        avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        ma = TechnicalIndicators.EMA(rsi, ma_period)
        
        return {'RSI': rsi.to_numpy(), 'RSI Smooth': ma}
        
'''   
import sys
sys.path.append('/Users/omartim/Desktop/IST/TIC/TIC-Black-Litterman/scripts/Synthetic Data')
from GBM import stock_GBM
study = stock_GBM(n=1000, annual_drift=0.1, annual_vol=0.2, np_seed=250, price_init=100) 

X = study.generate()

sma = TechnicalIndicators.SMA(X, 10)
ema = TechnicalIndicators.EMA(X, 10)
sd = TechnicalIndicators.diff_sd(X, 10)
bb = TechnicalIndicators.BollingerBands(X=X, ma_period=20, sd_period=30, upper_mult=2.0, lower_mult=1.5)
rsi = TechnicalIndicators.RSI(X, period=14, ma_period=3)
'''