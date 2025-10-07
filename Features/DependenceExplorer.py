import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr, kendalltau
import dcor
from astropy.stats import knuth_bin_width
from scipy.stats import entropy as scipy_entropy

class DependenceExplorer:
    
    def __init__(self, X, Y, dates=None):
        self.X = X if isinstance(X, np.ndarray) else X.to_numpy()
        self.Y = Y if isinstance(Y, np.ndarray) else Y.to_numpy()
        self.dates = dates if dates is not None else pd.date_range(start="2000-01-01", periods=len(X), freq="D")
        
        
    ''' Help functions '''
    def remake_lag(self, lag):
        X = self.X[:-lag] if lag>0 else self.X
        Y = self.Y[lag:]
        return X, Y
    
    def _entropy_from_counts(self, counts, base):
        return scipy_entropy(counts, base=base)
    
    def _hist_entropy_1d(self, x, bins_edges, base):
        counts, _ = np.histogram(x, bins=bins_edges)
        return self._entropy_from_counts(counts, base)
    
    def _hist_entropy_2d(self, x, y, bins_x, bins_y, base):
        counts, _, _ = np.histogram2d(x, y, bins=(bins_x, bins_y))
        counts = counts.ravel()
        return self._entropy_from_counts(counts, base)
    
    def tail_indexes(self, x, quantile):
        tresh = np.quantile(x, quantile)        
        mask = x <= tresh if quantile <= 0.5 else x > tresh
        return np.where(mask)[0]
    
    def tail_prob(self, x_index, y_index):
        common = np.intersect1d(x_index, y_index)
        return len(common) / len(x_index)
            
    
        
    ''' Data Visualization '''
    def plot_XY(self, linewidth=0.6):
        fig, ax1 = plt.subplots()
        lns1 = ax1.plot(self.dates, self.X, label='X', color='b', linewidth=linewidth)
        ax1.set_ylabel('X')
        ax2 = ax1.twinx()
        lns2 = ax2.plot(self.dates, self.Y, label='Y', color='r', linewidth=linewidth)
        ax2.set_ylabel('Y')
        lns = lns1 + lns2
        labs = [l.get_label() for l in lns]
        ax1.legend(lns, labs, loc='best')
        plt.tight_layout()
        plt.show()
        
    def scatter_XY(self, points_size=5):
        fig, ax1 = plt.subplots()
        lns1 = ax1.scatter(self.dates, self.X, label='X', color='b', s=points_size)
        ax1.set_ylabel('X')
        ax2 = ax1.twinx()
        lns2 = ax2.scatter(self.dates, self.Y, label='Y', color='r', s=points_size)
        ax2.set_ylabel('Y')
        lns = [lns1, lns2]
        labs = [l.get_label() for l in lns]
        ax1.legend(lns, labs, loc='best')
        plt.tight_layout()
        plt.show()
        
    def X_to_Y(self, points_size=5):

        plt.figure()
        plt.scatter(self.X, self.Y, s=points_size, alpha=0.7)
        plt.grid(True)
        
        
    ''' Codependence '''
    
    def pearson(self, lag=0):
        X, Y = self.remake_lag(lag)
        return np.corrcoef(X, Y)[0,1]
    
    def spearman(self, lag=0):
        # less sensitive to outliers comparing to Pearson
        X, Y = self.remake_lag(lag)
        return spearmanr(X, Y)[0]
    
    def kendall_tau(self, lag=0):
        # usually has smaller values than Spearman correlation
        # less sensitive to errors than Spearman correlation
        X, Y = self.remake_lag(lag)
        return kendalltau(X, Y)[0]
    
    def gerber(self, Hx, Hy, lag=0):
        # equal to Kendall Tau if Hx=Hy=0
        X, Y = self.remake_lag(lag)
        
        X_ = np.where(X > Hx, 1, 0) + np.where(X < -Hx, -1, 0) 
        Y_ = np.where(Y > Hy, 1, 0) + np.where(Y < -Hy, -1, 0)
        gerber_arr = X_ * Y_
        return np.sum(gerber_arr) / np.sum(np.abs(gerber_arr)) if np.sum(np.abs(gerber_arr)) > 0 else np.nan
    
    def distance(self, lag=0):
        # Sensitive to any codependence relation (linear, quadratic, circular, etc.)
        X, Y = self.remake_lag(lag)
        return dcor.distance_correlation(X, Y)
         
    def mutual_information(self, base=np.exp(1), lag=0):
        X, Y = self.remake_lag(lag)
        
        _, bins_X = knuth_bin_width(X, return_bins=True)
        _, bins_Y = knuth_bin_width(Y, return_bins=True)
    
        Hx  = self._hist_entropy_1d(X, bins_X, base)
        Hy  = self._hist_entropy_1d(Y, bins_Y, base)   
        Hxy = self._hist_entropy_2d(X, Y, bins_X, bins_Y, base)
        
        return Hx + Hy - Hxy
    
    def tail_dependence(self, upsilon, lag=0):
        if upsilon > 0.5:
            raise ValueError('upsilon must not be higher than 0.5')
        X, Y = self.remake_lag(lag)
        
        Xl, Xu = self.tail_indexes(X, upsilon), self.tail_indexes(X, 1-upsilon)
        Yl, Yu = self.tail_indexes(Y, upsilon), self.tail_indexes(Y, 1-upsilon)
        
        table = np.array([[self.tail_prob(Xl, Yl), self.tail_prob(Xl, Yu)],
                          [self.tail_prob(Xu, Yl), self.tail_prob(Xu, Yu)]])

        return pd.DataFrame(table,
                            index=["X lower", "X upper"],
                            columns=["Y lower", "Y upper"])    



'''
np.random.seed(100)
X_rand = np.random.normal(size=1000)
Y_rand = np.random.normal(size=1000)
X = 100 * np.exp(np.cumsum(X_rand*0.01))
Y = 10 * np.exp(np.cumsum(Y_rand*0.01))
dates = pd.date_range(start="2023-01-01", periods=1000, freq="D")
df_0 = pd.DataFrame({'date': dates, 'X': X, 'Y': Y})

study_0 = DependenceExplorer(df_0['X'], df_0['Y'], df_0['date'])
study_0.plot_XY()
study_0.pearson()
study_0.mutual_information()


df_1 = pd.DataFrame({'date': dates, 'X': X_rand, 'Y': Y_rand})
study_1 = DependenceExplorer(df_1)
#study_1.scatter_XY()
#study_1.pearson()
#study_1.spearman()
#study_1.gerber(1, 1)
#study_1.mutual_information()
study_1.tail_dependence(0.4)
'''