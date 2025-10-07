import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr


class HurstExponent:
    
    def __init__(self, ts, n_inv, n_blocks_min=5):
        self.ts = ts
        self.n_inv = n_inv
        self.N = len(ts)
        self.n_blocks_min = n_blocks_min
        
    def get_div_arr(self):
        N = self.N - self.N % self.n_blocks_min
        ts = self.ts[:self.N]
        return N, ts, len(ts) / np.array(self.n_inv)
    
    def get_rs(self, ser):
        ser = ser - np.mean(ser)
        S = np.std(ser, ddof=1)
        Y = np.cumsum(ser)
        R = np.max(Y) - np.min(Y)
        return R/S

    def get_mean_rs(self, ts_split):
        return np.mean(np.array([self.get_rs(self.lret(ser)) for ser in ts_split]))
    
    def lret(self, ser):
        return np.diff(np.log(ser))

         
    def main(self):
        self.N, self.ts, div_arr = self.get_div_arr()
        
        rs_arr = np.zeros((len(div_arr), 2)) # array com o avg R/S para cada divisor da ts
        for i in range(len(div_arr)):
            divisor = div_arr[i]
            ts_split = np.array_split(self.ts, divisor) # ts dividida em mais pequenas
            rs_arr[i,:] = (np.log(len(self.ts)/divisor), np.log(self.get_mean_rs(ts_split))) 
          
        return rs_arr[:,0], rs_arr[:,1]
    
    def hurst(self):
        x, y = self.main()
        coef = np.polyfit(x, y, deg=1)
        corr, p_value = pearsonr(x, y) 
        return (coef[0], corr)
    
    def plot(self):
        x, y = self.main()
        plt.scatter(x, y)
        
'''     
#n_inv = [16, 32, 64, 128, 256, 512, 1024, 2048]
n_inv = [16*2**i for i in range(10)]

ts = np.random.normal(loc=0, scale=1, size=5*n_inv[-1])

study = HurstExponent(ts, n_inv, n_blocks_min=5)
hurst = study.hurst()
study.plot()
'''
 