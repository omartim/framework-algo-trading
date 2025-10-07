import numpy as np
import matplotlib.pyplot as plt

class stock_GBM:
    
    def __init__(self, n, annual_drift=0.0, annual_vol=0.1, np_seed=None, price_init=100):
        self.n = int(n)
        self.annual_drift = annual_drift
        self.annual_vol = annual_vol
        self.np_seed = int(np_seed) if np_seed != None else None
        self.price_init = float(price_init)
        
    def generate(self):        
        if self.np_seed != None:
            np.random.seed(self.np_seed)
            
        drift = np.log((1 + self.annual_drift) ** (1/251))
        vol = np.log(1 + self.annual_vol / (251**0.5))
            
        W = np.random.normal(size=self.n)
        W[0] = 0.0
        
        adj_drift_arr = np.arange(self.n) * (drift - (vol**2 / 2))
        return self.price_init * np.exp(adj_drift_arr + vol * np.cumsum(W))
    
    def simple_plot(self, S, color=(0.0, 0.0, 1.0), linewidth=0.8):
        plt.plot(S, linewidth=linewidth, color=color)
        plt.grid()
        plt.show()
        
    def multiple_trials(self, n_trials, plot=False, linewidth=0.3):
        x = np.arange(self.n)
        
        S_list = []
        for _ in range(n_trials):
             S_list.append(self.generate())
        
        ''' Stats '''
        end_prices = []
        for S in S_list:    
            end_prices.append(S[-1])
      
        ''' Plot '''
        if plot == True:
            for S in S_list:
                plt.plot(x, S, linewidth=linewidth)
            plt.legend([f'Mean: {round(np.mean(end_prices), 3)}', f'SD: {round(np.std(end_prices), 3)}'])
            plt.grid()
            plt.show()
                         
        return S_list


'''
study = stock_GBM(n=251, annual_drift=0.15, annual_vol=0.3)
S = study.generate()
study.simple_plot(S)
S_list, end_prices = study.multiple_trials(n_trials=500, plot=True)
'''