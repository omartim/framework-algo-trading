import numpy as np
from itertools import product
from joblib import Parallel, delayed

import sys
sys.path.append('/Users/omartim/Desktop/IST/TIC/TIC-Black-Litterman/scripts/Optimization')
from WalkForwardSplit import WalkForwardSplit

class FiniteSpaceOptimization:
    
    def __init__(self, X, params, Strategy, radius, n_splits, train_size=1, embargo_size=0, max_train_size=None):
        self.X = X
        self.params = params
        self.Strategy = Strategy
        self.radius = radius
        self.n_splits = n_splits
        self.train_size = train_size
        self.embargo_size = embargo_size
        self.max_train_size = max_train_size
        
    def get_params_combinations(self):
        ranges = [range(start, end + 1) for start, end in self.params.values()]      
        return list(product(*ranges))
    
    def tuple_to_dict(self, comb):
        keys = list(self.params.keys())
        return {k: v for k, v in zip(keys, comb)}
    
    def _process_combination(self, comb):

        input_comb = self.tuple_to_dict(comb)
        print(input_comb)
        data = self.Strategy.data_builder(self.X, input_comb)
    
        WF = WalkForwardSplit(
            n_splits=self.n_splits,
            train_size=self.train_size,
            embargo_size=self.embargo_size,
            max_train_size=self.max_train_size
        )
        split_list = WF.rolling(data)
    
        out = []
        for i, (train_set, test_set) in enumerate(split_list):
            obj_train = self.Strategy.backtest(train_set)
            obj_test  = self.Strategy.backtest(test_set)
            out.append((i, (input_comb, (obj_train, obj_test))))
        return out
    
    @staticmethod
    def best_parameters(split_results, keys_order, radius):
    
        # Param grid (n, d) e valores (n,)
        P = np.array([[item[0][k] for k in keys_order] for item in split_results], dtype=int)
        vals = np.array([item[1][0] for item in split_results], dtype=float)  # obj_train
    
        n, d = P.shape
        stds = np.zeros(n, dtype=float)
    
        # O(n^2) simples; se a grelha for gigante, dá para otimizar depois
        for i in range(n):
            diff = np.abs(P - P[i])
            mask = np.all(diff <= radius, axis=1)
            mask[i] = False
            neigh = vals[mask]
            if neigh.size >= 2:
                stds[i] = neigh.std(ddof=1)
            elif neigh.size == 1:
                stds[i] = 0.0   # sem variação observável nos vizinhos
            else:
                stds[i] = 0.0   # sem vizinhos; não penaliza
    
        scores = vals - 10*stds
        best_idx = int(np.argmax(scores))
        return split_results[best_idx]

    def RollingWalkForwardOptimization(self):
        
        params_combinations = self.get_params_combinations()
        
        lst = [[] for _ in range(self.n_splits-1)]
        
        processed = Parallel(n_jobs=-1, backend="loky")(
            delayed(self._process_combination)(comb)
            for comb in params_combinations
        )

        for results_one_comb in processed:
                for i_split, payload in results_one_comb:
                    lst[i_split].append(payload)  # payload = (input_comb, (obj_train, obj_test))
                    
                    
        keys_order = list(self.params.keys())
        best_lst = []
        for split_results in lst:
            best = self.best_parameters(split_results, keys_order, self.radius)
            best_lst.append(best)
        return best_lst
    