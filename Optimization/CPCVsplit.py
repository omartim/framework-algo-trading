import numpy as np
import itertools
from typing import Iterable, List, Sequence, Tuple, Any



class CombinatorialPurgedSplit:
    """
    Generates multiple random, purged train/test splits for combinatorial analysis.
    This respects the temporal order of data and prevents leakage.
    """
    def __init__(self, n_splits, train_size,
                 test_size, purge_size):

        self.n_splits = n_splits
        self.train_size = train_size
        self.test_size = test_size
        self.purge_size = purge_size
        
    def disjoint_train_test_pairs(self, n):
        """
        Returns pairs (train_tuple, test_tuple) without index sobreposition
        tuples of tuples, e.g. ((0,1,2),(4,6)).
        """
        indices = range(n)

        for train in itertools.combinations(indices, self.train_size):
            remaining = [i for i in indices if i not in train]
            for test in itertools.combinations(remaining, self.test_size):
                yield train, test
                
    def lower_prune(self, indices):
        start = -(-self.purge_size // 2)
        return indices[start:]
    
    def upper_prune(self, indices):
        end = -(-self.purge_size // 2)
        return indices[:-end]
        
    def build(self, pairs, groups):
        results = []
        for train_idx, test_idx in pairs:

            train_arrays = [groups[i].copy() for i in train_idx]
            test_arrays  = [groups[j].copy() for j in test_idx]
    
            # Mapas posição → índice e índice → posição
            pos_train = {i: k for k, i in enumerate(train_idx)}
            pos_test  = {j: k for k, j in enumerate(test_idx)}
    
            # Flags de pruning (podem acumular lower e upper no mesmo grupo)
            prune_train = {i: {'lower': False, 'upper': False} for i in train_idx}
            prune_test  = {j: {'lower': False, 'upper': False} for j in test_idx}
    
            # Verificar adjacências e marcar pruning
            for i in train_idx:
                for j in test_idx:
                    if i == j + 1:
                        # train imediatamente a seguir ao test
                        prune_train[i]['lower'] = True
                        prune_test[j]['upper'] = True
                    elif j == i + 1:
                        # test imediatamente a seguir ao train
                        prune_train[i]['upper'] = True
                        prune_test[j]['lower'] = True
    
            # Aplicar pruning aos TREINOS
            for i, flags in prune_train.items():
                k = pos_train[i]
                arr = train_arrays[k]
                if flags['lower']:
                    arr = self.lower_prune(arr)
                if flags['upper']:
                    arr = self.upper_prune(arr)
                train_arrays[k] = arr
    
            # Aplicar pruning aos TESTES
            for j, flags in prune_test.items():
                k = pos_test[j]
                arr = test_arrays[k]
                if flags['lower']:
                    arr = self.lower_prune(arr)
                if flags['upper']:
                    arr = self.upper_prune(arr)
                test_arrays[k] = arr

            results.append((train_arrays, test_arrays))

        return results
                    
    def split(self, X):
        """
        Generator function that yields train and test indices for each split.
        :param X: The input data array (we only need its length).
        """
        X = X if isinstance(X, np.ndarray) else X.to_numpy()
        
        n_samples = len(X)
        indices = np.arange(n_samples)
        n_group = n_samples // self.n_splits
        
        start_index = 0
        groups = []
        for k in range(self.n_splits-1, -1, -1):
            end_index = n_samples - k * n_group
            groups.append(indices[start_index:end_index])
            start_index = end_index
            
        pairs = list(self.disjoint_train_test_pairs(len(groups)))
        return self.build(pairs, groups)
    
    def execute_split(self, X):
        splits = list(self.split(X))
        
        results = []
        for train_idx_blocks, test_idx_blocks in splits:
            train_vals = [X[idx] for idx in train_idx_blocks]
            test_vals  = [X[idx] for idx in test_idx_blocks]
            results.append((train_vals, test_vals))
        return results






'''
np.random.seed(100)
n = 1000
X_rand = np.random.normal(size=n)
X = 100 * np.exp(np.cumsum(X_rand*0.01))

cpcv = CombinatorialPurgedSplit(n_splits=10, train_size=2, test_size=1, purge_size=10)
sets = cpcv.execute_split(X)
'''