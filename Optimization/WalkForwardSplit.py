import numpy as np
import pandas as pd
  
class WalkForwardSplit:
    """
    A time-series cross-validator that provides train/test indices to split data into
    rolling or expanding windows, respecting temporal order.
    """
    def __init__(self, n_splits, train_size=1, embargo_size=0, max_train_size=None):
        self.n_splits = n_splits
        self.train_size = train_size
        self.embargo_size = embargo_size
        self.max_train_size = max_train_size


    ''' Rolling '''
    
    def rollling_split(self, data):
        n_samples = len(data)
        indices = np.arange(n_samples)

        # The test set size is determined by the number of splits.
        n_test_samples = n_samples // (self.n_splits + 1)
        # The first test period starts after the initial training block.
        start_test_index = n_samples + (self.train_size - 1 - self.n_splits) * n_test_samples
        train_start_index = 0

        for k in range(self.n_splits-1):
            # The training set ends 'embargo_size' periods before the test set begins.
            train_end_index = start_test_index - 1 - self.embargo_size
            if train_end_index < 0: continue
            
            train_indices = indices[train_start_index:train_end_index + 1]
            test_indices = indices[start_test_index : start_test_index + n_test_samples]

            # If max_train_size is set, convert from expanding to rolling window.
            if self.max_train_size and len(train_indices) > self.max_train_size:
                train_indices = train_indices[-self.max_train_size:]

            yield train_indices, test_indices
            start_test_index += n_test_samples
            train_start_index = start_test_index - self.train_size * n_test_samples
            
    def rolling(self, data):
        splits_values = []
        for train_idx, test_idx in self.rollling_split(data):
            train_values = data.iloc[train_idx]
            test_values = data.iloc[test_idx]
            splits_values.append((train_values, test_values))
            
        return splits_values
    
    
    ''' Expanding '''
    
    def expanding_split(self, data):
        n_samples = len(data)
        indices = np.arange(n_samples)

        # The test set size is determined by the number of splits.
        n_test_samples = n_samples // (self.n_splits + 1)
        # The first test period starts after the initial training block.
        start_test_index = n_samples - self.n_splits * n_test_samples

        for k in range(self.n_splits):
            # The training set ends 'embargo_size' periods before the test set begins.
            train_end_index = start_test_index - 1 - self.embargo_size
            if train_end_index < 0: continue

            train_indices = indices[:train_end_index + 1]
            test_indices = indices[start_test_index : start_test_index + n_test_samples]

            # If max_train_size is set, convert from expanding to rolling window.
            if self.max_train_size and len(train_indices) > self.max_train_size:
                train_indices = train_indices[-self.max_train_size:]

            yield train_indices, test_indices
            start_test_index += n_test_samples
            
    def expanding(self, data):
        splits_values = []
        for train_idx, test_idx in self.expanding_split(data):
            train_values = data.iloc[train_idx]
            test_values = data.iloc[test_idx]
            splits_values.append((train_values, test_values))
            
        return splits_values
    
    ''' Only Split '''
    
    
            
        
    
    
            
'''
np.random.seed(100)
X_rand = np.random.normal(size=100)
X = 100 * np.exp(np.cumsum(X_rand*0.01))

tscv = WalkForwardSplit(n_splits=5, train_size=2, embargo_size=2)
splits = tscv.rolling(pd.Series(X))
'''
