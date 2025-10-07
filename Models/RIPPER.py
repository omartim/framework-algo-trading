''' 
NOTA: Falta fazer umas aprimorações ao algoritmo 
'''

import numpy as np

class RIPPER:
    
    def generate_candidate_conditions(self, feature_values, feature_name, num_thresholds=10):
        thresholds = np.linspace(feature_values.min(), feature_values.max(), num_thresholds)
        conditions = []
        for t in thresholds:
            conditions.append((feature_name, '>', t))
            conditions.append((feature_name, '<=', t))
        return conditions
    
    # ------------------------------
    # Rule Application Function
    # ------------------------------
    def apply_rule(self, rule, data):
        mask = np.ones(len(data), dtype=bool)
        for feature, op, threshold in rule:
            if op == '>':
                mask = mask & (data[feature] > threshold)
            elif op == '<=':
                mask = mask & (data[feature] <= threshold)
        return mask
    
    # ------------------------------
    # Rule Quality: Weighted Relative Accuracy
    # ------------------------------
    def rule_quality(self, rule, data, target):
        mask = self.apply_rule(rule, data)
        if mask.sum() == 0:
            return -np.inf
        tp = ((target[mask] == 1).sum())
        fp = ((target[mask] == 0).sum())
        total = len(target)
        base_rate = target.sum() / total
        rule_acc = tp / (tp + fp) if (tp + fp) > 0 else 0
        return rule_acc - base_rate
    
    # ------------------------------
    # Rule Growing: Incrementally Add Conditions
    # ------------------------------
    def grow_rule(self, data, target, available_conditions):
        current_rule = []
        best_quality = -np.inf
        improved = True
    
        while improved:
            improved = False
            best_condition = None
            for feature, conditions in available_conditions.items():
                for condition in conditions:
                    if condition in current_rule:
                        continue
                    candidate_rule = current_rule + [condition]
                    quality = self.rule_quality(candidate_rule, data, target)
                    if quality > best_quality:
                        best_quality = quality
                        best_condition = condition
            if best_condition is not None and best_quality > 0:
                current_rule.append(best_condition)
                improved = True
        return current_rule
    
    # ------------------------------
    # Rule Pruning: Remove Redundant Conditions
    # ------------------------------
    def prune_rule(self, rule, data, target):
        pruned_rule = rule.copy()
        best_quality = self.rule_quality(pruned_rule, data, target)
        for condition in rule:
            temp_rule = pruned_rule.copy()
            temp_rule.remove(condition)
            temp_quality = self.rule_quality(temp_rule, data, target)
            if temp_quality >= best_quality:
                pruned_rule = temp_rule
                best_quality = temp_quality
        return pruned_rule
    
    # ------------------------------
    # Full RIPPER Algorithm Implementation
    # ------------------------------
    def ripper(self, data, target, min_positive_coverage=5, num_thresholds=10):
        features = data.columns.tolist()
        available_conditions = {}
        for feature in features:
            available_conditions[feature] = self.generate_candidate_conditions(data[feature], feature, num_thresholds)
        
        rule_set = []
        data_remaining = data.copy()
        target_remaining = target.copy()
        
        while target_remaining.sum() >= min_positive_coverage:
            rule = self.grow_rule(data_remaining, target_remaining, available_conditions)
            if not rule:
                break
            rule = self.prune_rule(rule, data_remaining, target_remaining)
            mask = self.apply_rule(rule, data_remaining)
            covered_positives = target_remaining[mask].sum()
            if covered_positives < min_positive_coverage:
                break
            rule_set.append(rule)
            indices_to_keep = ~mask
            data_remaining = data_remaining[indices_to_keep]
            target_remaining = target_remaining[indices_to_keep]
        return rule_set



''' HOW TO USE



# ------------------------------
# Data Simulation and Feature Engineering
# ------------------------------
import pandas as pd
np.random.seed(42)
n_days = 1000
dates = pd.date_range(start="2020-01-01", periods=n_days)
price = np.cumsum(np.random.randn(n_days)) + 100  # Random walk starting at 100
volume = np.random.randint(100, 1000, size=n_days)

data = pd.DataFrame({
    'Price': price,
    'Volume': volume
}, index=dates)

data['SMA20'] = data['Price'].rolling(window=20).mean()
data['SMA50'] = data['Price'].rolling(window=50).mean()
data['EMA20'] = data['Price'].ewm(span=20, adjust=False).mean()
data.dropna(inplace=True)

# ------------------------------
# Defining Trading Signal
# ------------------------------
data['Signal'] = np.where((data['SMA20'] > data['SMA50']) & (data['EMA20'] > data['SMA50']), 1, 0)




# ------------------------------
# Extracting Rules using RIPPER
# ------------------------------
features = ['SMA20', 'SMA50', 'EMA20', 'Volume']
data_features = data[features]
target = data['Signal']

algorithm = RIPPER()
extracted_rules = algorithm.ripper(data_features, target, min_positive_coverage=1, num_thresholds=10)

def format_rule(rule):
    return "IF " + " AND ".join([f"{f} {op} {threshold:.2f}" for f, op, threshold in rule]) + " THEN Signal = 1"

print("Extracted Trading Rules:")
for i, rule in enumerate(extracted_rules):
    print(f"Rule {i+1}: {format_rule(rule)}")

# ------------------------------
# Visualizing the Coverage of the First Rule
# ------------------------------
if extracted_rules:
    first_rule = extracted_rules[0]
    mask_rule = algorithm.apply_rule(first_rule, data_features)
'''