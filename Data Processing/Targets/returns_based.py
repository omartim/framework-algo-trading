import numpy as np


class RetBasedTarget:
    @staticmethod
    def simplified_oracle_target(prices, cost_per_action=0.0005, start_flat=True, method='pct_change', start_equity=0.0):
        """
        Hindsight-optimal signals s_t in {-1,0,1} with action-sensitive costs and PnL curve.

        Parameters
        ----------
        prices : 1D array-like
            Price levels (len >= 2).
        cost_per_action : float
            Cost per side/action in return space (e.g., 5 bps -> 0.0005).
            Switching 1<->0 or -1<->0 = 1 action; 1<->-1 = 2 actions.
        start_flat : bool
            If True, the strategy starts in state 0 (flat) at t=0. If False, it can start in any state without
            paying an entry cost at t=1 (still hindsight-optimal).
        method : str
            If pct_change will make returns in arithmetic returns, if diff will make in differences
        start_equity : float
            Initial PnL level for the cumulative curve (0.0 means the curve is cumulative returns net of costs).

        Returns
        -------
        signals : np.ndarray, shape (T,)
            Optimal signals in {-1,0,1}, aligned to returns r_t = (p_t/p_{t-1}-1).
        pnl_step_net : np.ndarray, shape (T,)
            Net step PnL each period: s_t * r_t - cost(actions).
        costs_step : np.ndarray, shape (T,)
            Transaction costs paid each step (based on actions from s_{t-1} to s_t).
        pnl_curve : np.ndarray, shape (T,)
            Cumulative PnL curve (starts at `start_equity`).
        max_pnl : float
            Final total PnL (equals pnl_curve[-1]).
        """

        prices = np.asarray(prices, dtype=float)
        if prices.ndim != 1 or len(prices) < 2:
            raise ValueError("prices must be 1D with at least 2 elements")
        if method == 'pct_change':
            r = np.diff(prices) / prices[:-1]  # simple returns, length T
        elif method == 'diff':
            r = np.diff(prices)
        else:
            raise ValueError("method must be pct_change or diff")
        T = len(r)
        states = np.array([-1, 0, 1], dtype=int)
        idx = {s: i for i, s in enumerate(states)}

        # DP tables
        dp = np.full((T + 1, 3), -np.inf)
        prev = np.full((T + 1, 3), -1, dtype=int)

        if start_flat:
            dp[0, idx[0]] = 0.0
        else:
            dp[0, :] = 0.0  # allow any starting state at no initial cost

        # forward pass
        for t in range(1, T + 1):
            step_ret = r[t - 1]
            for i, s in enumerate(states):
                # profit from holding s on this step
                step_pnl = s * step_ret
                best_val = -np.inf
                best_j = -1
                for j, sp in enumerate(states):
                    actions = abs(s - sp)  # 0,1,2
                    switch_cost = cost_per_action * actions
                    val = dp[t - 1, j] + step_pnl - switch_cost
                    if val > best_val:
                        best_val = val
                        best_j = j
                dp[t, i] = best_val
                prev[t, i] = best_j

        # backtrack
        end_i = int(np.argmax(dp[T]))
        signals = np.zeros(T, dtype=int)
        j = end_i
        for t in range(T, 0, -1):
            signals[t - 1] = states[j]
            j = prev[t, j]

        # rebuild step costs for the chosen path and curve
        costs_step = np.empty(T, dtype=float)
        pnl_step_gross = signals * r
        s_prev = 0 if start_flat else signals[0]  # if not start_flat, assume already in signals[0] at t=1
        for t in range(T):
            actions = abs(signals[t] - s_prev)
            costs_step[t] = cost_per_action * actions
            s_prev = signals[t]
        pnl_step_net = pnl_step_gross - costs_step
        pnl_curve = start_equity + np.cumsum(pnl_step_net)

        return signals, pnl_step_net, costs_step, pnl_curve, float(pnl_curve[-1])