import numpy as np
import pandas as pd

import numpy as np
import pandas as pd

import numpy as np
import pandas as pd

def get_data_splits(
    features_df: pd.DataFrame,
    target_df: pd.DataFrame,
    features: list,
    train_size: float,
    val_size: float,
    lookback: int
):
    df = features_df.copy().dropna()

    X, y = [], []

    for i in range(lookback, len(df) - 1):
        X.append(df[features].iloc[i - lookback:i].values)
        y.append(target_df['da_price'].iloc[i])

    X = np.array(X)
    y = np.array(y)

    n = len(X)

    train_end = int(n * train_size)
    val_end = int(n * (train_size + val_size))

    X_train = X[:train_end]
    X_val   = X[train_end:val_end]
    X_test  = X[val_end:]

    y_train = y[:train_end]
    y_val   = y[train_end:val_end]
    y_test  = y[val_end:]

    return X_train, X_val, X_test, y_train, y_val, y_test
