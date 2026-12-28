## Why not shuffle?

Ordinary k-fold cross-validation shuffles the rows, splits them into k groups called folds, and tests on each fold in turn after training on all the others. For a time series, that puts rows from after a test row into its training set. Neighbouring hours are almost identical, so a model that remembers training rows can look far better than it really is. Walk-forward validation never lets that happen, which is why forecasting texts such as Hyndman and Athanasopoulos and engineering teams such as Uber's forecasting platform test in time order.

Shuffled folds are not always wrong. Bergmeir, Hyndman and Koo (2018) showed that for purely autoregressive models whose errors are uncorrelated, ordinary cross-validation still gives fair estimates. In the notebook you will see both cases, a linear model whose score barely changes and a memorising model whose score changes a lot.

## Expanding or sliding?

An expanding window uses all the history, which helps when data is scarce. A sliding window forgets old data, which helps when the series slowly changes its behaviour.