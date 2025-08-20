# Multi-step Wind Power Time Series Forecasting Using Machine Learning
    # Recursive Multi-step Forecast with Linear ML Algorithms

import numpy as np
import pandas as pd
from pandas import to_numeric
# from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Lasso
from sklearn.linear_model import Ridge
from sklearn.linear_model import ElasticNet
from sklearn.linear_model import HuberRegressor
from sklearn.linear_model import Lars
from sklearn.linear_model import LassoLars
from sklearn.linear_model import PassiveAggressiveRegressor
from sklearn.linear_model import RANSACRegressor
from sklearn.linear_model import SGDRegressor

def get_model():
    # linear models
    #model = LinearRegression()
    #model = Lasso()
    #model = Ridge()
    #model = ElasticNet()
    #model = HuberRegressor()
    #model = Lars()
    #model = LassoLars()
    #model = PassiveAggressiveRegressor(max_iter=1000, tol=1e-3)
    #model = RANSACRegressor()
    model = SGDRegressor(max_iter=1000, tol=1e-3)
    #print(f'Using model {model}')
    return model

# Train and Test Datasets
# 8 days for training and 1 day (sliding test day) for testing/forecast
# look back 8 days for training
def split_train_actuals(data, split_index):
    if split_index < 288*8:
        raise Exception("Need at least 8 days of prior actuals")
    train = data[split_index-288*8:split_index]
    actuals = data[split_index:split_index+288]
    
    # restructure traing into windows of daily data
    train = np.array(np.split(train, len(train) / 288))
    return train, actuals


# create a feature preparation pipeline for a model
def _make_pipeline(model):
    steps = list()
    # standardization
    steps.append(('standardize', StandardScaler()))
    # normalization
    steps.append(('normalize', MinMaxScaler()))
    # the model
    steps.append(('model', model))
    # create pipeline
    pipeline = Pipeline(steps=steps)
    return pipeline

# convert history into inputs and outputs
def _to_supervised(history, n_input=288*2):
    data = history
    x, y = list(), list()
    ix_start = 0
    # step over the entire history one step at a time
    for i in range(len(data)):
        # define the end of the input sequence
        ix_end = ix_start + n_input
        # ensure we have enough data for this instance
        if ix_end < len(data):
            x.append(data[ix_start:ix_end])
            y.append(data[ix_end])
            # move along one time step
            ix_start += 1
    return np.array(x), np.array(y)

def _forecast(model, input_x, n_input):
    yhat_sequence = list()
    input_data = [x for x in input_x]
    for j in range(288):
        # prepare the input data
        X = np.array(input_data[-n_input:]).reshape(1, n_input)
        # make a one-step forecast
        yhat = model.predict(X)[0]
        # add to the result
        yhat_sequence.append(yhat)
        # add the prediction to the input
        input_data.append(yhat)
    return yhat_sequence

# fit a model and make a forecast
def sklearn_predict(model, history, n_input=288*2):
    # prepare data
    train_x, train_y = _to_supervised(history, n_input)
    # make pipeline
    pipeline = _make_pipeline(model)
    # fit the model
    pipeline.fit(train_x, train_y)
    # predict the day, recursively
    yhat_sequence = _forecast(pipeline, train_x[-1, :], n_input)
    return yhat_sequence
