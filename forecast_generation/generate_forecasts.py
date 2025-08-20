import math
import numpy as np
import wind_module as wm

def generate_wm_forecast(actuals, now_index):
    history, _ = wm.split_train_actuals(np.array(actuals), now_index)

    prediction = wm.sklearn_predict(wm.get_model(), history.flatten())

    ## make the prediction now the actual
    prediction[0] = actuals[now_index]
    prediction = np.array(prediction)
    
    ## get rid of 0's, values > 1
    prediction[ prediction < 0. ] = 0.
    prediction[ prediction > 1. ] = 1.

    return prediction


def generate_random_drift(num_periods, minutes_per_period, 
                          daily_expected_error,
                          random_seed=None): 
    '''
    Returns an array with cummative random drifts with 
    the given expected error after one day

    Parameters: num_periods : int
                    The number of periods to generate a sample
                minutes_per_period : int
                    The number of minutes in a period
                daily_expected_error : float
                    The average error over a day
                random_seed : {float, other}, optional
                    The random seed to supple to numpy.random.default_rng 

    Returns :   random_drift : numpy.array
                    An array of random drifts with the average drift after
                    a day given by daily_expected_error
    '''
    periods_per_day = int(24*60/minutes_per_period)
    
    ## the error after a day is half-normal distributed because
    ## is is the absolute value of the sum of normal RVs.
    ## Sum of normal RVs is normal, with \simga_\Sum = \sqrt{n}\sigma,
    ## where \sigma is the SD of the IID normal RVs
    sig = daily_expected_error*math.sqrt(math.pi/(2*periods_per_day))
    rnd = np.random.default_rng(random_seed)

    normal_sample = rnd.normal(scale=sig, size=num_periods)

    ## add up the normal errors to get the drift, but make the first error 0
    normal_sample[0] = 0
    return np.cumsum(normal_sample)

def generate_random_forecast(actuals_data, minutes_per_period, daily_expected_error,
                             minimum_value=0, maximum_value=1,
                             relative_to_actual=False,
                             random_seed=None):
    '''
    Generates a random forecast based on some realized data. 
    The minimum and maximum values are used to scale the error 
    if relative_to_actual is False, otherwise the actual data
    is used to scale the error.

    Parameters: actuals_data : numpy.array 
                    The actuals data around which to base the forecast.
                minutes_per_period : int
                    The number of minutes in a period.
                daily_expected_error : float
                    The average error over a day.
                minimum_value : float , optional
                    The minimum value for the unit being forecasted. Default is 0.
                maximum_value : float, optional
                    The maximum value for the unit being forecasted. Default is 1.
                relative_to_actual : bool, optional
                    If True, the error is relative in each time period to the value
                    in actuals_data. If False, the error is relative to 
                    (maximum_value - minimum_value).
                random_seed : {float, other}, optional
                    The random seed to supple to numpy.random.default_rng.

    Returns :   random_drift : numpy.array
                    An array of random drifts with the average drift after
                    a day given by daily_expected_error.
    '''

    random_drift = generate_random_drift(len(actuals_data), minutes_per_period,
                                         daily_expected_error, random_seed=random_seed)
    if relative_to_actual:
        forecast = actuals_data + np.multiply(actuals_data, random_drift)
    else:
        forecast = actuals_data + (maximum_value-minimum_value)*random_drift

    ## round values that exceed the bounds
    forecast[ forecast > maximum_value ] = maximum_value
    forecast[ forecast < minimum_value ] = minimum_value

    return forecast

def generate_retrospective_forecast(look_back_data, minutes_per_period,
                                     prediction_length_hours,
                                     minimum_value=0, maximum_value=1):
    '''
    Generate a forecast based on prior data, projecting it into the future
    '''
    ## make a numpy array
    look_back_data = np.array(look_back_data)
    periods_per_hour = int(60/minutes_per_period)
    periods_per_day = 24*periods_per_hour

    num_hours_in_data = len(look_back_data)//periods_per_hour
    if num_hours_in_data != 25:
        raise Exception("generate_retrospective_forecast needs a day and "\
                "one hour of data")

    extra_hours = prediction_length_hours - 24

    extra_time_periods = extra_hours*periods_per_hour

    if extra_time_periods > periods_per_day:
        raise Exception("generate_retrospective_forecast cannot currently "\
                "forecast more than two days ahead")

    prior_hour_today = look_back_data[-periods_per_hour:]
    prior_hour_yesterday = look_back_data[-periods_per_hour-periods_per_day:-periods_per_day]

    ## weighted average extra power over the hour compared to yesterday
    weights = [(0.75)**i for i in range(periods_per_hour,0,-1)]
    weights = np.array(weights)
    weights /= weights.sum()

    extra_power_today = (prior_hour_today - prior_hour_yesterday).dot(weights)

    now = look_back_data[len(look_back_data)-1]

    prior_day = look_back_data[-periods_per_day:]

    forecast = np.insert(prior_day, 0, now)

    forecast = np.append(forecast[:-1], look_back_data[:extra_time_periods]) 

    ## decay the additional power faily rapidly
    ## (e.g., at 1 hour out we're only adding 10% of the absolute error
    decay = np.array([(0.10)**(i/periods_per_hour) for i in range(1,3*periods_per_hour+1)])

    forecast[1:3*periods_per_hour+1] += extra_power_today*decay

    ## eleminate values below min/max
    forecast[forecast > maximum_value] = maximum_value
    forecast[forecast < minimum_value] = minimum_value

    return forecast

## use for generating forecasts here
if __name__ == '__main__':
    import os
    import pandas as pd

    actuals = pd.read_csv('five_min_load_profile.csv')

    num_time_steps = len(actuals)

    ## 24 hour horizon
    forecast_horizon = 24*12

    ## need data for forecast
    last_forecast_index = num_time_steps - forecast_horizon

    ## wind forecaster wants 8 days
    first_forecast_index = 8*24*12

    out_dir = os.path.join('.','forecasts')
    if not os.path.exists(out_dir):
        os.mkdir(out_dir)

    forecast_pointers = open('forecast_pointers.csv', 'w')
    time_key = 'Time'
    loads_key = [f'load_{i}' for i in range(1, 25+1)]

    forecast_pointers.write(f'{time_key},forecast_file\n')

    for i in range(first_forecast_index, last_forecast_index+1):
        actuals_slice = actuals[i:i+forecast_horizon]
        look_back_slice = actuals[i-(24+1)*12+1:i+1]

        wind_forecast = generate_wm_forecast(actuals['wind_gen'], i)

        pv_forecast = generate_retrospective_forecast(look_back_slice['pv_gen'],
                                                  minutes_per_period=5,
                                                  prediction_length_hours=24,
                                                 )

        forecast_df = pd.DataFrame({time_key : actuals_slice[time_key], 
                                    'wind_gen': wind_forecast,
                                    'pv_gen' : pv_forecast,
                                   })

        ## NOTE: Errors in load will tend to cancel each other
        ##       out, so we bias all the loads the same way
        #load_drift = generate_random_drift(len(actuals_slice),
        #                                   minutes_per_period=5,
        #                                   daily_expected_error=load_DA_error,
        #                                   random_seed=42+3*i+2,
        #                                  )
        ### loads are between 0 and 1, but could be above 1 in forecast
        #load_forecast = (actuals_slice[loads_key].T + load_drift).T
        ### overwrite values less than 0
        #load_forecast[ load_forecast < 0 ] = 0
        ## perfectly forecast load
        load_forecast = actuals_slice[loads_key]

        forecast_df = forecast_df.join(load_forecast)
        
        forecast_fn = os.path.join(out_dir, f'forecast_time_index_{i}.csv')

        forecast_df.to_csv(forecast_fn, index=False)
        forecast_pointers.write(f'{actuals[time_key][i]},{forecast_fn}\n')

    forecast_pointers.close()
