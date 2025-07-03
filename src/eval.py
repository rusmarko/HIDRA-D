import math
from bisect import bisect_left as bisect

import pandas as pd
import torch
import yaml

predictions = torch.load(f'../data/dense_predictions.pth', weights_only=False)

SLA_data = torch.load(f'../data/SLA data.pth', weights_only=False)
SLA_data.sort(key=lambda x: x['time'])

with open('../data/normalization_parameters.yaml') as file:
    norm = yaml.safe_load(file)

sla_mae_sum = sla_mae_n = 0
sla_rmse_sum = 0
sla_bias_sum = 0


def to_tensor(t):
    if len(t) == 0:
        return torch.tensor([[], []], dtype=torch.long)
    return torch.tensor(t, dtype=torch.long).T


for time in predictions:
    dense_prediction = predictions[time]

    # getting sla data
    a = bisect(SLA_data, time, key=lambda x: x['time'])
    b = bisect(SLA_data, time + pd.to_timedelta(71, 'h'), key=lambda x: x['time'])
    sla_i = []
    sla_coef = torch.empty(2, b - a, dtype=torch.float32)
    sla = torch.empty(b - a, dtype=torch.float32)
    for j in range(a, b):
        s = SLA_data[j]
        sla_coef[0, j - a] = 1 - s['time'].minute / 60
        sla_coef[1, j - a] = s['time'].minute / 60
        sla[j - a] = s['sla']
        t = int((s['time'] - time).total_seconds() / 3600)
        assert 0 <= t < 71
        sla_i.append((t, s['y'], s['x']))
    sla_i = to_tensor(sla_i)

    # removing shift
    sla -= norm['sla']['mean']

    if len(sla) == 0:
        continue

    # interpolating the prediction to the time of SLA measurement
    interpolated = dense_prediction[sla_i[0], sla_i[1], sla_i[2]] * sla_coef[0] + \
                   dense_prediction[sla_i[0] + 1, sla_i[1], sla_i[2]] * sla_coef[1]

    d = interpolated - sla
    sla_mae_n += sla.shape[0]
    sla_mae_sum += torch.sum(torch.abs(d)).item()
    sla_rmse_sum += torch.sum(torch.square(d)).item()
    sla_bias_sum += torch.sum(d).item()

print('scores on SLA data:')
print('number of points:', sla_mae_n)
print(f'MAE: {str(sla_mae_sum / sla_mae_n)}')
print(f'rmse: {str(math.sqrt(sla_rmse_sum / sla_mae_n))}')
print(f'bias: {str(sla_bias_sum / sla_mae_n)}')
