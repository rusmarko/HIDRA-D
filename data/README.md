
### SLA data

During training and evaluation of HIDRA-D, SLA data is needed. The data is available through Copernicus Marine Service (CMEMS). For the evaluation,
transform SLA data into the format below and store the data in the file `SLA data.pth`. See `SLA data sample.pth` from [here](https://doi.org/10.5281/zenodo.15790578) for an example.

```
[
    {
        'time': time of SLA measurement in UTC.
        'sla': SLA value, sum of these variables in cm: 'sla_filtered', 'ocean_tide', 'dac', 'mdt'.
        'y': Latitude index of the grid point from 0 to 93 (inclusive). See `data/test.pth` for the latitudes. If multiple SLA measurements fall in the same grid point, take the average.
        'x': Longitude index of the grid point from 0 to 114 (inclusive). See `data/test.pth` for the longitudes. If multiple SLA measurements fall in the same grid point, take the average.
    },
    ...
]
```

### Structure of other files

- `train.pth`:
```
{
    'geophy': tensor of shape (M, 8, 9, 12), where M is number of time points, second dimension contains geophysical data, last two are spatial dimensions. Standardized.
    'ssh': tensor of shape (N, M), where N is number of locations. Standardized.
    'tide': tensor of shape (N, M), standardized.
    'times': list of time points in UTC, size M
    'valid geophy': set of indices of valid geophysical data (with no NANs and consequent times)
    'valid tgs': {
        location: set of indices of valid tide gauge data (with no NANs in past measurements, tide defined)
    },
    'tide gauge order': list of locations, as they appear in 'ssh' and 'tide'
    'tide gauge grid points': {
        location: {
            'y': Latitude index of the grid point from 0 to 93 (inclusive).
            'x': Longitude index of the grid point from 0 to 114 (inclusive).
        },
        ...
    },
    'mask': mask of the Adriatic,
    'latitudes': latitudes of the output of HIDRA-D,
    'longitudes': longitudes of the output of HIDRA-D,
}
```

- `test.pth`:
```
{
    'mask': mask of the Adriatic,
    'latitudes': latitudes of the output of HIDRA-D,
    'longitudes': longitudes of the output of HIDRA-D,
    'data': {
        prediction time in UTC: {
            'geophy': tensor of shape (50, 144, 8, 9, 12), where 50 is number of ensemble members, 144 is number of time points (72 before and 72 after the prediction point), third dimension contains geophysical data, last two are spatial dimensions. Standardized.
            'sea level': {
                location: {
                    'ssh': tensor of shape 72, standardized,
                    'tide': tensor of shape 144, standardized
                },
                ...
            }
        },
        ...
    }
}
```

- `dense_predictions.pth`:
```
[
    time: tensor of shape (72, 94, 115), dense forecast, mean of all 50 ensemble members, not standardized, in cm.
    ...
]
```


### Adding New Locations

To add new locations, you will need to change the following things:

1. Change `tide_gauge_locaitons` in `train.py` and `test.py` to include the new location.
2. Add data to `train.pth`: `ssh` and `tide` should be updated with new location data, as also `valid tgs`, `tide gauge order` and `tide gauge grid points`.
3. Add data to `test.pth`: change `ssh` and `tide` for the new location.
