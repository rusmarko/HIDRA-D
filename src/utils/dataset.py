from bisect import bisect_left as bisect

import pandas as pd
import torch
import yaml
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.dataloader import default_collate


def to_tensor(t):
    if len(t) == 0:
        return torch.tensor([[], []], dtype=torch.long)
    return torch.tensor(t, dtype=torch.long).T


class Train(Dataset):
    def __init__(self, data, valid_idx, norm, SLA_data, times):
        super(Train, self).__init__()

        self.valid_tgs = data['valid tgs']
        self.geophy = data['geophy']
        self.tide = data['tide']
        self.ssh = data['ssh']
        self.tide_gauge_order = data['tide gauge order']
        self.valid_idx = valid_idx
        self.norm = norm
        self.SLA_data = SLA_data
        self.times = times

        print(f'{len(self.valid_idx)} train instances.')

    def __len__(self):
        return len(self.valid_idx)

    def __getitem__(self, i):
        datai = self.valid_idx[i]

        geophy = self.geophy[datai - 72:datai + 72]

        ssh_in = torch.clone(self.ssh[:, datai - 72:datai])
        ssh_out = torch.clone(self.ssh[:, datai:datai + 72])
        tide = torch.clone(self.tide[:, datai - 72:datai + 72])

        valid_i = []
        for tgi, tg_name in enumerate(self.tide_gauge_order):
            if datai not in self.valid_tgs[tg_name]:
                ssh_in[tgi] = torch.nan
                tide[tgi] = torch.nan
                ssh_out[tgi] = torch.nan
            else:
                valid_i.append(tgi)
        if len(valid_i) > 2 and torch.rand(1).item() < .5:
            idx = torch.randperm(len(valid_i))
            start = int(torch.rand(1).item() * (len(valid_i) - 2)) + 2
            for i in range(start, len(valid_i)):
                tgi = valid_i[idx[i]]
                ssh_in[tgi] = torch.nan
                tide[tgi] = torch.nan

        # SLA
        time = self.times[datai]
        a = bisect(self.SLA_data, time, key=lambda x: x['time'])
        b = bisect(self.SLA_data, time + pd.to_timedelta(71, 'h'), key=lambda x: x['time'])
        sla_i = []
        sla_coef = torch.empty(2, b - a, dtype=torch.float32)
        sla = torch.empty(b - a, dtype=torch.float32)
        for j in range(a, b):
            s = self.SLA_data[j]
            sla_coef[0, j - a] = 1 - s['time'].minute / 60
            sla_coef[1, j - a] = s['time'].minute / 60
            sla[j - a] = s['sla']
            t = int((s['time'] - time).total_seconds() / 3600)
            assert 0 <= t < 71
            sla_i.append((t, s['y'], s['x']))
        sla_i = to_tensor(sla_i)
        sla = (sla - self.norm['sla']['mean']) / self.norm['sla']['std']
        sla_data = sla, sla_coef, sla_i

        return geophy, ssh_in, ssh_out, tide, sla_data


def collate_fn(batch):
    new_batch = []
    sla = []
    for b in batch:
        new_batch.append(b[:-1])
        sla.append(b[-1])
    return *default_collate(new_batch), sla


class Data:
    def __init__(self, config):
        data = torch.load(f'{config.data_path}/train.pth', weights_only=False)
        valid_tgs = data['valid tgs']
        valid_geophy = data['valid geophy']
        valid_tgs_union = set()
        for valid_tg in valid_tgs.values():
            valid_tgs_union.update(valid_tg)
        valid_idx = valid_geophy.intersection(valid_tgs_union)

        self.latitudes = data['latitudes']
        self.longitudes = data['longitudes']
        self.mask = data['mask']
        self.tide_gauge_grid_points = data['tide gauge grid points']

        with open('../data/normalization_parameters.yaml') as file:
            norm = yaml.safe_load(file)

        SLA_data = torch.load(f'../data/SLA data.pth', weights_only=False)
        SLA_data.sort(key=lambda x: x['time'])

        valid_train = set()
        for idx in valid_idx:
            time = data['times'][idx]
            if not (config.test_range[0] <= time <= config.test_range[1]):
                valid_train.add(idx)
        valid_train = sorted(list(valid_train))

        self.train_lister = Train(data, valid_train, norm, SLA_data, data['times'])
        self.train = DataLoader(self.train_lister, batch_size=config.batch_size, num_workers=config.num_workers,
                                pin_memory=True, drop_last=False, shuffle=True, collate_fn=collate_fn)
