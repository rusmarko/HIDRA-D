import random
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from hidra_d.hidra_d import HIDRAD
from utils.dataset import Data
from utils.training import Training


class Config():
    def __init__(self):
        self.seed = 0

        self.data_path = '../data'

        self.tide_gauge_locaitons = [  # order: as they appear in ssh and tide tensors
            'Koper',
            # 'Ancona',
            # 'Ortona',
            # 'Ravenna',
            # 'Tremiti',
            # 'Vieste',
            # 'Neretva',
            # 'Venice',
            'Sobra',
            'Stari Grad',
            'Vela Luka',
        ]

        self.test_range = pd.to_datetime('2019-05-29'), pd.to_datetime('2021-01-04')

        self.lr = .00001
        self.epochs = 50

        self.batch_size = 128
        self.weight_decay = .001

        self.num_workers = 4
        self.device = torch.device('cuda:0')

        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)


if __name__ == '__main__':
    print('start:', datetime.now())

    config = Config()
    data = Data(config)
    net = HIDRAD(config.tide_gauge_locaitons, data.mask, data.latitudes, data.longitudes)

    training = Training(
        config,
        net=net,
        data=data
    )
    training.train()

    print('\nfinish:', datetime.now())
