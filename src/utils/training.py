import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm


class Training:
    def __init__(self, config, net, data):
        self.config = config
        self.net = net
        self.data = data

        self.lr = config.lr

        self.optimizer = optim.AdamW(self.net.parameters(), lr=self.config.lr, weight_decay=self.config.weight_decay)

    def train(self):
        print('Training started.')
        self.net = self.net.to(self.config.device)
        self.net.train()
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.config.epochs, eta_min=self.config.lr / 100)

        for epoch in tqdm(range(self.config.epochs)):
            for data in self.data.train:
                geophy, ssh_in, ssh_out, tide, sla_data = data
                geophy = geophy.to(self.config.device)
                ssh_in = ssh_in.to(self.config.device)
                ssh_out = ssh_out.to(self.config.device)
                tide = tide.to(self.config.device)
                for i in range(len(sla_data)):
                    sla_data[i] = [x.to(self.config.device) for x in sla_data[i]]

                h, ssh_pred = self.net(ssh_in, tide, geophy)

                # loss 1
                ssh_mask = ~torch.isnan(ssh_out)
                ssh_out[~ssh_mask] = 0
                loss_1 = torch.mean(torch.square(ssh_out - ssh_pred)[ssh_mask])

                # loss 2
                loss_2 = torch.tensor(0, dtype=torch.float32, device=h.device)
                ssh_pred_filled = ssh_pred.detach().clone()
                ssh_pred_filled[ssh_mask] = ssh_out[ssh_mask]
                for i, tg in enumerate(self.config.tide_gauge_locaitons):
                    tg_y = self.data.tide_gauge_grid_points[tg]['y']
                    tg_x = self.data.tide_gauge_grid_points[tg]['x']
                    d = h[:, :, tg_y, tg_x] - (ssh_pred_filled[:, i] + self.net.tg_shifts[tg])
                    loss_2 += torch.sum(torch.square(d))
                loss_2 /= len(self.config.tide_gauge_locaitons) * h.shape[0] * h.shape[1]

                # loss 3
                loss_3 = torch.tensor(0, dtype=torch.float32, device=self.config.device)
                n_sla = 0
                for i, (sla, sla_coef, sla_i) in enumerate(sla_data):
                    if sla.shape[0] == 0:
                        continue
                    interpolated = h[i, sla_i[0], sla_i[1], sla_i[2]] * sla_coef[0] + \
                                   h[i, sla_i[0] + 1, sla_i[1], sla_i[2]] * sla_coef[1]
                    d = interpolated - sla
                    loss_3 += torch.sum(torch.square(d))
                    n_sla += sla.shape[0]
                if n_sla > 0:
                    loss_3 /= n_sla

                loss = 100 * loss_1 + 1 * loss_2 + 1 * loss_3

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            scheduler.step()

        torch.save(self.net.state_dict(), f'{self.config.data_path}/HIDRAD_parameters.pth')
        print('Model weights saved to the data folder.')
