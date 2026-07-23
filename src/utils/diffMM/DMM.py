from utils.dataset import RecDataset
import numpy as np
from scipy.sparse import coo_matrix
import scipy.sparse as sp
import torch
from torch import nn
import torch.utils.data as data
import torch.utils.data as dataloader
from logging import getLogger
import torch.nn.functional as F
import math


class DMM:
    def __init__(self, train, config):
        self.user_num = train.user_num
        self.item_num = train.item_num
        self.train = self.toMat(train)

        self.config = config
        self.batch = self.config['diffBatch']
        self.noise_scale = self.config['noise_scale']
        self.noise_min = self.config['noise_min']
        self.noise_max = self.config['noise_max']
        self.steps = self.config['steps']
        self.dims = self.config['dims']
        self.d_emb_size = self.config['d_emb_size']
        self.norm = self.config['norm']
        self.lr = self.config['lr']
        self.sampling_steps = self.config['sampling_steps']
        self.sampling_noise = self.config['sampling_noise']
        self.rebuild_k = self.config['rebuild_k']
        self.keepRate = self.config['keepRate']

        self.edgeDropper = SpAdjDropEdge(self.keepRate)
        self.LoadData()
        # self.UIMatrix = self.trainDiffEpoch()

    def LoadData(self):
        self.diffusionData = DiffusionData(torch.FloatTensor(self.train.A))
        self.diffusionLoader = dataloader.DataLoader(self.diffusionData, batch_size=self.batch, shuffle=True, num_workers=0)
        self.diffusion_model = GaussianDiffusion(self.noise_scale, self.noise_min, self.noise_max, self.steps).cuda()
        # 初始化图像去噪模型
        out_dims = eval(self.dims) + [self.item_num]  # [1000, 7050]
        in_dims = out_dims[::-1]  # [7050, 1000]
        self.denoise_model = Denoise(in_dims, out_dims, self.d_emb_size, norm=self.norm).cuda()
        self.denoise_opt = torch.optim.Adam(self.denoise_model.parameters(), lr=self.lr, weight_decay=0)

    def toMat(self, npData):
        np_array = npData.df.to_numpy()[:, [0, 1]]
        # 提取用户 ID 和物品 ID
        user_ids = np_array[:, 0]
        item_ids = np_array[:, 1]
        # 生成 COO 格式的稀疏矩阵
        # 行索引（用户ID），列索引（物品ID），值（交互的值，例如购买=1）
        values = np.ones_like(user_ids, dtype=float)  # 假设交互的值是 1（可以根据需要修改）
        # 创建 COO 格式的稀疏矩阵
        interaction_matrix_coo = sp.coo_matrix((values, (user_ids, item_ids)), shape=(self.user_num, self.item_num))
        return interaction_matrix_coo


    def normalizeAdj(self, mat):
        degree = np.array(mat.sum(axis=-1))
        dInvSqrt = np.reshape(np.power(degree, -0.5), [-1])
        dInvSqrt[np.isinf(dInvSqrt)] = 0.0
        dInvSqrtMat = sp.diags(dInvSqrt)
        return mat.dot(dInvSqrtMat).transpose().dot(dInvSqrtMat).tocoo()


    def buildUIMatrix(self, u_list, i_list, edge_list):
        mat = coo_matrix((edge_list, (u_list, i_list)), shape=(self.user_num, self.item_num), dtype=np.float32)
        a = sp.csr_matrix((self.user_num, self.user_num))
        b = sp.csr_matrix((self.item_num, self.item_num))

        mat = sp.vstack([sp.hstack([a, mat]), sp.hstack([mat.transpose(), b])])
        mat = (mat != 0) * 1.0
        mat = (mat + sp.eye(mat.shape[0])) * 1.0
        mat = self.normalizeAdj(mat)
        idxs = torch.from_numpy(np.vstack([mat.row, mat.col]).astype(np.int64))
        vals = torch.from_numpy(mat.data.astype(np.float32))
        shape = torch.Size(mat.shape)

        return torch.sparse.FloatTensor(idxs, vals, shape).cuda()


    def trainDiffEpoch(self):
        logger = getLogger()
        epDiLoss = 0
        diffusionLoader = self.diffusionLoader
        for i, batch in enumerate(diffusionLoader):
            batch_item, batch_index = batch
            batch_item, batch_index = batch_item.cuda(), batch_index.cuda()
            self.denoise_opt.zero_grad()
            diff_loss = self.diffusion_model.training_losses(self.denoise_model, batch_item)
            loss = diff_loss.mean()
            # logger.info('Diffusion Step {}/{} , loss : {}'.format(i, diffusionLoader.dataset.__len__() // self.batch, loss))
            loss.backward()
            self.denoise_opt.step()
        logger.info('Start to re-build UI matrix')

        with torch.no_grad():
            u_list = []
            i_list = []
            edge_list = []
            for _, batch in enumerate(diffusionLoader):
                batch_item, batch_index = batch
                batch_item, batch_index = batch_item.cuda(), batch_index.cuda()
                denoised_batch = self.diffusion_model.p_sample(self.denoise_model, batch_item, self.sampling_steps, self.sampling_noise)
                top_item, indices_ = torch.topk(denoised_batch, k=self.rebuild_k)
                for i in range(batch_index.shape[0]):
                    for j in range(indices_[i].shape[0]):
                        u_list.append(int(batch_index[i].cpu().numpy()))
                        i_list.append(int(indices_[i][j].cpu().numpy()))
                        edge_list.append(1.0)
            u_list = np.array(u_list)
            i_list = np.array(i_list)
            edge_list = np.array(edge_list)
            self.UI_matrix = self.buildUIMatrix(u_list, i_list, edge_list)
        logger.info('UI matrix built!')
        return self.edgeDropper(self.UI_matrix)


class TrnData(data.Dataset):
    def __init__(self, coomat, item_num):
        self.rows = coomat.row
        self.cols = coomat.col
        self.dokmat = coomat.todok()
        self.negs = np.zeros(len(self.rows)).astype(np.int32)
        self.item_num = item_num

    def negSampling(self):
        for i in range(len(self.rows)):
            u = self.rows[i]
            while True:
                iNeg = np.random.randint(self.item_num)
                if (u, iNeg) not in self.dokmat:
                    break
            self.negs[i] = iNeg

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx], self.cols[idx], self.negs[idx]


class TstData(data.Dataset):
    def __init__(self, coomat, trnMat):
        # 将训练的稀疏矩阵压缩成csr矩阵
        self.csrmat = (trnMat.tocsr() != 0) * 1.0
        # 用于存储每个用户在测试数据中的位置（即测试数据中该用户所对应的项目）
        tstLocs = [None] * coomat.shape[0]
        # 存储测试数据中出现的所有用户的索引
        tstUsrs = set()
        for i in range(len(coomat.data)):
            row = coomat.row[i]
            col = coomat.col[i]
            if tstLocs[row] is None:
                tstLocs[row] = list()
            # 	将每个用户的所有测试项目加入
            tstLocs[row].append(col)
            # 加入所有用户的索引
            tstUsrs.add(row)
        tstUsrs = np.array(list(tstUsrs))
        self.tstUsrs = tstUsrs
        self.tstLocs = tstLocs

    def __len__(self):
        return len(self.tstUsrs)

    def __getitem__(self, idx):
        return self.tstUsrs[idx], np.reshape(self.csrmat[self.tstUsrs[idx]].toarray(), [-1])


class DiffusionData(data.Dataset):
    def __init__(self, data):
        self.data = data

    def __getitem__(self, index):
        item = self.data[index]
        return item, index

    def __len__(self):
        return len(self.data)


class GaussianDiffusion(nn.Module):
    def __init__(self, noise_scale, noise_min, noise_max, steps, beta_fixed=True):
        super(GaussianDiffusion, self).__init__()
        # 0.1\0.0001\0.02\5
        self.noise_scale = noise_scale
        self.noise_min = noise_min
        self.noise_max = noise_max
        self.steps = steps

        if noise_scale != 0:
            self.betas = torch.tensor(self.get_betas(), dtype=torch.float64).cuda()
            if beta_fixed:
                self.betas[0] = 0.0001
            self.calculate_for_diffusion()

    # 计算并返回每个时间步长的噪声变化率。
    def get_betas(self):
        # 分别是噪声方差的起始和结束值
        start = self.noise_scale * self.noise_min  # 1e-05
        end = self.noise_scale * self.noise_max  # 0.002
        # 等间隔序列在（1e-05，0.002）之间
        variance = np.linspace(start, end, self.steps, dtype=np.float64)
        # 通常表示每一步的“存留率”，即没有噪声的部分。
        alpha_bar = 1 - variance
        betas = []
        betas.append(1 - alpha_bar[0])
        # 确保噪声的变化率不会超过0.999
        for i in range(1, self.steps):
            betas.append(min(1 - alpha_bar[i] / alpha_bar[i - 1], 0.999))
        return np.array(betas)

    # 计算与扩散过程相关的多个重要参数，包括累积乘积、后验方差和其他相关量，这些参数在训练和推理阶段都可能会用到。
    def calculate_for_diffusion(self):
        alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(alphas, axis=0).cuda()
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]).cuda(), self.alphas_cumprod[:-1]]).cuda()
        self.alphas_cumprod_next = torch.cat([self.alphas_cumprod[1:], torch.tensor([0.0]).cuda()]).cuda()

        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = torch.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1)

        self.posterior_variance = (
                self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_log_variance_clipped = torch.log(
            torch.cat([self.posterior_variance[1].unsqueeze(0), self.posterior_variance[1:]]))
        self.posterior_mean_coef1 = (self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod))
        self.posterior_mean_coef2 = (
                (1.0 - self.alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - self.alphas_cumprod))

    def p_sample(self, model, x_start, steps, sampling_noise=False):
        if steps == 0:
            x_t = x_start
        else:
            t = torch.tensor([steps - 1] * x_start.shape[0]).cuda()
            x_t = self.q_sample(x_start, t)
        indices = list(range(self.steps))[::-1]

        for i in indices:
            t = torch.tensor([i] * x_t.shape[0]).cuda()
            model_mean, model_log_variance = self.p_mean_variance(model, x_t, t)
            if sampling_noise:
                noise = torch.randn_like(x_t)
                nonzero_mask = ((t != 0).float().view(-1, *([1] * (len(x_t.shape) - 1))))
                x_t = model_mean + nonzero_mask * torch.exp(0.5 * model_log_variance) * noise
            else:
                x_t = model_mean
        return x_t

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        return (self._extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
                self._extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise)

    def _extract_into_tensor(self, arr, timesteps, broadcast_shape):
        arr = arr.cuda()
        res = arr[timesteps].float()
        while len(res.shape) < len(broadcast_shape):
            res = res[..., None]
        return res.expand(broadcast_shape)

    def p_mean_variance(self, model, x, t):
        model_output = model(x, t, False)

        model_variance = self.posterior_variance
        model_log_variance = self.posterior_log_variance_clipped

        model_variance = self._extract_into_tensor(model_variance, t, x.shape)
        model_log_variance = self._extract_into_tensor(model_log_variance, t, x.shape)

        model_mean = (self._extract_into_tensor(self.posterior_mean_coef1, t,
                                                x.shape) * model_output + self._extract_into_tensor(
            self.posterior_mean_coef2, t, x.shape) * x)

        return model_mean, model_log_variance

    def training_losses(self, model, x_start):
        # self.denoise_model_image, batch_item, iEmbeds, batch_index, image_feats
        batch_size = x_start.size(0)  # 1024

        # 该批次样本随机到的时间步[0-5）形状为[1024]
        ts = torch.randint(0, self.steps, (batch_size,)).long().cuda()
        # 随即噪声的生成，其中的元素是从标准正态分布N(0,1)中随机采样的数值
        noise = torch.randn_like(x_start)
        if self.noise_scale != 0:
            x_t = self.q_sample(x_start, ts, noise)
        else:
            x_t = x_start
        model_output = model(x_t, ts)

        # 每个维度的MSE均值
        mse = self.mean_flat((x_start - model_output) ** 2)
        weight = self.SNR(ts - 1) - self.SNR(ts)
        # [1024]
        weight = torch.where((ts == 0), 1.0, weight)
        diff_loss = weight * mse

        return diff_loss

    def mean_flat(self, tensor):
        return tensor.mean(dim=list(range(1, len(tensor.shape))))

    def SNR(self, t):
        self.alphas_cumprod = self.alphas_cumprod.cuda()
        return self.alphas_cumprod[t] / (1 - self.alphas_cumprod[t])


class Denoise(nn.Module):
    def __init__(self, in_dims, out_dims, emb_size, norm=False, dropout=0.5):
        super(Denoise, self).__init__()
        self.in_dims = in_dims
        self.out_dims = out_dims
        self.time_emb_dim = emb_size
        self.norm = norm
        self.emb_layer = nn.Linear(self.time_emb_dim, self.time_emb_dim)
        in_dims_temp = [self.in_dims[0] + self.time_emb_dim] + self.in_dims[1:]
        out_dims_temp = self.out_dims
        self.in_layers = nn.ModuleList(
            [nn.Linear(d_in, d_out) for d_in, d_out in zip(in_dims_temp[:-1], in_dims_temp[1:])])
        self.out_layers = nn.ModuleList(
            [nn.Linear(d_in, d_out) for d_in, d_out in zip(out_dims_temp[:-1], out_dims_temp[1:])])
        self.drop = nn.Dropout(0.5)
        self.init_weights()

    def init_weights(self):
        for layer in self.in_layers:
            size = layer.weight.size()  # [1000, 7060]
            std = np.sqrt(2.0 / (size[0] + size[1]))
            layer.weight.data.normal_(0.0, std)
            layer.bias.data.normal_(0.0, 0.001)

        for layer in self.out_layers:
            size = layer.weight.size()  # [7050, 1000]
            std = np.sqrt(2.0 / (size[0] + size[1]))
            layer.weight.data.normal_(0.0, std)
            layer.bias.data.normal_(0.0, 0.001)
        size = self.emb_layer.weight.size()
        std = np.sqrt(2.0 / (size[0] + size[1]))
        self.emb_layer.weight.data.normal_(0.0, std)
        self.emb_layer.bias.data.normal_(0.0, 0.001)


    def forward(self, x, timesteps, mess_dropout=True):
        freqs = torch.exp(-math.log(10000) * torch.arange(start=0, end=self.time_emb_dim // 2, dtype=torch.float32) / (
                self.time_emb_dim // 2)).cuda()
        temp = timesteps[:, None].float() * freqs[None]
        time_emb = torch.cat([torch.cos(temp), torch.sin(temp)], dim=-1)
        if self.time_emb_dim % 2:
            time_emb = torch.cat([time_emb, torch.zeros_like(time_emb[:, :1])], dim=-1)
        emb = self.emb_layer(time_emb)
        if self.norm:
            x = F.normalize(x)
        if mess_dropout:
            x = self.drop(x)
        h = torch.cat([x, emb], dim=-1)
        for i, layer in enumerate(self.in_layers):
            h = layer(h)
            h = torch.tanh(h)
        for i, layer in enumerate(self.out_layers):
            h = layer(h)
            if i != len(self.out_layers) - 1:
                h = torch.tanh(h)
        return h


class SpAdjDropEdge(nn.Module):
    def __init__(self, keepRate):
        super(SpAdjDropEdge, self).__init__()
        self.keepRate = keepRate

    def forward(self, adj):
        vals = adj._values()
        idxs = adj._indices()
        edgeNum = vals.size()
        mask = ((torch.rand(edgeNum) + self.keepRate).floor()).type(torch.bool)

        newVals = vals[mask] / self.keepRate
        newIdxs = idxs[:, mask]

        return torch.sparse.FloatTensor(newIdxs, newVals, adj.shape)
