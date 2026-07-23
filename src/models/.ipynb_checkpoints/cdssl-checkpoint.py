# coding: utf-8

import os
import pickle
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from common.abstract_recommender import GeneralRecommender


class CDSSL(GeneralRecommender):
    def __init__(self, config, dataset):
        super(CDSSL, self).__init__(config, dataset)

        self.embedding_dim = config['embedding_size']
        self.feat_embed_dim = config['feat_embed_dim']
        self.n_mm_layer = config['n_mm_layers']
        self.n_ui_layers = config['n_ui_layers']
        self.reg_weight = config['reg_weight']
        self.ssl_reg = config['ssl_reg']
        self.knn_k = config['knn_k']
        self.k = config['k']
        self.mm_image_weight = config['mm_image_weight']
        self.temp = config['temp']
        self.dropout = config['dropout']

        self.n_nodes = self.n_users + self.n_items
        self.interaction_matrix = dataset.inter_matrix(form='coo').astype(np.float32)
        self.adj = self.scipy_matrix_to_sparse_tenser(self.interaction_matrix, torch.Size((self.n_users, self.n_items)))

        self.num_inters, self.norm_adj = self.get_norm_adj_mat()
        self.num_inters = torch.FloatTensor(1.0 / (self.num_inters + 1e-7)).to(self.device)

        self.user_embedding = nn.Embedding(self.n_users, self.embedding_dim)
        self.item_id_embedding = nn.Embedding(self.n_items, self.embedding_dim)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_id_embedding.weight)

        if self.v_feat is not None:
            self.image_embedding = nn.Embedding.from_pretrained(self.v_feat, freeze=True)
            self.item_image_trs = nn.Parameter(
                nn.init.xavier_uniform_(torch.zeros(self.v_feat.shape[1], self.feat_embed_dim)))
        if self.t_feat is not None:
            self.text_embedding = nn.Embedding.from_pretrained(self.t_feat, freeze=True)
            self.item_text_trs = nn.Parameter(
                nn.init.xavier_uniform_(torch.zeros(self.t_feat.shape[1], self.feat_embed_dim)))

        self.dataset_path = os.path.abspath(config['data_path'] + config['dataset'])
        self.user_aggr_mode = 'softmax'
        self.user_graph_dict = np.load(os.path.join(self.dataset_path, config['user_graph_dict_file']), allow_pickle=True).item()
        mm_adj_file = os.path.join(self.dataset_path, 'mm_adj_{}.pt'.format(self.knn_k))
        if os.path.exists(mm_adj_file):
            self.mm_adj = torch.load(mm_adj_file)
        else:
            if self.v_feat is not None:
                indices, image_adj = self.get_knn_adj_mat(self.image_embedding.weight.detach())  # detach()表示无需更新
                self.mm_adj = image_adj
            if self.t_feat is not None:
                indices, text_adj = self.get_knn_adj_mat(self.text_embedding.weight.detach())
                self.mm_adj = text_adj
            if self.v_feat is not None and self.t_feat is not None:
                self.mm_adj = self.mm_image_weight * image_adj + (1.0 - self.mm_image_weight) * text_adj
                del text_adj
                del image_adj
            torch.save(self.mm_adj, mm_adj_file)

        self.edge_indices, self.edge_values = self.get_edge_info()
        self.edge_indices, self.edge_values = self.edge_indices.to(self.device), self.edge_values.to(self.device)
        self.edge_full_indices = torch.arange(self.edge_values.size(0)).to(self.device)

        self.get_simi_mat()

    def get_edge_info(self):
        rows = torch.from_numpy(self.interaction_matrix.row)
        cols = torch.from_numpy(self.interaction_matrix.col)
        edges = torch.stack([rows, cols]).type(torch.LongTensor)
        # edge normalized values
        values = self._normalize_adj_m(edges, torch.Size((self.n_users, self.n_items)))
        return edges, values

    def _normalize_adj_m(self, indices, adj_size):
        adj = torch.sparse.FloatTensor(indices, torch.ones_like(indices[0]), adj_size)
        row_sum = 1e-7 + torch.sparse.sum(adj, -1).to_dense()
        col_sum = 1e-7 + torch.sparse.sum(adj.t(), -1).to_dense()
        r_inv_sqrt = torch.pow(row_sum, -0.5)
        rows_inv_sqrt = r_inv_sqrt[indices[0]]
        c_inv_sqrt = torch.pow(col_sum, -0.5)
        cols_inv_sqrt = c_inv_sqrt[indices[1]]
        values = rows_inv_sqrt * cols_inv_sqrt
        return values

    def get_simi_mat(self):
        if os.path.exists(os.path.join(self.dataset_path, 'cd_u.pt')) and os.path.exists(os.path.join(self.dataset_path, 'cd_i.pt')):
            self.usim = torch.load(os.path.join(self.dataset_path, 'cd_u.pt')).to(self.device)
            self.isim = torch.load(os.path.join(self.dataset_path, 'cd_i.pt')).to(self.device)
        else:
            # 原始计算逻辑
            norm_adj = self.norm_adj.coalesce()
            rows, cols = norm_adj.indices()
            vals = norm_adj.values()
            mask = (rows < self.n_users) & (cols >= self.n_users)
            ui_rows = rows[mask]
            ui_cols = cols[mask] - self.n_users
            ui_vals = vals[mask]
            ui = torch.sparse_coo_tensor(
                torch.stack([ui_rows, ui_cols]),
                ui_vals,
                size=(self.n_users, self.n_items),
                device=self.device
            )
            # ui = self.norm_adj.to_dense()[:self.n_users, -self.n_items:]
            iu = ui.t()
            self.isim = torch.matmul(iu, ui)
            self.usim = torch.matmul(ui, iu)
            torch.save(self.usim, os.path.join(self.dataset_path, 'cd_u.pt'))
            torch.save(self.isim, os.path.join(self.dataset_path, 'cd_i.pt'))
            del ui, iu


    def scipy_matrix_to_sparse_tenser(self, matrix, shape):
        row = matrix.row
        col = matrix.col
        i = torch.LongTensor(np.array([row, col]))
        data = torch.FloatTensor(matrix.data)
        return torch.sparse.FloatTensor(i, data, shape).to(self.device)

    def get_knn_adj_mat(self, mm_embeddings):
        context_norm = mm_embeddings.div(torch.norm(mm_embeddings, p=2, dim=-1, keepdim=True))
        sim = torch.mm(context_norm, context_norm.transpose(1, 0))
        _, knn_ind = torch.topk(sim, self.knn_k, dim=-1)
        adj_size = sim.size()
        del sim
        # construct sparse adj
        indices0 = torch.arange(knn_ind.shape[0]).to(self.device)
        indices0 = torch.unsqueeze(indices0, 1)
        indices0 = indices0.expand(-1, self.knn_k)
        indices = torch.stack((torch.flatten(indices0), torch.flatten(knn_ind)), 0)
        # norm
        return indices, self.compute_normalized_laplacian(indices, adj_size)

    def compute_normalized_laplacian(self, indices, adj_size):
        adj = torch.sparse.FloatTensor(indices, torch.ones_like(indices[0]), adj_size)
        row_sum = 1e-7 + torch.sparse.sum(adj, -1).to_dense()
        r_inv_sqrt = torch.pow(row_sum, -0.5)
        rows_inv_sqrt = r_inv_sqrt[indices[0]]
        cols_inv_sqrt = r_inv_sqrt[indices[1]]
        values = rows_inv_sqrt * cols_inv_sqrt
        return torch.sparse.FloatTensor(indices, values, adj_size)

    def get_norm_adj_mat(self):
        A = sp.dok_matrix((self.n_nodes, self.n_nodes), dtype=np.float32)
        inter_M = self.interaction_matrix
        inter_M_t = self.interaction_matrix.transpose()
        data_dict = dict(zip(zip(inter_M.row, inter_M.col + self.n_users), [1] * inter_M.nnz))
        data_dict.update(dict(zip(zip(inter_M_t.row + self.n_users, inter_M_t.col), [1] * inter_M_t.nnz)))
        A._update(data_dict)
        sumArr = (A > 0).sum(axis=1)
        diag = np.array(sumArr.flatten())[0] + 1e-7
        diag = np.power(diag, -0.5)
        D = sp.diags(diag)
        L = D * A * D
        L = sp.coo_matrix(L)
        return sumArr, self.scipy_matrix_to_sparse_tenser(L, torch.Size((self.n_nodes, self.n_nodes)))

    def cge(self):
        user = self.user_embedding.weight
        item = self.item_id_embedding.weight

        user = torch.matmul(self.usim, user)
        item = torch.matmul(self.isim, item)
        #
        ego_embeddings = torch.cat((user, item), dim=0)  # [N, d]
        # ===== cosine-based node enhancement =====
#         ego_norm = F.normalize(ego_embeddings, p=2, dim=1)
#         cos_sim = torch.matmul(ego_norm, ego_norm.t())  # [N, N]
# #         行归一化，防止数值爆炸
#         cos_sim = torch.softmax(cos_sim, dim=1)
# #         余弦相似度增强
#         ego_embeddings = torch.matmul(cos_sim, ego_embeddings)

        cge_embs = [ego_embeddings]
        for _ in range(self.n_ui_layers):
            ego_embeddings = torch.sparse.mm(self.norm_adj, ego_embeddings)
            cge_embs += [ego_embeddings]
        cge_embs = torch.stack(cge_embs, dim=1)
        cge_embs = cge_embs.mean(dim=1, keepdim=False)
        return cge_embs

    def mge(self, str='v'):
        if str == 'v':
            item_feats = torch.mm(self.image_embedding.weight, self.item_image_trs)
        elif str == 't':
            item_feats = torch.mm(self.text_embedding.weight, self.item_text_trs)
        user_feats = torch.sparse.mm(self.adj, item_feats) * self.num_inters[:self.n_users]
        item_feats = torch.sparse.mm(self.mm_adj, item_feats)
        mge_feats = torch.concat([user_feats, item_feats], dim=0)
        for _ in range(self.n_mm_layer):
            mge_feats = torch.sparse.mm(self.norm_adj, mge_feats)
        return mge_feats

    def pre_epoch_processing(self, diff_UIMat):
        self.epoch_user_graph, self.user_weight_matrix = self.topk_sample(self.k)
        self.user_weight_matrix = self.user_weight_matrix.to(self.device)
        self.diff_UIMat = diff_UIMat

        # dropoutTEST=====================
#         drop_mask = torch.rand(self.n_items, device=self.device) > self.dropout
#         keep = drop_mask.nonzero(as_tuple=False).squeeze(1)

#         # 只保留指向被保留 item 的边
#         src, dst = self.edge_indices
#         mask = torch.isin(dst, keep)

#         keep_indices = self.edge_indices[:, mask].clone()
#         keep_values  = self.edge_values[mask]

#         keep_indices[1] += self.n_users

#         self.masked_adj = torch.sparse.FloatTensor(
#             keep_indices,
#             keep_values,
#             self.norm_adj.shape
#         ).to(self.device)

    def topk_sample(self, k):
        user_graph_index = []
        count_num = 0
        user_weight_matrix = torch.zeros(len(self.user_graph_dict), k)
        tasike = []
        for i in range(k):
            tasike.append(0)
        for i in range(len(self.user_graph_dict)):
            if len(self.user_graph_dict[i][0]) < k:
                count_num += 1
                if len(self.user_graph_dict[i][0]) == 0:
                    user_graph_index.append(tasike)
                    continue
                user_graph_sample = self.user_graph_dict[i][0][:k]
                user_graph_weight = self.user_graph_dict[i][1][:k]
                while len(user_graph_sample) < k:
                    rand_index = np.random.randint(0, len(user_graph_sample))
                    user_graph_sample.append(user_graph_sample[rand_index])
                    user_graph_weight.append(user_graph_weight[rand_index])
                user_graph_index.append(user_graph_sample)
                if self.user_aggr_mode == 'softmax':
                    user_weight_matrix[i] = F.softmax(torch.tensor(user_graph_weight), dim=0)  # softmax
                if self.user_aggr_mode == 'mean':
                    user_weight_matrix[i] = torch.ones(k) / k  # mean
                continue
            user_graph_sample = self.user_graph_dict[i][0][:k]
            user_graph_weight = self.user_graph_dict[i][1][:k]
            if self.user_aggr_mode == 'softmax':
                user_weight_matrix[i] = F.softmax(torch.tensor(user_graph_weight), dim=0)  # softmax
            if self.user_aggr_mode == 'mean':
                user_weight_matrix[i] = torch.ones(k) / k  # mean
            user_graph_index.append(user_graph_sample)
        return user_graph_index, user_weight_matrix

    def forward(self):
        cge_embs = self.cge()
        if self.v_feat is not None and self.t_feat is not None:
            v_feats = self.mge('v')
            t_feats = self.mge('t')
            mge_embs = F.normalize(v_feats) + F.normalize(t_feats)
            lge_embs = cge_embs + mge_embs
            all_embs = lge_embs
        u_embs, i_embs = torch.split(all_embs, [self.n_users, self.n_items], dim=0)
        return u_embs, i_embs

    def bpr_loss(self, users, pos_items, neg_items):
        pos_scores = torch.sum(torch.mul(users, pos_items), dim=1)
        neg_scores = torch.sum(torch.mul(users, neg_items), dim=1)
        bpr_loss = -torch.mean(F.logsigmoid(pos_scores - neg_scores))
        return bpr_loss

    def reg_loss(self, *embs):
        reg_loss = 0
        for emb in embs:
            reg_loss += torch.norm(emb, p=2)
        reg_loss /= embs[-1].shape[0]
        return reg_loss

    def ClModel(self, users, items):
        ego = torch.cat((self.user_embedding.weight, self.item_id_embedding.weight), dim=0)
        ori = torch.sparse.mm(self.norm_adj, ego)
        user1, item1 = ori[:self.n_users], ori[self.n_users:]

        image_feats = torch.mm(self.image_embedding.weight, self.item_image_trs)
        text_feats = torch.mm(self.text_embedding.weight, self.item_text_trs)
        user_img_feats = torch.sparse.mm(self.adj, image_feats) * self.num_inters[:self.n_users]
        user_txt_feats = torch.sparse.mm(self.adj, text_feats) * self.num_inters[:self.n_users]
        image = torch.cat((user_img_feats, image_feats), dim=0)
        text = torch.cat((user_txt_feats, text_feats), dim=0)
        # diff
        diff_image = torch.sparse.mm(self.diff_UIMat, image)
        diff_text = torch.sparse.mm(self.diff_UIMat, text)
        # dropout
        # diff_image = torch.sparse.mm(self.masked_adj, image)
        # diff_text = torch.sparse.mm(self.masked_adj, text)
        # basic
        # diff_image = torch.sparse.mm(self.norm_adj, image)
        # diff_text = torch.sparse.mm(self.norm_adj, text)

        user2, item2 = diff_image[:self.n_users], diff_image[self.n_users:]
        user3, item3 = diff_text[:self.n_users], diff_image[self.n_users:]

        loss1 = self.contrastLoss(user1, user2, users, self.temp) + self.contrastLoss(item1, item2, items, self.temp)
        loss2 = self.contrastLoss(user1, user3, users, self.temp) + self.contrastLoss(item1, item3, items, self.temp)
        loss3 = self.contrastLoss(user2, user3, users, self.temp) + self.contrastLoss(item2, item3, items, self.temp)

        return loss1 + loss2 + loss3

    def calculate_loss(self, interaction):
        ua_embeddings, ia_embeddings = self.forward()
        users = interaction[0]
        pos_items = interaction[1]
        neg_items = interaction[2]
        u_g_embeddings = ua_embeddings[users]
        pos_i_g_embeddings = ia_embeddings[pos_items]
        neg_i_g_embeddings = ia_embeddings[neg_items]
        batch_bpr_loss = self.bpr_loss(u_g_embeddings, pos_i_g_embeddings, neg_i_g_embeddings)
        batch_reg_loss = self.reg_loss(u_g_embeddings, pos_i_g_embeddings, neg_i_g_embeddings)
        clLoss = self.ClModel(users, pos_items)
        loss = batch_bpr_loss + self.reg_weight * batch_reg_loss + self.ssl_reg * clLoss
        return loss

    def full_sort_predict(self, interaction):
        user = interaction[0]
        user_embs, item_embs = self.forward()
        scores = torch.matmul(user_embs[user], item_embs.T)
        return scores

    def contrastLoss(self, embeds1, embeds2, nodes, temp):
        embeds1 = F.normalize(embeds1, p=2)
        embeds2 = F.normalize(embeds2, p=2)
        pckEmbeds1 = embeds1[nodes]
        pckEmbeds2 = embeds2[nodes]
        nume = torch.exp(torch.sum(pckEmbeds1 * pckEmbeds2, dim=-1) / temp)
        deno = torch.exp(pckEmbeds1 @ pckEmbeds2.T / temp).sum(-1)
        return -torch.log(nume / deno).mean()
