
import torch
import torch.nn as nn
from utils import Dataloader, EnhancedDict
from models.layers import *
import os

class TRED_GNN(nn.Module):
    def __init__(self, data:Dataloader, params:EnhancedDict):
        super(TRED_GNN, self).__init__()
        # 超参数
        self.window_size = params.get("window_size",5)
        self.max_global_window_size = params.get("max_global_window_size",400)
        
        self.n_layer = params.n_layer
        # ---- frequency prior freq(o|r) + time-decay ----
        # 3 chế độ: freq_gate=True -> gate học theo query (ưu tiên); freq_alpha>0 -> alpha cố định; cả hai tắt -> baseline.
        self.freq_alpha = params.get("freq_alpha", 0.0)   # 0 -> tắt
        self.freq_tau = params.get("freq_tau", 50.0)
        self.use_freq_gate = params.get("freq_gate", False)
        self.use_freq_mlp = params.get("freq_mlp", False)   # score = score_GNN + MLP([score_GNN, score_freq, reached, ...])
        self.freq_feats = params.get("freq_feats", []) or []  # tập con ['max','sum'] thêm vào input MLP (ngữ cảnh query)
        self.hidden_dim = params.hidden_dim
        self.attention_dim = params.attention_dim
        self.data = data
        self.num_relation = data.num_relation
        self.num_entity = data.num_entity
        self.max_history_length = self.data.time_length
        self.time_dim = params.get("time_dim",self.hidden_dim//4)
        acts = {'relu': nn.ReLU(), 'tanh': torch.tanh, 'idd': idd}
        act = acts[params.act]
        self.gnn_layers = []
        for i in range(self.n_layer):
            self.gnn_layers.append(
                TimelineGNNLayer6(self.hidden_dim, self.hidden_dim, self.attention_dim, self.num_relation, act=act,max_history_length=self.max_history_length,time_dim=self.time_dim))
        self.gnn_layers = nn.ModuleList(self.gnn_layers)
        self.W_final = nn.Linear(self.hidden_dim, 1, bias=False)
        self.gate = nn.GRU(self.hidden_dim, self.hidden_dim)
        self.dropout = nn.Dropout(params.dropout)
        if self.use_freq_gate:
            # ngữ cảnh = [h_qr (hidden_dim) | fmax | fsum]; ra 1 hệ số g/query
            self.freq_gate = nn.Linear(self.hidden_dim + 2, 1)
            self.freq_gate.bias.data.fill_(-2.0)   # khởi tạo g nhỏ -> xuất phát gần baseline
        if self.use_freq_mlp:
            # input MLP/entity: [s_gnn, s_freq, reached] (+ fmax/fsum per-query nếu chọn); init lớp cuối = 0 -> xuất phát = baseline
            in_dim = 3 + len(self.freq_feats)
            self.score_mlp = nn.Sequential(nn.Linear(in_dim, 16), nn.ReLU(), nn.Linear(16, 1))
            nn.init.zeros_(self.score_mlp[-1].weight)
            nn.init.zeros_(self.score_mlp[-1].bias)
        # os.environ['TORCH_USE_CUDA_DSA']='True'
        

    def forward(self, time_stamp:int, subject:torch.Tensor, relation:torch.Tensor):
        """
        
        Parameters:
        -------
        time_stamp:int
            开始追溯时间的起点（不包括该时间点），一般是查询三元组所在的时间点
        subject:Tensor 
            shape=(n,1) 头实体列表
        subject:Tensor 
            shape=(n,1) 尾实体列表
        """
        num_query = subject.shape[0]
        nodes = torch.cat([torch.arange(num_query).unsqueeze(1).cuda(), subject.unsqueeze(1)], 1)
        hidden = torch.zeros(num_query, self.hidden_dim).cuda()
        h0 = torch.zeros((1, num_query, self.hidden_dim)).cuda()

        for i in range(self.n_layer):
            if i==0:
                # 当max_global_window_size==window_size时
                nodes, edges, idx = self.data.get_neighbors_in_period(nodes.data.cpu().numpy(), time_stamp, self.max_global_window_size)
            else:
                nodes, edges, idx = self.data.get_neighbors_in_period(nodes.data.cpu().numpy(), time_stamp, self.window_size)
            hidden = self.gnn_layers[i](subject, relation, hidden, edges, nodes.size(0))

            h0 = torch.zeros(1, nodes.size(0), hidden.size(1),dtype=h0.dtype).cuda().index_copy_(1, idx, h0)
            hidden = self.dropout(hidden)
            hidden, h0 = self.gate(hidden.unsqueeze(0), h0)
            hidden = hidden.squeeze(0)

        scores = self.W_final(hidden).squeeze(-1)
        scores_all = torch.zeros((num_query, self.num_entity),dtype=scores.dtype).cuda()
        scores_all[[nodes[:, 0], nodes[:, 1]]] = scores

        # frequency prior
        if self.use_freq_mlp or self.use_freq_gate or self.freq_alpha > 0:
            freq = self.data.get_relation_freq(time_stamp, self.freq_tau)   # [R, E]
            freq_scores = torch.log1p(freq[relation]).to(scores_all.dtype)  # [num_query, E], log1p nén scale
            if self.use_freq_mlp:
                # input: [s_gnn, s_freq, reached] (+ fmax/fsum per-query nếu chọn); residual cộng vào s_gnn gốc
                reached = torch.zeros_like(scores_all)
                reached[[nodes[:, 0], nodes[:, 1]]] = 1.0                   # 1 ở entity GNN reach tới
                feats = [scores_all, freq_scores, reached]
                if 'max' in self.freq_feats:
                    fmax = freq_scores.max(dim=1, keepdim=True).values.expand_as(scores_all)
                    feats.append(fmax)
                if 'sum' in self.freq_feats:
                    fsum = torch.log1p(freq_scores.sum(dim=1, keepdim=True)).expand_as(scores_all)
                    feats.append(fsum)
                stk = torch.stack(feats, dim=-1)                           # [Q, E, 3+k]
                scores_all = scores_all + self.score_mlp(stk).squeeze(-1)
            elif self.use_freq_gate:
                h_qr = self.gnn_layers[0].rela_embed(relation).detach()     # [num_query, hidden_dim]; detach -> read-only
                fmax = freq_scores.max(dim=1, keepdim=True).values          # đỉnh lịch sử
                fsum = freq_scores.sum(dim=1, keepdim=True)                 # tổng lịch sử
                ctx  = torch.cat([h_qr, fmax.to(h_qr.dtype), fsum.to(h_qr.dtype)], dim=1)
                weight = torch.sigmoid(self.freq_gate(ctx)).to(scores_all.dtype)  # [num_query, 1]
                scores_all = scores_all + weight * freq_scores
            else:
                scores_all = scores_all + self.freq_alpha * freq_scores
        return scores_all


