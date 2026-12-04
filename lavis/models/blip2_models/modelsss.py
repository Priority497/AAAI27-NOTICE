"""
 Copyright (c) 2023, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""
import logging

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.cuda.amp import autocast as autocast
from torch.nn import functional as F

from lavis.common.registry import registry
from lavis.models.base_model import all_gather_with_grad, concat_all_gather
from lavis.models.blip2_models.blip2 import (
    Blip2Base,
    compute_sim_matrix,
    disabled_train,
)
from lavis.models.blip_models.blip_outputs import  BlipOutputFeatures

class HGNNConv(nn.Module):
    def __init__(self, emb_size, epsilon=0.3):
        super().__init__()
        self.theta_lev = nn.Parameter(torch.randn(emb_size, emb_size))
        self.epsilon   = nn.Parameter(torch.tensor(float(epsilon)))
        self.mlp = nn.Sequential(
            nn.Linear(emb_size, emb_size),
            nn.ReLU(),
            nn.Linear(emb_size, emb_size),
        )

    def forward(self, X, H, Dv_inv_sqrt, De_inv, W=None):
        """
        X            : [N,d] 节点特征
        H (coalesce) : 稀疏 [N,E] 关联矩阵
        Dv_inv_sqrt  : [N]  节点度的 -1/2 对角向量
        De_inv       : [E]  超边度的 -1  对角向量
        W            : [E]  超边权（可为 None，等价全1）
        return       : [N,d]
        """
        # node -> edge：H^T ( Dv^{-1/2} X )
        Xn = Dv_inv_sqrt.unsqueeze(1) * X                   # [N,d]
        Xe = torch.sparse.mm(H.transpose(0,1).float(), Xn.float())        # [E,d]

        # 乘以边权与 De^{-1}：diag(W)·De^{-1}
        scale_e = De_inv if W is None else (W * De_inv)     # [E]
        Xe = scale_e.unsqueeze(1) * Xe                      # [E,d]

        # edge -> node：Dv^{-1/2} · H · (..)
        Xprop = torch.sparse.mm(H.float(), Xe.float())                      # [N,d]
        Xprop = Dv_inv_sqrt.unsqueeze(1) * Xprop            # [N,d]

        # 残差 + 线性 + 非线性
        out = (1.0 + self.epsilon) * X + Xprop
        out = out @ self.theta_lev
        out = self.mlp(out)
        return out
    
class Fusion_fea(nn.Module):
    def __init__(self, d, hidden=None):
        super().__init__()
        h = hidden or 2 * d
        self.mlp = nn.Sequential(
            nn.Linear(2 * d, h),
            nn.ReLU(),
            nn.Linear(h, d)
        )

    def forward(self, R, T):
        z = torch.cat([R, T], dim=1)   # [B, 2d]
        z = self.mlp(z)                # [B, d]
        return z  


class HyperedgeWeight(nn.Module):
    """
      H        = [H_triplet, H_text, H_vision]              (列拼接)
      W_local  = [W_triplet, W_text, W_vision]              (拼接)
      if trainable:
          W_group  = diag( σ(w_triplet)·1_{M1}, σ(w_text)·1_{M2}, σ(w_vision)·1_{M3} )
          W_final  = W_local ⊙ W_group
      else:
          W_final  = W_local
    """
    def __init__(self, init_triplet=0.0, init_text=0.0, init_vision=0.0, *,
                 trainable: bool = True):
        super().__init__()
        self.trainable = trainable
        self.w_triplet = nn.Parameter(torch.tensor(float(init_triplet)), requires_grad=trainable)
        self.w_text    = nn.Parameter(torch.tensor(float(init_text)),    requires_grad=trainable)
        self.w_vision  = nn.Parameter(torch.tensor(float(init_vision)),  requires_grad=trainable)

    @staticmethod
    def _hcat_sparse(cols):
        """把若干 N×Mi 的 COO 稀疏矩阵按列拼接 → N×sum(Mi)"""
        assert len(cols) > 0
        N = cols[0].size(0)
        device = cols[0].device
        all_idx, all_val, col_offset = [], [], 0
        for H in cols:
            H = H.coalesce()
            idx = H.indices().clone()
            val = H.values().clone()
            idx[1] += col_offset
            col_offset += H.size(1)
            all_idx.append(idx)
            all_val.append(val)
        idx = torch.cat(all_idx, dim=1).long()
        val = torch.cat(all_val, dim=0)
        H_all = torch.sparse_coo_tensor(idx, val.float(), size=(N, col_offset),
                                        device=device, dtype=torch.float32).coalesce()
        return H_all

    def forward(self, H_triplet, H_text, H_vision,
                W_triplet, W_text, W_vision):
        """
        返回：
          H        : [N, M] 稀疏关联矩阵（列拼接）
          W_final  : [M]    最终超边权重（向量，可当作 diag 使用）
          parts    : dict   各段范围 & 分组系数（trainable=False 时为 1.0）
        """
        # 拼接 H
        H = self._hcat_sparse([H_triplet, H_text, H_vision]).coalesce()

        # 各段大小
        M1, M2, M3 = H_triplet.size(1), H_text.size(1), H_vision.size(1)

        # 拼接原始权重
        W_local = torch.cat([W_triplet, W_text, W_vision], dim=0)  # [M]
        if self.trainable:
            s_triplet = torch.sigmoid(self.w_triplet)
            s_text    = torch.sigmoid(self.w_text)
            s_vision  = torch.sigmoid(self.w_vision)

            W_group = torch.cat([
                s_triplet.expand(M1),
                s_text.expand(M2),
                s_vision.expand(M3)
            ], dim=0)  # [M]

            W_final = (W_local * W_group)  # 如需限制范围可加 .clamp_(0, 1)
            sig_modes = {
                "triplet": float(s_triplet.item()),
                "text":    float(s_text.item()),
                "vision":  float(s_vision.item()),
            }
        else:
            # 直接保留原权重
            W_final = W_local
            sig_modes = {
                "triplet": 1.0,
                "text":    1.0,
                "vision":  1.0,
            }

        parts = {
            "ranges": {
                "triplet": (0, M1),
                "text":    (M1, M1 + M2),
                "vision":  (M1 + M2, M1 + M2 + M3),
            },
            "sigmoid_modes": sig_modes
        }
        return H, W_final, parts


@registry.register_model("Blip2QformerCir")
class Blip2QformerCir(Blip2Base):
    """
    BLIP2 first-stage model with Q-former and ViT.
    Supported model types:
        - pretrained: pretrained model with vit-g
        - pretrain_vitL: pretrained model with vit-large
        - coco: fintuned model on coco
    Usage:
        >>> from lavis.models import load_model
        >>> model = load_model("blip2", "pretrain")
    """

    PRETRAINED_MODEL_CONFIG_DICT = {
        "pretrain": "configs/models/blip2/blip2_pretrain.yaml",
        "pretrain_vitL": "configs/models/blip2/blip2_pretrain_vitL.yaml",
        "coco": "configs/models/blip2/blip2_coco.yaml",
    }

    def __init__(
        self,
        vit_model="eva_clip_g",
        img_size=224,
        drop_path_rate=0,
        use_grad_checkpoint=False,
        vit_precision="fp16",
        freeze_vit=True,
        num_query_token=32,
        cross_attention_freq=2,
        embed_dim=256,
        max_txt_len=32,
    ):
        super().__init__()

        self.tokenizer = self.init_tokenizer()
        self.visual_encoder, self.ln_vision = self.init_vision_encoder(
            vit_model, img_size, drop_path_rate, use_grad_checkpoint, vit_precision
        )
        
        if freeze_vit:
            for name, param in self.visual_encoder.named_parameters():
                param.requires_grad = False
            self.visual_encoder = self.visual_encoder.eval()
            self.visual_encoder.train = disabled_train
            logging.info("freeze vision encoder")
        self.Qformer, self.query_tokens = self.init_Qformer(
            num_query_token, self.visual_encoder.num_features, cross_attention_freq
        )
        self.Qformer.resize_token_embeddings(len(self.tokenizer))
        state_dict = self.Qformer.state_dict()
        for name, param in self.Qformer.named_parameters():
            if "_query" in name:
                key_orig = name.replace("_query", "")
                param.data.copy_(state_dict[key_orig])

        self.vision_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)#视觉梯度处理
        self.text_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)#文本梯度处理
        self.text_proj_c = nn.Linear(self.Qformer.config.hidden_size, embed_dim)#文本梯度处理
        self.itm_head = nn.Lnear(self.Qformer.config.hidden_size, 2)

        self.temp = nn.Parameter(0.07 * torch.ones([]))
        ####超图卷积初始化####
        self.convs = nn.ModuleList([HGNNConv(embed_dim) for _ in range(1)])

        self.max_txt_len = max_txt_len
        self.prompt_tokens = nn.Parameter(
            torch.zeros(1, num_query_token, self.Qformer.config.hidden_size)
        )
        self.prompt_tokens.data.normal_(mean=0.0, std=self.Qformer.config.initializer_range)
                #构建可学习权重
        self.weight_learnable = HyperedgeWeight(trainable=True)
        self.fusion_fea1 = Fusion_fea(256)
        # self.fusion_fea2 = Fusion_fea(256)
        # self.fusion_fea3 = Fusion_fea(256)

    def robust_infoNCE(self, query, target, tau=0.07, eps=1e-7):
        device = query.device
        B = query.size(0)

        x = torch.matmul(query, target).to(device)              
                         
        q2t = (x / tau).softmax(dim=1)                           
        q2t = torch.clamp(q2t, min=eps, max=1.0 - eps)           

        labels = torch.arange(B, device=device).long().cuda()                 
        mask = torch.ones_like(q2t, dtype=torch.float32)          
        mask[torch.arange(B, device=device), labels] = 0.0

        loss = - ((1. - q2t).log() * mask).sum() / query.size(0) 
        return loss


    def extract_text_features(self, text):
        text_tokens = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(self.device)

        text_output = self.Qformer.bert(
                text_tokens.input_ids,
                attention_mask=text_tokens.attention_mask,
                return_dict=True,
            )
        text_embeds = text_output.last_hidden_state
        text_features = self.text_proj(text_embeds)
        text_features = F.normalize(text_features, dim=-1)
        return text_features[:,0,:]
    

    def extract_referenceimg_features(self, image_embeds):
        
        image_atts = torch.ones(
            image_embeds.size()[:-1], dtype=torch.long
        ).to(self.device)
        query_tokens = self.query_tokens.expand(
            image_embeds.shape[0], -1, -1
        )

        query_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )
        image_embeds = query_output.last_hidden_state

        # return image_embeds
        image_features = F.normalize(self.vision_proj(image_embeds), dim=-1)
        image_features=image_features.mean(dim=1)
        return image_features
    
    def triplet_edge_weight(self,r_f, t_f, m_f,c_f,p_f):
        S1 = F.cosine_similarity(t_f, p_f, dim=-1, eps=1e-8)       
        S2 = F.cosine_similarity(c_f, t_f, dim=-1, eps=1e-8)

        S3 = F.cosine_similarity(m_f, t_f, dim=-1, eps=1e-8)- F.cosine_similarity(m_f, r_f, dim=-1, eps=1e-8)
        s3 = (S3 - torch.amin(S1, dim=0, keepdim=False)) / (torch.amax(S3, dim=0, keepdim=False) - torch.amin(S3, dim=0, keepdim=False) + 1e-8)
        s1 = (S1 - torch.amin(S1, dim=0, keepdim=False)) / (torch.amax(S1, dim=0, keepdim=False) - torch.amin(S1, dim=0, keepdim=False) + 1e-8)
        s2 = (S2 - torch.amin(S2, dim=0, keepdim=False)) / (torch.amax(S2, dim=0, keepdim=False) - torch.amin(S2, dim=0, keepdim=False) + 1e-8)
        # ---------- 融合 + Sigmoid + 门控 ----------
        base = torch.sigmoid(s1+s2)          # [B] ∈ (0,1)
        # print('s1',s1)
        # print('s2',s2)
        penalty = F.relu(-s3)
        w = base * (1.0 - 0.5 * penalty)                   # [B]
        # w = base 
        w = torch.clamp(w, min=0, max=1)             # 截断
        return w
    
    def knn_edge_weight(self,feats,fusion_feats, K, tau,require_mutual=True):

        """
        仅计算 KNN 超边的权重（每个中心一条边的权重），不返回索引。
        - feats: [N, d] 文本或目标图特征；
        - K:     取前 K 个邻居（不含自身）
        - tau:   softmax 的温度参数（logits = S / tau）
        - require_mutual: True 则仅保留互为 KNN 的邻居（mutual-KNN），否则为单向 KNN
        - already_l2norm: 若 feats 已 L2 归一化，设 True

        返回:
        - w_edge: [N] 每个中心的 KNN 超边权重（行内 softmax 后取 top-K 概率的均值）
        """
        N = feats.size(0)
        if N == 0:
            return torch.empty(0, device=feats.device)

        # 1) 余弦相似度矩阵 S
        x = feats
        S = x @ x.t()  # [N, N]
        # S = x @ fusion_feats.t()
        # 2) 单向 kNN（含自身）索引
        k1 = min(K + 1, N)
        idx_k1 = torch.topk(S, k=k1, dim=1, largest=True, sorted=False).indices  # [N, k1]

        # 3) 构造单向 KNN 掩码 A（含自身）
        A = torch.zeros(N, N, dtype=torch.bool, device=feats.device)
        rows = torch.arange(N, device=feats.device).unsqueeze(1).expand_as(idx_k1)
        A[rows, idx_k1] = True

        # 4) mutual 掩码（或单向）
        M = (A & A.t()) if require_mutual else A

        # 5) logits：屏蔽非（互）邻与自身
        logit = S / tau
        logit[~M] = -1e4
        logit.fill_diagonal_(-1e4)

        # 6) 行内 softmax 概率（若某行全被屏蔽，softmax会产生 NaN；转为 0）
        w_row = torch.softmax(logit, dim=1)
        w_row = torch.nan_to_num(w_row, nan=0.0, posinf=0.0, neginf=0.0)

        # 7) 取每行 top-K 概率并求均值作为该中心的边权
        k_eff = min(K, max(N - 1, 1))  # 至少 1，且不超过 N-1（排除自身）
        topk_vals = torch.topk(w_row, k=k_eff, dim=1, largest=True, sorted=True).values  # [N, k_eff]
        w_edge = topk_vals.mean(dim=1)  # [N]
        
        return w_edge

        #构建超图
    
    def build_hypergraph(self,image_feats, text_feats, target_feats,
                        K, weight_learner: HyperedgeWeight,
                        triplet_weight=None,text_weight=None,vision_weight=None):
        """
        image_feats, text_feats, target_feats: [B, D] 已归一化
        K: top-k 近邻数（Text/Vision）
        triplet_weight: [B] 或 None（None 则用全1）
        tau_t, tau_v: Text/Vision 行内 softmax 温度
        use_mutual: 是否用 mutual-kNN 门控
        return:
        Xb:            [3B, D]   节点特征 (r=image_feats; t=text_feats; x=target_feats)
        H:             稀疏COO   拼接后的关联矩阵（列 = Triplet|Text-KNN|Vision-KNN）
        W_final:       [3B]      每条超边最终权重（依次对应三段）
        De_inv:        [3B]      每条超边度数倒数（Triplet:1/3; KNN:1/(K+1)）
        Dv_inv_sqrt:   [3B]      每个节点度数的 -1/2
        """
        B, D = text_feats.shape
        dev = text_feats.device

        # 1) 节点特征
        Xb = torch.cat([image_feats, text_feats, target_feats], dim=0)  # [3B, D]
        rows_r = torch.arange(0,   B, device=dev)        # 参考 r
        rows_t = torch.arange(B, 2*B, device=dev)        # 文本 t
        rows_x = torch.arange(2*B, 3*B, device=dev)      # 目标 x

        # ------------------------------
        # 2) Triplet 超边（B列，每列连接 r_i, t_i, x_i）
        # ------------------------------
        trip_cols = torch.arange(0, B, device=dev).repeat_interleave(3)      # [3B]
        trip_rows = torch.stack([rows_r, rows_t, rows_x], dim=0).reshape(-1) # [3B]
        trip_vals = torch.ones_like(trip_rows, dtype=torch.float)

        H_triplet = torch.sparse_coo_tensor(
            torch.stack([trip_rows.long(), trip_cols.long()], dim=0), trip_vals.float(),
            size=(3*B, B), device=dev,dtype=torch.float32).coalesce()

        # Triplet 局部权重
        if triplet_weight is None:
            W_triplet = torch.ones(B, device=dev)
        else:
            W_triplet = triplet_weight.to(dev)

        # ------------------------------
        # 3) Text-KNN 超边（B列，每列中心 t_i 加 K 近邻）
        # ------------------------------
        t_norm = text_feats
        S = t_norm @ t_norm.t()                         # [B,B]
        S.fill_diagonal_(-1e4)
        # 行向 top-K
        knn_idx = S.topk(K, dim=1).indices              # [B,K]

        # 构造列：第 j 列对应中心 t_j 的超边，连接 {t_j}∪KNN(j)
        # 行索引（节点）：中心 t_j 自身
        centers_t = rows_t                               # [B]
        tk_rows = torch.cat([centers_t.unsqueeze(1), rows_t[knn_idx]], dim=1)  # [B,K+1]
        tk_cols = torch.arange(B, 2*B, device=dev).unsqueeze(1).expand(B, K+1) # [B,K+1]

        H_text = torch.sparse_coo_tensor(
            torch.stack([tk_rows.reshape(-1).long(), tk_cols.reshape(-1).long()], dim=0),
            torch.ones(B*(K+1), device=dev).float(),
            size=(3*B, B), device=dev,dtype=torch.float32).coalesce()

        # ------------------------------
        # 4) Vision-KNN 超边（B列，每列中心 x_i 加 K 近邻）
        # ------------------------------
        x_norm = target_feats
        Sv = x_norm @ x_norm.t()
        Sv.fill_diagonal_(-1e4)
        v_knn_idx = Sv.topk(K, dim=1).indices           # [B,K]

        centers_x = rows_x
        vk_rows = torch.cat([centers_x.unsqueeze(1), rows_x[v_knn_idx]], dim=1)  # [B,K+1]
        vk_cols = torch.arange(2*B, 3*B, device=dev).unsqueeze(1).expand(B, K+1) # [B,K+1]

        H_vision = torch.sparse_coo_tensor(
            torch.stack([vk_rows.reshape(-1).long(), vk_cols.reshape(-1).long()], dim=0),
            torch.ones(B*(K+1), device=dev).float(),
            size=(3*B, B), device=dev,dtype=torch.float32).coalesce()

        # ------------------------------
        # 5) 学习型组权融合：得到拼接后的 H 与最终边权 W_final
        # ------------------------------
        H, W_final, parts = weight_learner(
            H_triplet, H_text, H_vision,
            W_triplet, text_weight, vision_weight
        )  # H: [3B, 3B]; W_final: [3B]

        # ------------------------------
        # 6) De^{-1}：每条超边的度数倒数（按段）
        # ------------------------------
        De_inv = torch.empty(3*B, device=dev)
        De_inv[parts["ranges"]["triplet"][0]:parts["ranges"]["triplet"][1]] = 1.0 / 3.0
        De_inv[parts["ranges"]["text"][0]:parts["ranges"]["text"][1]]       = 1.0 / (K + 1.0)
        De_inv[parts["ranges"]["vision"][0]:parts["ranges"]["vision"][1]]   = 1.0 / (K + 1.0)

        # ------------------------------
        # 7) Dv^{-1/2}：由 H 统计节点度
        # ------------------------------
        v_deg = torch.zeros(3*B, device=dev)
        idx = H.indices()
        row, col = idx[0], idx[1]
        val = H.values().to(torch.float32)
        inc = val * W_final[col]
        v_deg = torch.zeros(H.size(0), device=H.device, dtype=inc.dtype).scatter_add_(0, row, inc)
        Dv_inv_sqrt = torch.rsqrt(v_deg.clamp_min(1e-8))

        meta = {
        "num_nodes": 3*B,
        "num_edges": 3*B,
        "ranges": parts["ranges"],
        "sigmoid_modes": parts["sigmoid_modes"],
        "K": K}
        return Xb, H.coalesce(), W_final, De_inv, Dv_inv_sqrt,meta


    def cal_modl_contri(self,f_r,f_m,f_t,f_c):
        s_r = F.cosine_similarity(f_r, f_t, dim=-1, eps=1e-8)    
        s_m = F.cosine_similarity(f_m, f_t, dim=-1, eps=1e-8)    
        s_c = F.cosine_similarity(f_c, f_t, dim=-1, eps=1e-8)

        p_r = s_r.sum().to(device=f_r.device).float()
        p_m = s_m.sum().to(device=f_r.device).float()
        p_c = s_c.sum().to(device=f_r.device).float()
        return p_r,p_m,p_c
    def gradient_adjust(self,p_r,p_m,p_c,eps = 1e-8,alpha=1.0,):
        ratio = p_r/(p_m + eps)
        smooth = torch.tanh(alpha * ratio)
        if ratio > 1:   # 参考图像模态更强
            k_r = 1 - smooth
            k_t = 1 + smooth
        else:           # 文本模态更强
            k_r = 1 + smooth
            k_t = 1 - smooth
        return k_r,k_t,ratio
    def gmml2_temporal_smooth(self,ratio, theta_r, theta_r_prev,theta_t, theta_t_prev,lambda_base):
        """
        
        参数：
            lambda_base: 超参数 λ
            theta_r    : 当前参考图像侧参数（如 self.vision_proj.weight）
            theta_r_prev: 上一轮参数（需要手动缓存）
            theta_t    : 当前文本侧参数（如 self.text_proj.weight）
            theta_t_prev: 上一轮参数（需要手动缓存）
        """
        # ---- 2. 配置 λ_r, λ_t ----
        if ratio > 1:  # 参考图像强
            lambda_r = 0.1 * lambda_base
            lambda_t = 1.0 * lambda_base
        else:          # 文本强
            lambda_r = 1.0 * lambda_base
            lambda_t = 0.1 * lambda_base

        # ---- 3. L2 正则 ----
        L_r = lambda_r * ((theta_r - theta_r_prev) ** 2).sum()
        L_t = lambda_t * ((theta_t - theta_t_prev) ** 2).sum()

        return L_r + L_t

    def forward(self, samples):
        K=5
        image = samples["image"]
        target = samples["target"]
        text = samples["text_input"]

        ###============== reference text fusion ===================###
        # reference image feature  
        image_embeds = self.ln_vision(self.visual_encoder(image))
        #torch.Size([8, 257, 1408])
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
            image.device
        )
        # query tokens
        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)
        query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(
            self.device
        )
        # text tokens
        text_tokens = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(image.device)
        # fusion reference image and text tokens into a set of multi-modal tokens
        attention_mask = torch.cat([query_atts, text_tokens.attention_mask], dim=1)
        fusion_output = self.Qformer.bert(
            text_tokens.input_ids,
            query_embeds=query_tokens,
            attention_mask=attention_mask,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )

        taregt_embeds = self.ln_vision(self.visual_encoder(target))
        target_atts = torch.ones(taregt_embeds.size()[:-1], dtype=torch.long).to(
            image.device
        )
        target_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=taregt_embeds,
            encoder_attention_mask=target_atts,
            use_cache=True,
            return_dict=True,
        )
        ###############特征准备##########
        #fusion_feats:融合特征
        #target_feats:目标图像特征
        #pesudo_feats:伪特征（目标图像-参考图像）
        #text_feats : 文本特征
        #image_feats: 参考图像特征
        #fusion fea
        fusion_feats = F.normalize(
            self.text_proj_c(fusion_output.last_hidden_state[:, 32, :]), dim=-1
        )

        #modification txt fea
        text_feats = self.extract_text_features(text)#[bs,256]
        #inference img fea
        image_feats = self.extract_referenceimg_features(image_embeds)#[bs,256]
        #Target img fea
        target_feats = F.normalize(
            self.vision_proj(target_output.last_hidden_state), dim=-1
        )
        target_feats=target_feats.mean(dim=1)
        #pesudo fea
        pesudo_feats = (image_feats - text_feats).detach() #[bs,256]

        text_feats = text_feats.float()
        target_feats = target_feats.float()
        image_feats = image_feats.float()

        #gradient for cir
        P_r,P_m,P_c = self.cal_modl_contri(f_r=image_feats,f_m=text_feats,f_t=target_feats,f_c=fusion_feats   )
        k_r, k_t,ratio = self.gradient_adjust(p_r=P_r,p_m=P_m,p_c=P_c)
        #构建权重
        text_weight = self.knn_edge_weight(text_feats,fusion_feats, K, tau=0.07, require_mutual=True)

        version_weight = self.knn_edge_weight(target_feats,fusion_feats, K, tau=0.07, require_mutual=True)
        
        triple_weight = self.triplet_edge_weight(image_feats, target_feats, text_feats,fusion_feats,pesudo_feats)


        #构建超图
        with torch.cuda.amp.autocast(enabled=False):
            Xb, Hb, W_final, De_inv, Dv_inv_sqrt,meta=self.build_hypergraph(image_feats, text_feats, target_feats,K,self.weight_learnable ,triple_weight,text_weight,version_weight)
            Hb = Hb.to(torch.float32)
            Xb = Xb.to(torch.float32)
            
            X_list = [Xb]
            X_cur = Xb
            for conv in self.convs:
                X_cur = conv(X_cur, Hb, Dv_inv_sqrt, De_inv, W_final)
                X_list.append(X_cur)
            
            X_h = torch.stack(X_list, dim=0).mean(0)  # [N,d]
        X_h = X_h.to(image_feats.dtype)

        B = meta["num_nodes"] // 3

        X_h = F.normalize(X_h,dim = 1)

        R = X_h[0:B]          # 参考节点嵌入
        T = X_h[B:2*B]        # 文本节点嵌入
        Fusion = self.fusion_fea1(R,T) #拼接后的组合特征
        X = X_h[2*B:3*B]      # 目标节点嵌入
        #cat卷积特征与blip2特征
        final_fusion_feats = torch.cat([fusion_feats,Fusion],dim=0)
        final_target_feats = torch.cat([target_feats,X],dim=0)
        loss_stu_rank=self.robust_infoNCE(final_fusion_feats,final_target_feats.t())
        # loss_stu_rank=self.robust_infoNCE(fusion_feats,target_feats.t())
        lambda_base = 1e-4
        loss_gmml2 = self.gmml2_temporal_smooth(ratio,self.vision_proj.weight,self.prev_vision_proj_weight,self.text_proj.weight,self.prev_text_proj_weight, lambda_base)
        # ,k_r, k_t
        return loss_stu_rank
    def forward_image(self, image):
        image_embeds = self.ln_vision(self.visual_encoder(image))
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
            image.device
        )

        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)

        query_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )
        return query_output.last_hidden_state, image_embeds

    def forward_text(self, text_tokens):
        text_output = self.Qformer.bert(
            text_tokens.input_ids,
            attention_mask=text_tokens.attention_mask,
            return_dict=True,
        )
        return text_output.last_hidden_state[:, 0, :]


    @torch.no_grad()
    def inference(self, reference_embeds, target_feats, text, return_attns=False):
        reference_embeds = reference_embeds.cuda()
        target_feats = target_feats.cuda()
        image_atts = torch.ones(reference_embeds.size()[:-1], dtype=torch.long).to(
            reference_embeds.device
        )
        # query tokens
        query_tokens = self.query_tokens.expand(reference_embeds.shape[0], -1, -1)
        query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(
            self.device
        )
        # text tokens
        text_tokens = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(reference_embeds.device)

        attention_mask = torch.cat([query_atts, text_tokens.attention_mask], dim=1)
        fusion_output = self.Qformer.bert(
            text_tokens.input_ids,
            query_embeds=query_tokens,
            attention_mask=attention_mask,
            encoder_hidden_states=reference_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
            output_attentions=return_attns
        )

        text_output = self.Qformer.bert(
            text_tokens.input_ids,
            query_embeds=fusion_output.last_hidden_state[:, : query_tokens.size(1), :],
            attention_mask=attention_mask,
            return_dict=True,
        )

        fusion_feats = F.normalize(
            self.text_proj(text_output.last_hidden_state[:, 32, :]), dim=-1
        )

        sim_t2q = torch.matmul(
            fusion_feats.unsqueeze(1).unsqueeze(1), target_feats.permute(0, 2, 1)
        ).squeeze()

        sim_i2t, _ = sim_t2q.max(-1)
        sim_i2t = sim_i2t / self.temp

        if return_attns:
            return sim_i2t, fusion_output.cross_attentions[6].mean(1)

        return sim_i2t
    
    @torch.no_grad()
    def extract_retrieval_compose(self, img, mod, return_attns=False):
        with self.maybe_autocast():
            image_embeds_frozen = self.ln_vision(self.visual_encoder(img))
        image_embeds_frozen = image_embeds_frozen.float()

        # return image_embeds
        reference_embeds = image_embeds_frozen

        image_atts = torch.ones(reference_embeds.size()[:-1], dtype=torch.long).to(
            reference_embeds.device
        )
        # query tokens
        query_tokens = self.query_tokens.expand(reference_embeds.shape[0], -1, -1)
        query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(
            self.device
        )
        # text tokens
        text_tokens = self.tokenizer(
            mod,
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(reference_embeds.device)

        attention_mask = torch.cat([query_atts, text_tokens.attention_mask], dim=1)
        fusion_output = self.Qformer.bert(
            text_tokens.input_ids,
            query_embeds=query_tokens,
            attention_mask=attention_mask,
            encoder_hidden_states=reference_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
            output_attentions=return_attns
        )

        # text_output = self.Qformer.bert(
        #     text_tokens.input_ids,
        #     query_embeds=fusion_output.last_hidden_state[:, : query_tokens.size(1), :],
        #     attention_mask=attention_mask,
        #     return_dict=True,
        # )

        fusion_feats = F.normalize(
            self.text_proj(fusion_output.last_hidden_state[:, 32, :]), dim=-1
        )

        return fusion_feats.unsqueeze(1).unsqueeze(1)

    @torch.no_grad()
    def extract_retrieval_target(self, img):
        with self.maybe_autocast():
            image_embeds_frozen = self.ln_vision(self.visual_encoder(img))
        image_embeds_frozen = image_embeds_frozen.float()
        image_atts = torch.ones(
            image_embeds_frozen.size()[:-1], dtype=torch.long
        ).to(self.device)
        query_tokens = self.query_tokens.expand(
            image_embeds_frozen.shape[0], -1, -1
        )

        query_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds_frozen,
            encoder_attention_mask=image_atts,
            return_dict=True,
            output_attentions=True
        )
        image_embeds = query_output.last_hidden_state
        image_features = F.normalize(self.vision_proj(image_embeds), dim=-1)
        return image_features.permute(0, 2, 1)


    @torch.no_grad()
    def extract_target_features(self, image, mode='mean'):
        with self.maybe_autocast():
            image_embeds_frozen = self.ln_vision(self.visual_encoder(image))
        image_embeds_frozen = image_embeds_frozen.float()
        image_atts = torch.ones(
            image_embeds_frozen.size()[:-1], dtype=torch.long
        ).to(self.device)
        query_tokens = self.query_tokens.expand(
            image_embeds_frozen.shape[0], -1, -1
        )

        query_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds_frozen,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )
        image_embeds = query_output.last_hidden_state

        # return image_embeds
        image_features = F.normalize(self.vision_proj(image_embeds), dim=-1)
        return image_features, image_embeds_frozen


    @torch.no_grad()
    def extract_features(self, samples, mode="multimodal"):
        """
        Extract features for multimodal or unimodal samples.
        Args:
            samples (dict): A dictionary of samples, containing the following keys:
                - image (torch.Tensor): A tensor of shape (B, C, H, W) containing the image.
                    Raw images should be preprocessed before being passed to feature extractor.
                - text_input (list): A list of strings containing the text, length B.
            mode (str): The mode of feature extraction. Can be either "multimodal", "text" or "image".
                If "multimodal", return image features and multimodal features;
                if "text", return text features;
                if "image", return image features.
                Default: "multimodal".
        Returns:
            BlipOutputFeatures: A BlipOutputFeatures object containing the features.
                See lavis/models/blip_models/blip_outputs.py for more details.
        """
        image = samples.get("image")
        caption = samples.get("text_input")

        # assert mode is one of "image", "text", "multimodal"
        assert mode in [
            "image",
            "text",
            "multimodal",
        ], "mode must be one of 'image', 'text', 'multimodal'"

        # initalize output
        image_embeds, text_embeds, multimodal_embeds = None, None, None
        image_features, text_features = None, None

        if mode == "image":
            assert (
                image is not None
            ), "Image is not provided for mode 'image' or 'multimodal'"
            # return query features
            with self.maybe_autocast():
                image_embeds_frozen = self.ln_vision(self.visual_encoder(image))
            image_embeds_frozen = image_embeds_frozen.float()
            image_atts = torch.ones(
                image_embeds_frozen.size()[:-1], dtype=torch.long
            ).to(self.device)
            query_tokens = self.query_tokens.expand(
                image_embeds_frozen.shape[0], -1, -1
            )

            query_output = self.Qformer.bert(
                query_embeds=query_tokens,
                encoder_hidden_states=image_embeds_frozen,
                encoder_attention_mask=image_atts,
                return_dict=True,
            )
            image_embeds = query_output.last_hidden_state
            image_features = F.normalize(self.vision_proj(image_embeds), dim=-1)

        elif mode == "text":
            assert (
                caption is not None
            ), "text input is None for mode 'text' or 'multimodal'"

            # return text features
            text = self.tokenizer(caption, return_tensors="pt", padding=True).to(
                self.device
            )

            text_output = self.Qformer.bert(
                text.input_ids,
                attention_mask=text.attention_mask,
                return_dict=True,
            )
            text_embeds = text_output.last_hidden_state
            text_features = self.text_proj(text_embeds)
            text_features = F.normalize(text_features, dim=-1)

        elif mode == "multimodal":
            # return multimodel query features
            with self.maybe_autocast():
                image_embeds_frozen = self.ln_vision(self.visual_encoder(image))
            image_embeds_frozen = image_embeds_frozen.float()
            image_atts = torch.ones(
                image_embeds_frozen.size()[:-1], dtype=torch.long
            ).to(self.device)
            query_tokens = self.query_tokens.expand(
                image_embeds_frozen.shape[0], -1, -1
            )
            query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(
                self.device
            )

            text = self.tokenizer(caption, return_tensors="pt", padding=True).to(
                self.device
            )
            attention_mask = torch.cat([query_atts, text.attention_mask], dim=1)

            output = self.Qformer.bert(
                text.input_ids,
                query_embeds=query_tokens,
                attention_mask=attention_mask,
                encoder_hidden_states=image_embeds_frozen,
                encoder_attention_mask=image_atts,
                return_dict=True,
            )

            multimodal_embeds = output.last_hidden_state[:, : query_tokens.size(1), :]

        return BlipOutputFeatures(
            image_embeds=image_embeds,
            image_embeds_proj=image_features,
            text_embeds=text_embeds,
            text_embeds_proj=text_features,
            multimodal_embeds=multimodal_embeds,
        )

    @classmethod
    def from_config(cls, cfg):
        vit_model = cfg.get("vit_model", "eva_clip_g")
        img_size = cfg.get("image_size")
        num_query_token = cfg.get("num_query_token")
        cross_attention_freq = cfg.get("cross_attention_freq", 2)

        drop_path_rate = cfg.get("drop_path_rate", 0)
        use_grad_checkpoint = cfg.get("use_grad_checkpoint", False)
        vit_precision = cfg.get("vit_precision", "fp16")
        freeze_vit = cfg.get("freeze_vit", True)

        max_txt_len = cfg.get("max_txt_len", 32)

        model = cls(
            vit_model=vit_model,
            img_size=img_size,
            drop_path_rate=drop_path_rate,
            use_grad_checkpoint=use_grad_checkpoint,
            vit_precision=vit_precision,
            freeze_vit=freeze_vit,
            num_query_token=num_query_token,
            cross_attention_freq=cross_attention_freq,
            max_txt_len=max_txt_len,
        )
        model.load_checkpoint_from_config(cfg)

        return model

    def compute_sim_matrix(self, data_loader, task_cfg):
        """
        Compute similarity i2t, t2i matrix for the given data loader.
        """
        k_test = task_cfg.k_test

        return compute_sim_matrix(model=self, data_loader=data_loader, k_test=k_test)