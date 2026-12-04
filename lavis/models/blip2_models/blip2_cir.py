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
from lavis.models.blip_models.blip_outputs import BlipOutput, BlipOutputFeatures


@registry.register_model("Blip2QformerCir")
class Blip2QformerCir(Blip2Base):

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

        self.vision_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)
        self.text_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)

        self.itm_head = nn.Linear(self.Qformer.config.hidden_size, 2)

        self.temp = nn.Parameter(0.07 * torch.ones([]))

        self.max_txt_len = max_txt_len
        self.prompt_tokens = nn.Parameter(
            torch.zeros(1, num_query_token, self.Qformer.config.hidden_size)
        )
        self.prompt_tokens.data.normal_(mean=0.0, std=self.Qformer.config.initializer_range)



    def robust_infoNCE(self,query, target):
        eps=1e-7
        bs = query.size(0)
        x = torch.matmul(query,target).squeeze().to(query.device)
        sim_i2t,_ = x.max(-1)
        i2t=(sim_i2t/ 0.07).softmax(1)
        i2t = torch.clamp(i2t, min=eps, max=1-eps)
        
        labels = torch.arange(query.shape[0]).long().cuda()
        mask = torch.ones_like(i2t).to(float).to(i2t.device)
        mask[torch.arange(bs), labels] = 0.   
        loss = - ((1. - i2t).log() * mask).sum() / bs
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



    def estimate_qsdn_weight(
        self,
        fusion_feats,
        fusion_feats_perm,
        text_feats,
        target_feats,
        eps=1e-8,
    ):
        tau = self.temp.detach().clamp(0.01, 0.2)

        with torch.no_grad():
            fusion_feats = F.normalize(fusion_feats, dim=-1)
            fusion_feats_perm = F.normalize(fusion_feats_perm, dim=-1)
            text_feats = F.normalize(text_feats, dim=-1)
            target_feats = F.normalize(target_feats, dim=-1)

            B = fusion_feats.size(0)
            device = fusion_feats.device
            labels = torch.arange(B, device=device)
            N = target_feats.size(0)

            logits_orig = torch.einsum("bd,nqd->bnq", fusion_feats, target_feats)
            logits_perm = torch.einsum("bd,nqd->bnq", fusion_feats_perm, target_feats)

            logits_orig = logits_orig.max(dim=-1).values / tau
            logits_perm = logits_perm.max(dim=-1).values / tau

            p_orig = F.softmax(logits_orig, dim=-1)
            p_perm = F.softmax(logits_perm, dim=-1)

            m = 0.5 * (p_orig + p_perm)

            p_orig_safe = p_orig.clamp(min=eps)
            p_perm_safe = p_perm.clamp(min=eps)
            m_safe = m.clamp(min=eps)

            kl_orig = (p_orig_safe * (p_orig_safe.log() - m_safe.log())).sum(dim=-1)
            kl_perm = (p_perm_safe * (p_perm_safe.log() - m_safe.log())).sum(dim=-1)
            jsd = 0.5 * (kl_orig + kl_perm)

            ref_invariant = (1.0 - jsd / np.log(2.0)).clamp(0.0, 1.0)

            logits_text = torch.einsum("bd,nqd->bnq", text_feats, target_feats)
            logits_text = logits_text.max(dim=-1).values / tau

            p_text = F.softmax(logits_text, dim=-1)
            p_text_pos = p_text[labels, labels]

            random_base = 1.0 / float(N)
            text_align = ((p_text_pos - random_base) / (1.0 - random_base)).clamp(0.0, 1.0)

            qsdn_weight = (text_align * ref_invariant).detach()

        return qsdn_weight


    def gather_with_grad(self, x):
        if dist.is_available() and dist.is_initialized():
            return all_gather_with_grad(x)
        return x


    def estimate_geometric_structure_confidence(
        self,
        q_nodes,
        t_nodes,
        eps=1e-8,
    ):
        with torch.no_grad():
            q_nodes = F.normalize(q_nodes.float(), dim=-1)
            t_nodes = F.normalize(t_nodes.float(), dim=-1)

            B = q_nodes.size(0)
            if B <= 1:
                return torch.ones(
                    B, device=q_nodes.device, dtype=q_nodes.dtype
                )

            q_structure = torch.matmul(q_nodes, q_nodes.t())  # [B, B]
            t_structure = torch.matmul(t_nodes, t_nodes.t())  # [B, B]

            structure_sim = F.cosine_similarity(
                q_structure, t_structure, dim=1, eps=eps
            )  # [B], range [-1, 1]

            geom_conf = ((structure_sim + 1.0) * 0.5).clamp(0.0, 1.0)

        return geom_conf.detach()


    def feedback_reconciliation_loss(
        self,
        fusion_feats,
        target_feats,
        clean_conf,
        margin=0.7,
        eps=1e-8,
    ):
        tau = self.temp.detach().clamp(0.01, 0.2)

        fusion_feats = F.normalize(fusion_feats, dim=-1)
        target_feats = F.normalize(target_feats, dim=-1)

        pos_logits = torch.einsum("bd,bqd->bq", fusion_feats, target_feats)
        s_pos = pos_logits.max(dim=-1).values  # [B]

        noise_weight = (1.0 - clean_conf).detach()
        loss_i = F.relu((s_pos - float(margin)) / tau)

        weight_sum = noise_weight.sum()
        if weight_sum.item() <= eps:
            return s_pos.sum() * 0.0

        return (noise_weight * loss_i).sum() / (weight_sum + eps)



    def forward(self, samples, kappa):

        image = samples["image"]
        target = samples["target"]
        text = samples["text_input"]

        image_embeds = self.ln_vision(self.visual_encoder(image))
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(image.device)

        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)
        query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(self.device)

        text_tokens = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(image.device)

        attention_mask = torch.cat([query_atts, text_tokens.attention_mask], dim=1)
        fusion_output = self.Qformer.bert(
            text_tokens.input_ids,
            query_embeds=query_tokens,
            attention_mask=attention_mask,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )

        fusion_feats = F.normalize(
            self.text_proj(fusion_output.last_hidden_state[:, 32, :]), dim=-1
        )  # [B, D]

        target_embeds = self.ln_vision(self.visual_encoder(target))
        target_atts = torch.ones(target_embeds.size()[:-1], dtype=torch.long).to(image.device)
        target_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=target_embeds,
            encoder_attention_mask=target_atts,
            use_cache=True,
            return_dict=True,
        )

        target_feats = F.normalize(
            self.vision_proj(target_output.last_hidden_state), dim=-1
        )  # [B, Q, D]
        fusion_feats_rob=fusion_feats.unsqueeze(1).unsqueeze(1)
        target_feats_rob=target_feats.permute(0, 2, 1)
        loss_rank = self.robust_infoNCE(fusion_feats_rob,target_feats_rob)

        text_feats = self.extract_text_features(text)  # [B, D]
        B = image_embeds.size(0)
        if B > 1:
            shift = torch.randint(1, B, (1,), device=image_embeds.device).item()
            perm_idx = (torch.arange(B, device=image_embeds.device) + shift) % B
        else:
            perm_idx = torch.arange(B, device=image_embeds.device)

        image_embeds_perm = image_embeds[perm_idx]
        fusion_output_perm = self.Qformer.bert(
            text_tokens.input_ids,
            query_embeds=query_tokens,
            attention_mask=attention_mask,
            encoder_hidden_states=image_embeds_perm,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )

        fusion_feats_perm = F.normalize(
            self.text_proj(fusion_output_perm.last_hidden_state[:, 32, :]), dim=-1
        )

        qsdn_weight = self.estimate_qsdn_weight(
            fusion_feats=fusion_feats,
            fusion_feats_perm=fusion_feats_perm,
            text_feats=text_feats,
            target_feats=target_feats,
        ) 

        target_pooled = F.normalize(target_feats.mean(dim=1), dim=-1)  # [B, D]

        with torch.cuda.amp.autocast(enabled=False):
            geom_conf = self.estimate_geometric_structure_confidence(
                q_nodes=fusion_feats.float(),
                t_nodes=target_pooled.float(),
            )  # [B]

        geom_conf = geom_conf.to(fusion_feats.dtype)

        clean_conf = ((1.0 - qsdn_weight) * geom_conf).detach()

        calib_margin = kappa
        loss_calib = self.feedback_reconciliation_loss(
            fusion_feats=fusion_feats,
            target_feats=target_feats,
            clean_conf=clean_conf,
            margin=calib_margin,
        )
        return loss_rank,loss_calib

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

