import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from node_embedding import KawaharaBNCNN_NodeEmbedding


class NLAE(nn.Module):
    def __init__(self, concept_list, example_tensor, config, embedding_path, shared_dim=256):
        super().__init__()

        self.concept_list = concept_list
        self.config = config
        self.shared_dim = shared_dim
        self.num_class = config.num_class
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.drop_rate = 0.5

        print(f"\nInitializing NLAE on device: {self.device}")

        # 1) image encoder
        self.node_encoder = KawaharaBNCNN_NodeEmbedding(example=example_tensor).to(self.device)
        self.node_dim = self.node_encoder.node_embedding_dim
        self.fusion_dim = self.node_dim
        self.num_nodes = example_tensor.size(3)

        # 2) offline text embeddings from .pt (normal/abnormal per region)
        self.concept_token_dict = self._load_offline_embeddings(embedding_path)
        self.concept_keys = list(self.concept_token_dict.keys())
        if not self.concept_keys:
            raise ValueError("No concept embeddings loaded. Please check embedding_path and concept keys.")
        self.text_dim = int(self.concept_token_dict[self.concept_keys[0]].shape[-1])
        concept_token_tensor = torch.stack([self.concept_token_dict[k] for k in self.concept_keys], dim=0)
        self.register_buffer("concept_token_tensor", concept_token_tensor, persistent=False)  # (N,2,text_dim)

        # 3) projection
        self.text_proj = nn.Sequential(
            nn.Linear(self.text_dim, 1024, bias=False),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(1024, self.shared_dim, bias=False),
        )
        self.img_proj = nn.Sequential(
            nn.Linear(self.fusion_dim, 128, bias=False),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, self.shared_dim, bias=False),
        )
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        # 4) estimator
        self.estimator_input_dim = self.fusion_dim
        self.concept_estimator = nn.Sequential(
            nn.Linear(self.estimator_input_dim, self.estimator_input_dim // 2),
            nn.LeakyReLU(negative_slope=0.33),
            nn.Dropout(self.drop_rate),
            nn.Linear(self.estimator_input_dim // 2, 10),
            nn.LeakyReLU(negative_slope=0.33),
            nn.Dropout(self.drop_rate),
            nn.Linear(10, 2),
        )

        # 5) stage-1 classifier
        self.n2g_1 = nn.Sequential(
            nn.Conv2d(self.node_dim, self.num_nodes, (self.num_nodes, 1)),
            nn.LeakyReLU(negative_slope=0.33),
        )
        self.cls_head_input_dim = self.num_nodes
        self.cls_head_1 = nn.Sequential(
            nn.Linear(self.cls_head_input_dim, 64),
            nn.LeakyReLU(negative_slope=0.33),
            nn.Dropout(self.drop_rate),
            nn.Linear(64, 32),
            nn.Linear(32, 10),
            nn.LeakyReLU(negative_slope=0.33),
            nn.Dropout(self.drop_rate),
            nn.Linear(10, self.num_class),
        )

        # 6) stage-4 classifier
        self.n2g_4 = nn.Sequential(
            nn.Conv2d(self.node_dim, self.num_nodes, (self.num_nodes, 1)),
            nn.LeakyReLU(negative_slope=0.33),
        )
        self.cls_head_4 = nn.Sequential(
            nn.Linear(self.cls_head_input_dim, 64),
            nn.LeakyReLU(negative_slope=0.33),
            nn.Dropout(self.drop_rate),
            nn.Linear(64, 32),
            nn.Linear(32, 10),
            nn.LeakyReLU(negative_slope=0.33),
            nn.Dropout(self.drop_rate),
            nn.Linear(10, self.num_class),
        )

        self.apply_custom_init()

    def _load_offline_embeddings(self, path):
        print(f">>> Loading offline text embeddings from: {path}")
        try:
            try:
                cache = torch.load(path, map_location=self.device, weights_only=True)
            except TypeError:
                cache = torch.load(path, map_location=self.device)
        except FileNotFoundError as err:
            raise FileNotFoundError(f"Cannot find embeddings file: {path}") from err

        if "normal" not in cache or "abnormal" not in cache:
            raise KeyError("Embedding file must contain keys: 'normal' and 'abnormal'.")

        normal_dict = cache["normal"]
        abnormal_dict = cache["abnormal"]
        token_dict = {}
        missing_keys = []

        for key in self.concept_list.keys():
            if key not in normal_dict or key not in abnormal_dict:
                missing_keys.append(key)
                continue
            vec_n = normal_dict[key].to(self.device).float().reshape(1, -1)
            vec_a = abnormal_dict[key].to(self.device).float().reshape(1, -1)
            if vec_n.shape[-1] != vec_a.shape[-1]:
                raise ValueError(f"Embedding dim mismatch at concept '{key}'.")
            token_dict[key] = torch.cat([vec_n, vec_a], dim=0)

        if missing_keys:
            preview = ", ".join(missing_keys[:5])
            raise KeyError(
                f"Missing offline embeddings for {len(missing_keys)} concepts. Examples: {preview}"
            )
        print(f">>> Successfully loaded features for {len(token_dict)} brain regions.")
        return token_dict

    @staticmethod
    def _init_leaky_weights(m):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="leaky_relu", a=0.33)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

    @staticmethod
    def _init_gelu_projection_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

    def apply_custom_init(self):
        print(">>> Applying Unified Initialization...")
        leaky_modules = [
            self.n2g_1,
            self.cls_head_1,
            self.concept_estimator,
            self.n2g_4,
            self.cls_head_4,
        ]
        gelu_projection_modules = [
            self.text_proj,
            self.img_proj,
        ]
        for module in leaky_modules:
            module.apply(self._init_leaky_weights)
        for module in gelu_projection_modules:
            module.apply(self._init_gelu_projection_weights)
        print(">>> Initialization Complete.")

    def _compute_concept_alignment(self, node_feat_seq):
        """
        node_feat_seq: (B,N,D)
        concept_token_tensor: (N,2,text_dim)
        output logits: (B,N,2)
        """
        if node_feat_seq.size(1) != self.concept_token_tensor.size(0):
            raise ValueError(
                f"Region count mismatch: image has {node_feat_seq.size(1)} nodes, "
                f"text embeddings have {self.concept_token_tensor.size(0)} concepts."
            )

        img_feats_shared = self.img_proj(node_feat_seq)
        img_feats_norm = F.normalize(img_feats_shared, dim=-1)

        text_feats_shared = self.text_proj(self.concept_token_tensor)
        text_feats_norm = F.normalize(text_feats_shared, dim=-1)

        logits = self.logit_scale.exp() * torch.einsum("bnd,nkd->bnk", img_feats_norm, text_feats_norm)
        return img_feats_norm, text_feats_norm, logits

    def get_node_encoder_params(self):
        return list(self.node_encoder.parameters())

    def get_alignment_params(self):
        params = list(self.img_proj.parameters())
        params.extend(self.text_proj.parameters())
        return params

    def get_estimator_params(self):
        return list(self.concept_estimator.parameters())

    def get_classifier_1_params(self):
        return list(self.cls_head_1.parameters())

    def get_n2g_1_params(self):
        return list(self.n2g_1.parameters())

    def get_classifier_4_params(self):
        return list(self.cls_head_4.parameters())

    def get_n2g_4_params(self):
        return list(self.n2g_4.parameters())

    def forward(self, brain_matrices, state):
        bsz = brain_matrices.shape[0]
        node_feat_map = self.node_encoder(brain_matrices)
        d_node = node_feat_map.shape[1]
        n = node_feat_map.shape[2]
        n_ = node_feat_map.shape[3]
        node_feat_seq = node_feat_map.permute(0, 2, 3, 1).reshape(bsz, n * n_, d_node)

        if state == 1:
            global_feat = self.n2g_1(node_feat_map)
            return self.cls_head_1(global_feat.reshape(bsz, -1))

        if state == 2:
            img_feats_norm, text_feats_norm, _ = self._compute_concept_alignment(node_feat_seq)
            return img_feats_norm, text_feats_norm

        if state == 3:
            _, _, image_logits = self._compute_concept_alignment(node_feat_seq)
            estimator_logits = self.concept_estimator(node_feat_seq)
            return image_logits, estimator_logits

        if state == 5:
            # Learnable-vector Stage3: skip text alignment and return BxNx2 estimator logits.
            return self.concept_estimator(node_feat_seq)

        global_feat = self.n2g_4(node_feat_map)
        return self.cls_head_4(global_feat.reshape(bsz, -1))

