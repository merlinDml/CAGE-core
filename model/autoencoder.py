from .gat import GAT
from utils.utils import create_norm
from functools import partial
from itertools import chain
from .loss_func import sce_loss
import torch
import torch.nn as nn
import dgl
import random
import hashlib
from collections import OrderedDict


class TimeBucketHead(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(TimeBucketHead, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.layers(x)


class CausalDirectionHead(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(CausalDirectionHead, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.layers(x).squeeze(-1)


class LineageHead(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(LineageHead, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, x):
        return self.layers(x)


class RootContextHead(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout):
        super(RootContextHead, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.layers(x)


def build_model(args):
    num_hidden = args.num_hidden
    num_layers = args.num_layers
    negative_slope = args.negative_slope
    mask_rate = args.mask_rate
    alpha_l = args.alpha_l
    n_dim = args.n_dim
    e_dim = args.e_dim
    mask_strategy = args.mask_strategy
    mask_rate_process = args.mask_rate_process
    mask_rate_file = args.mask_rate_file
    mask_rate_network = args.mask_rate_network
    mask_rate_session = args.mask_rate_session
    mask_rate_default = args.mask_rate_default
    use_edge_type_recon = getattr(args, "use_edge_type_recon", False)
    edge_type_loss_weight = getattr(args, "edge_type_loss_weight", 0.5)
    use_multiview_remask = getattr(args, "use_multiview_remask", False)
    num_remask_views = getattr(args, "num_remask_views", 3)
    latent_remask_rate = getattr(args, "latent_remask_rate", 0.3)
    latent_remask_mode = getattr(args, "latent_remask_mode", "mask_token")
    multiview_loss_weight = getattr(args, "multiview_loss_weight", 0.2)
    use_time_bucket_recon = getattr(args, "use_time_bucket_recon", False)
    time_bucket_loss_weight = getattr(args, "time_bucket_loss_weight", 0.1)
    time_bucket_boundaries = getattr(args, "time_bucket_boundaries", "1,10,60,300,1800,3600")
    time_bucket_sample_size = getattr(args, "time_bucket_sample_size", 4096)
    time_bucket_min_samples = getattr(args, "time_bucket_min_samples", 32)
    time_bucket_missing_policy = getattr(args, "time_bucket_missing_policy", "fail")
    time_bucket_attr_candidates = getattr(args, "time_bucket_attr_candidates", "timestamp,time,ts,event_time,time_ns,Time,TIME")
    time_bucket_head_hidden = getattr(args, "time_bucket_head_hidden", 128)
    time_bucket_use_edge_attr = getattr(args, "time_bucket_use_edge_attr", "false")
    use_causal_lineage_recon = getattr(args, "use_causal_lineage_recon", False)
    causal_direction_loss_weight = getattr(args, "causal_direction_loss_weight", 0.1)
    lineage_loss_weight = getattr(args, "lineage_loss_weight", 0.1)
    causal_direction_sample_size = getattr(args, "causal_direction_sample_size", 4096)
    lineage_pair_sample_size = getattr(args, "lineage_pair_sample_size", 4096)
    causal_lineage_min_samples = getattr(args, "causal_lineage_min_samples", 32)
    lineage_k_hop = getattr(args, "lineage_k_hop", 2)
    causal_negative_ratio = getattr(args, "causal_negative_ratio", 2)
    lineage_negative_ratio = getattr(args, "lineage_negative_ratio", 2)
    causal_head_hidden = getattr(args, "causal_head_hidden", 128)
    lineage_head_hidden = getattr(args, "lineage_head_hidden", 128)
    causal_pair_mode = getattr(args, "causal_pair_mode", "concat_diff_mul")
    causal_skip_reverse_existing = getattr(args, "causal_skip_reverse_existing", True)
    lineage_bfs_max_frontier = getattr(args, "lineage_bfs_max_frontier", 2048)
    use_root_context_recon = getattr(args, "use_root_context_recon", False)
    root_context_loss_weight = getattr(args, "root_context_loss_weight", 0.1)
    root_context_k_hop = getattr(args, "root_context_k_hop", 2)
    root_context_hash_buckets = getattr(args, "root_context_hash_buckets", 256)
    root_context_node_sample_size = getattr(args, "root_context_node_sample_size", 8192)
    root_context_min_nodes = getattr(args, "root_context_min_nodes", 32)
    root_context_max_frontier = getattr(args, "root_context_max_frontier", 2048)
    root_context_max_tokens_per_node = getattr(args, "root_context_max_tokens_per_node", 32)
    root_context_include_hop = getattr(args, "root_context_include_hop", True)
    root_context_include_edge = getattr(args, "root_context_include_edge", True)
    root_context_target_mode = getattr(args, "root_context_target_mode", "multihot")
    root_context_head_hidden = getattr(args, "root_context_head_hidden", 128)
    root_context_dropout = getattr(args, "root_context_dropout", 0.1)
    root_context_use_pos_weight = getattr(args, "root_context_use_pos_weight", True)
    root_context_pos_weight_max = getattr(args, "root_context_pos_weight_max", 20.0)
    root_context_missing_policy = getattr(args, "root_context_missing_policy", "fail")

    model = GMAEModel(
        n_dim=n_dim,
        e_dim=e_dim,
        hidden_dim=num_hidden,
        n_layers=num_layers,
        n_heads=4,
        activation="prelu",
        feat_drop=0.1,
        negative_slope=negative_slope,
        residual=True,
        mask_rate=mask_rate,
        norm='BatchNorm',
        loss_fn='sce',
        alpha_l=alpha_l,
        mask_strategy=mask_strategy,
        mask_rate_process=mask_rate_process,
        mask_rate_file=mask_rate_file,
        mask_rate_network=mask_rate_network,
        mask_rate_session=mask_rate_session,
        mask_rate_default=mask_rate_default,
        use_edge_type_recon=use_edge_type_recon,
        edge_type_loss_weight=edge_type_loss_weight,
        use_multiview_remask=use_multiview_remask,
        num_remask_views=num_remask_views,
        latent_remask_rate=latent_remask_rate,
        latent_remask_mode=latent_remask_mode,
        multiview_loss_weight=multiview_loss_weight,
        use_time_bucket_recon=use_time_bucket_recon,
        time_bucket_loss_weight=time_bucket_loss_weight,
        time_bucket_boundaries=time_bucket_boundaries,
        time_bucket_sample_size=time_bucket_sample_size,
        time_bucket_min_samples=time_bucket_min_samples,
        time_bucket_missing_policy=time_bucket_missing_policy,
        time_bucket_attr_candidates=time_bucket_attr_candidates,
        time_bucket_head_hidden=time_bucket_head_hidden,
        time_bucket_use_edge_attr=time_bucket_use_edge_attr,
        use_causal_lineage_recon=use_causal_lineage_recon,
        causal_direction_loss_weight=causal_direction_loss_weight,
        lineage_loss_weight=lineage_loss_weight,
        causal_direction_sample_size=causal_direction_sample_size,
        lineage_pair_sample_size=lineage_pair_sample_size,
        causal_lineage_min_samples=causal_lineage_min_samples,
        lineage_k_hop=lineage_k_hop,
        causal_negative_ratio=causal_negative_ratio,
        lineage_negative_ratio=lineage_negative_ratio,
        causal_head_hidden=causal_head_hidden,
        lineage_head_hidden=lineage_head_hidden,
        causal_pair_mode=causal_pair_mode,
        causal_skip_reverse_existing=causal_skip_reverse_existing,
        lineage_bfs_max_frontier=lineage_bfs_max_frontier,
        use_root_context_recon=use_root_context_recon,
        root_context_loss_weight=root_context_loss_weight,
        root_context_k_hop=root_context_k_hop,
        root_context_hash_buckets=root_context_hash_buckets,
        root_context_node_sample_size=root_context_node_sample_size,
        root_context_min_nodes=root_context_min_nodes,
        root_context_max_frontier=root_context_max_frontier,
        root_context_max_tokens_per_node=root_context_max_tokens_per_node,
        root_context_include_hop=root_context_include_hop,
        root_context_include_edge=root_context_include_edge,
        root_context_target_mode=root_context_target_mode,
        root_context_head_hidden=root_context_head_hidden,
        root_context_dropout=root_context_dropout,
        root_context_use_pos_weight=root_context_use_pos_weight,
        root_context_pos_weight_max=root_context_pos_weight_max,
        root_context_missing_policy=root_context_missing_policy,
    )
    return model


class GMAEModel(nn.Module):
    def __init__(self, n_dim, e_dim, hidden_dim, n_layers, n_heads, activation,
                 feat_drop, negative_slope, residual, norm, mask_rate=0.5, loss_fn="sce", alpha_l=2,
                 mask_strategy="random", mask_rate_process=0.35, mask_rate_file=0.45,
                 mask_rate_network=0.55, mask_rate_session=0.30, mask_rate_default=0.40,
                 use_edge_type_recon=False, edge_type_loss_weight=0.5,
                 use_multiview_remask=False, num_remask_views=3, latent_remask_rate=0.3,
                 latent_remask_mode="mask_token", multiview_loss_weight=0.2,
                 use_time_bucket_recon=False, time_bucket_loss_weight=0.1,
                 time_bucket_boundaries="1,10,60,300,1800,3600", time_bucket_sample_size=4096,
                 time_bucket_min_samples=32, time_bucket_missing_policy="fail",
                 time_bucket_attr_candidates="timestamp,time,ts,event_time,time_ns,Time,TIME",
                 time_bucket_head_hidden=128, time_bucket_use_edge_attr="false",
                 use_causal_lineage_recon=False, causal_direction_loss_weight=0.1,
                 lineage_loss_weight=0.1, causal_direction_sample_size=4096,
                 lineage_pair_sample_size=4096, causal_lineage_min_samples=32,
                 lineage_k_hop=2, causal_negative_ratio=2, lineage_negative_ratio=2,
                 causal_head_hidden=128, lineage_head_hidden=128,
                 causal_pair_mode="concat_diff_mul", causal_skip_reverse_existing=True,
                 lineage_bfs_max_frontier=2048,
                 use_root_context_recon=False, root_context_loss_weight=0.1,
                 root_context_k_hop=2, root_context_hash_buckets=256,
                 root_context_node_sample_size=8192, root_context_min_nodes=32,
                 root_context_max_frontier=2048, root_context_max_tokens_per_node=32,
                 root_context_include_hop=True, root_context_include_edge=True,
                 root_context_target_mode="multihot", root_context_head_hidden=128,
                 root_context_dropout=0.1, root_context_use_pos_weight=True,
                 root_context_pos_weight_max=20.0, root_context_missing_policy="fail"):
        super(GMAEModel, self).__init__()
        self._mask_rate = mask_rate
        self._mask_strategy = mask_strategy
        self._use_edge_type_recon = use_edge_type_recon
        self._edge_type_loss_weight = edge_type_loss_weight
        self._use_multiview_remask = use_multiview_remask
        self._num_remask_views = num_remask_views
        self._latent_remask_rate = latent_remask_rate
        self._latent_remask_mode = latent_remask_mode
        self._multiview_loss_weight = multiview_loss_weight
        self._use_time_bucket_recon = use_time_bucket_recon
        self._time_bucket_loss_weight = time_bucket_loss_weight
        self._time_bucket_boundaries = [float(item.strip()) for item in str(time_bucket_boundaries).split(",") if item.strip()]
        self._time_bucket_sample_size = int(time_bucket_sample_size)
        self._time_bucket_min_samples = int(time_bucket_min_samples)
        self._time_bucket_missing_policy = time_bucket_missing_policy
        self._time_bucket_attr_candidates = [item.strip() for item in str(time_bucket_attr_candidates).split(",") if item.strip()]
        self._time_bucket_num_classes = len(self._time_bucket_boundaries) + 1
        self._time_bucket_use_edge_attr = str(time_bucket_use_edge_attr).lower() == "true"
        self._use_causal_lineage_recon = use_causal_lineage_recon
        self._causal_direction_loss_weight = causal_direction_loss_weight
        self._lineage_loss_weight = lineage_loss_weight
        self._causal_direction_sample_size = int(causal_direction_sample_size)
        self._lineage_pair_sample_size = int(lineage_pair_sample_size)
        self._causal_lineage_min_samples = int(causal_lineage_min_samples)
        self._lineage_k_hop = int(lineage_k_hop)
        self._causal_negative_ratio = int(causal_negative_ratio)
        self._lineage_negative_ratio = int(lineage_negative_ratio)
        self._causal_pair_mode = causal_pair_mode
        self._causal_skip_reverse_existing = bool(causal_skip_reverse_existing)
        self._lineage_bfs_max_frontier = int(lineage_bfs_max_frontier)
        self._use_root_context_recon = bool(use_root_context_recon)
        self._root_context_loss_weight = float(root_context_loss_weight)
        self._root_context_k_hop = int(root_context_k_hop)
        self._root_context_hash_buckets = int(root_context_hash_buckets)
        self._root_context_node_sample_size = int(root_context_node_sample_size)
        self._root_context_min_nodes = int(root_context_min_nodes)
        self._root_context_max_frontier = int(root_context_max_frontier)
        self._root_context_max_tokens_per_node = int(root_context_max_tokens_per_node)
        self._root_context_include_hop = bool(root_context_include_hop)
        self._root_context_include_edge = bool(root_context_include_edge)
        self._root_context_target_mode = root_context_target_mode
        self._root_context_use_pos_weight = bool(root_context_use_pos_weight)
        self._root_context_pos_weight_max = float(root_context_pos_weight_max)
        self._root_context_missing_policy = root_context_missing_policy
        self._output_hidden_size = hidden_dim
        self.recon_loss = nn.BCELoss(reduction='mean')
        self.edge_type_loss = nn.CrossEntropyLoss()
        self.time_bucket_loss = nn.CrossEntropyLoss()
        self.causal_direction_loss = nn.BCEWithLogitsLoss()
        self.lineage_loss = nn.CrossEntropyLoss()
        self._mask_rate_by_category = OrderedDict([
            ("process", mask_rate_process),
            ("file", mask_rate_file),
            ("network", mask_rate_network),
            ("session", mask_rate_session),
            ("default", mask_rate_default),
        ])
        self._last_mask_stats = None
        self._last_train_stats = None
        self._last_time_bucket_stats = None
        self._last_causal_lineage_stats = None
        self._last_root_context_stats = None
        self._root_context_graph_cache = {}

        def init_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform(m.weight)
                nn.init.constant_(m.bias, 0)

        self.edge_recon_fc = nn.Sequential(
            nn.Linear(hidden_dim * n_layers * 2, hidden_dim),
            nn.LeakyReLU(negative_slope),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        self.edge_recon_fc.apply(init_weights)

        assert hidden_dim % n_heads == 0
        enc_num_hidden = hidden_dim // n_heads
        enc_nhead = n_heads

        dec_in_dim = hidden_dim
        dec_num_hidden = hidden_dim

        # build encoder
        self.encoder = GAT(
            n_dim=n_dim,
            e_dim=e_dim,
            hidden_dim=enc_num_hidden,
            out_dim=enc_num_hidden,
            n_layers=n_layers,
            n_heads=enc_nhead,
            n_heads_out=enc_nhead,
            concat_out=True,
            activation=activation,
            feat_drop=feat_drop,
            attn_drop=0.0,
            negative_slope=negative_slope,
            residual=residual,
            norm=create_norm(norm),
            encoding=True,
        )

        # build decoder for attribute prediction
        self.decoder = GAT(
            n_dim=dec_in_dim,
            e_dim=e_dim,
            hidden_dim=dec_num_hidden,
            out_dim=n_dim,
            n_layers=1,
            n_heads=n_heads,
            n_heads_out=1,
            concat_out=True,
            activation=activation,
            feat_drop=feat_drop,
            attn_drop=0.0,
            negative_slope=negative_slope,
            residual=residual,
            norm=create_norm(norm),
            encoding=False,
        )

        self.enc_mask_token = nn.Parameter(torch.zeros(1, n_dim))
        self.encoder_to_decoder = nn.Linear(dec_in_dim * n_layers, dec_in_dim, bias=False)
        self.latent_mask_token = nn.Parameter(torch.zeros(1, dec_in_dim))
        self.edge_type_num_classes = e_dim + 1
        self.edge_type_unknown_idx = e_dim
        self.edge_type_decoder = nn.Sequential(
            nn.Linear(dec_in_dim * n_layers * 4, hidden_dim),
            nn.LeakyReLU(negative_slope),
            nn.Linear(hidden_dim, self.edge_type_num_classes)
        )
        self.edge_type_decoder.apply(init_weights)
        self.time_bucket_head = TimeBucketHead(dec_in_dim * 4, time_bucket_head_hidden, self._time_bucket_num_classes)
        self.time_bucket_head.apply(init_weights)
        pair_input_dim = dec_in_dim * 5
        self.causal_direction_head = CausalDirectionHead(pair_input_dim, causal_head_hidden)
        self.causal_direction_head.apply(init_weights)
        self.lineage_head = LineageHead(pair_input_dim, lineage_head_hidden)
        self.lineage_head.apply(init_weights)
        self.root_context_head = RootContextHead(dec_in_dim, root_context_head_hidden, self._root_context_hash_buckets, root_context_dropout)
        self.root_context_head.apply(init_weights)

        # * setup loss function
        self.criterion = self.setup_loss_fn(loss_fn, alpha_l)

    @property
    def output_hidden_dim(self):
        return self._output_hidden_size

    def setup_loss_fn(self, loss_fn, alpha_l):
        if loss_fn == "sce":
            criterion = partial(sce_loss, alpha=alpha_l)
        else:
            raise NotImplementedError
        return criterion

    def _make_empty_mask_stats(self, strategy):
        stats = {
            "strategy": strategy,
            "total_nodes": 0,
            "masked_nodes": 0,
            "categories": OrderedDict(),
        }
        for category, rate in self._mask_rate_by_category.items():
            stats["categories"][category] = {
                "rate": rate,
                "total": 0,
                "masked": 0,
            }
        return stats

    def consume_last_mask_stats(self):
        stats = self._last_mask_stats
        self._last_mask_stats = None
        return stats

    def consume_last_train_stats(self):
        stats = self._last_train_stats
        self._last_train_stats = None
        return stats

    def consume_last_time_bucket_stats(self):
        stats = self._last_time_bucket_stats
        self._last_time_bucket_stats = None
        return stats

    def consume_last_causal_lineage_stats(self):
        stats = self._last_causal_lineage_stats
        self._last_causal_lineage_stats = None
        return stats

    def consume_last_root_context_stats(self):
        stats = self._last_root_context_stats
        self._last_root_context_stats = None
        return stats

    def _categorize_node_types(self, node_types):
        categories = torch.full((node_types.shape[0],), 4, dtype=torch.long, device=node_types.device)
        if node_types.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.long):
            return categories
        # Heuristic type-id mapping for the official preprocessed DARPA TC CADETS cache.
        # The snapshot distributed with MAGIC contains six node types but not the original
        # string labels, so we keep the mapping local to the mask sampler.
        categories[node_types == 0] = 0  # process
        categories[node_types == 1] = 1  # file
        categories[node_types == 4] = 2  # network
        categories[node_types == 5] = 3  # session-like / principal-like rare nodes
        return categories

    def _apply_mask(self, g, mask_nodes, keep_nodes, stats):
        new_g = g.clone()
        new_g.ndata["attr"][mask_nodes] = self.enc_mask_token
        stats["total_nodes"] = int(g.num_nodes())
        stats["masked_nodes"] = int(mask_nodes.numel())
        self._last_mask_stats = stats
        return new_g, (mask_nodes, keep_nodes)

    def encoding_mask_noise(self, g, mask_rate=0.3):
        num_nodes = g.num_nodes()
        if self._mask_strategy == "random":
            perm = torch.randperm(num_nodes, device=g.device)
            num_mask_nodes = int(mask_rate * num_nodes)
            mask_nodes = perm[: num_mask_nodes]
            keep_nodes = perm[num_mask_nodes:]
            stats = self._make_empty_mask_stats("random")
            node_types = g.ndata["type"]
            category_ids = self._categorize_node_types(node_types)
            category_names = list(self._mask_rate_by_category.keys())
            for idx, category_name in enumerate(category_names):
                total = int((category_ids == idx).sum().item())
                masked = int((category_ids[mask_nodes] == idx).sum().item())
                stats["categories"][category_name]["total"] = total
                stats["categories"][category_name]["masked"] = masked
            return self._apply_mask(g, mask_nodes, keep_nodes, stats)

        if self._mask_strategy != "type_aware":
            raise NotImplementedError

        node_types = g.ndata["type"]
        category_ids = self._categorize_node_types(node_types)
        category_names = list(self._mask_rate_by_category.keys())
        stats = self._make_empty_mask_stats("type_aware")
        masked_chunks = []
        keep_chunks = []
        for idx, category_name in enumerate(category_names):
            category_idx = torch.nonzero(category_ids == idx, as_tuple=False).view(-1)
            total = int(category_idx.numel())
            rate = self._mask_rate_by_category[category_name]
            mask_count = int(total * rate)
            if total > 0:
                perm = torch.randperm(total, device=g.device)
                masked = category_idx[perm[:mask_count]]
                kept = category_idx[perm[mask_count:]]
            else:
                masked = category_idx
                kept = category_idx
            stats["categories"][category_name]["total"] = total
            stats["categories"][category_name]["masked"] = int(masked.numel())
            masked_chunks.append(masked)
            keep_chunks.append(kept)

        mask_nodes = torch.cat(masked_chunks) if len(masked_chunks) > 0 else torch.empty(0, dtype=torch.long, device=g.device)
        keep_nodes = torch.cat(keep_chunks) if len(keep_chunks) > 0 else torch.empty(0, dtype=torch.long, device=g.device)
        return self._apply_mask(g, mask_nodes, keep_nodes, stats)

    def forward(self, g):
        loss = self.compute_loss(g)
        return loss

    def _build_edge_type_labels(self, g, edge_idx):
        if "type" not in g.edata:
            return torch.full((len(edge_idx),), self.edge_type_unknown_idx, dtype=torch.long, device=g.device)
        labels = g.edata["type"][edge_idx].long()
        labels = torch.where(
            (labels >= 0) & (labels < self.edge_type_num_classes - 1),
            labels,
            torch.full_like(labels, self.edge_type_unknown_idx)
        )
        return labels

    def _apply_latent_remask(self, rep):
        if self._latent_remask_mode != "mask_token":
            raise NotImplementedError
        remasked = rep.clone()
        num_nodes = remasked.shape[0]
        num_mask_nodes = int(self._latent_remask_rate * num_nodes)
        if num_mask_nodes <= 0:
            return remasked
        perm = torch.randperm(num_nodes, device=remasked.device)
        mask_nodes = perm[:num_mask_nodes]
        remasked[mask_nodes] = self.latent_mask_token
        return remasked

    def _make_pair_representation(self, src_rep, dst_rep):
        if self._causal_pair_mode != "concat_diff_mul":
            raise NotImplementedError
        return torch.cat(
            [
                src_rep,
                dst_rep,
                src_rep - dst_rep,
                torch.abs(src_rep - dst_rep),
                src_rep * dst_rep,
            ],
            dim=-1,
        )

    def _build_directed_edge_set(self, g):
        src, dst = g.edges()
        src_list = src.detach().cpu().tolist()
        dst_list = dst.detach().cpu().tolist()
        edge_set = set()
        adjacency = [[] for _ in range(g.num_nodes())]
        for u, v in zip(src_list, dst_list):
            edge_set.add((int(u), int(v)))
            adjacency[int(u)].append(int(v))
        return edge_set, adjacency, src_list, dst_list

    def _sample_causal_direction_pairs(self, g, rep, edge_set, src_list, dst_list):
        num_edges = len(src_list)
        if num_edges == 0:
            return None, None, {
                "causal_direction_num_pos": 0,
                "causal_direction_num_reverse_neg": 0,
                "causal_direction_num_random_neg": 0,
                "causal_direction_num_skipped": 1,
                "num_edges_seen": 0,
                "num_edges_sampled": 0,
            }
        sample_size = min(num_edges, self._causal_direction_sample_size)
        pos_edge_idx = torch.randperm(num_edges)[:sample_size].tolist()
        pos_pairs = [(int(src_list[idx]), int(dst_list[idx])) for idx in pos_edge_idx]
        reverse_neg_pairs = []
        for u, v in pos_pairs:
            if self._causal_skip_reverse_existing and (v, u) in edge_set:
                continue
            reverse_neg_pairs.append((v, u))
        target_random_neg = len(pos_pairs) * self._causal_negative_ratio
        random_neg_pairs = []
        max_trials = max(1, target_random_neg * 10)
        num_nodes = g.num_nodes()
        trial = 0
        while len(random_neg_pairs) < target_random_neg and trial < max_trials:
            trial += 1
            u, v = pos_pairs[random.randrange(len(pos_pairs))]
            candidate = random.randrange(num_nodes)
            if random.random() < 0.5:
                pair = (u, candidate)
            else:
                pair = (candidate, v)
            if pair[0] == pair[1]:
                continue
            if pair[0] == u and pair[1] == v:
                continue
            if pair in edge_set:
                continue
            if pair in random_neg_pairs:
                continue
            random_neg_pairs.append(pair)
        neg_pairs = reverse_neg_pairs + random_neg_pairs
        if len(pos_pairs) < self._causal_lineage_min_samples or len(neg_pairs) < self._causal_lineage_min_samples:
            return None, None, {
                "causal_direction_num_pos": len(pos_pairs),
                "causal_direction_num_reverse_neg": len(reverse_neg_pairs),
                "causal_direction_num_random_neg": len(random_neg_pairs),
                "causal_direction_num_skipped": 1,
                "num_edges_seen": num_edges,
                "num_edges_sampled": len(pos_pairs),
            }
        pos_src = torch.tensor([u for u, _ in pos_pairs], dtype=torch.long, device=rep.device)
        pos_dst = torch.tensor([v for _, v in pos_pairs], dtype=torch.long, device=rep.device)
        neg_src = torch.tensor([u for u, _ in neg_pairs], dtype=torch.long, device=rep.device)
        neg_dst = torch.tensor([v for _, v in neg_pairs], dtype=torch.long, device=rep.device)
        pos_repr = self._make_pair_representation(rep[pos_src], rep[pos_dst])
        neg_repr = self._make_pair_representation(rep[neg_src], rep[neg_dst])
        pair_repr = torch.cat([pos_repr, neg_repr], dim=0)
        labels = torch.cat(
            [
                torch.ones(pos_repr.shape[0], device=rep.device),
                torch.zeros(neg_repr.shape[0], device=rep.device),
            ],
            dim=0,
        )
        stats = {
            "causal_direction_num_pos": len(pos_pairs),
            "causal_direction_num_reverse_neg": len(reverse_neg_pairs),
            "causal_direction_num_random_neg": len(random_neg_pairs),
            "causal_direction_num_skipped": 0,
            "num_edges_seen": num_edges,
            "num_edges_sampled": len(pos_pairs),
        }
        return pair_repr, labels, stats

    def _bounded_bfs_khop(self, source, adjacency):
        visited = set()
        frontier = [source]
        truncated_count = 0
        for _ in range(self._lineage_k_hop):
            next_frontier = []
            for node in frontier:
                for neigh in adjacency[node]:
                    if neigh == source or neigh in visited:
                        continue
                    visited.add(neigh)
                    next_frontier.append(neigh)
            if len(next_frontier) > self._lineage_bfs_max_frontier:
                perm = torch.randperm(len(next_frontier))[:self._lineage_bfs_max_frontier].tolist()
                next_frontier = [next_frontier[idx] for idx in perm]
                truncated_count += 1
            frontier = next_frontier
            if not frontier:
                break
        return visited, truncated_count

    def _build_khop_reachability_samples(self, g, rep, adjacency):
        num_nodes = g.num_nodes()
        if num_nodes == 0:
            return None, None, {
                "lineage_k_hop": self._lineage_k_hop,
                "lineage_num_sources_sampled": 0,
                "lineage_num_pos_ancestor": 0,
                "lineage_num_pos_descendant": 0,
                "lineage_num_neg": 0,
                "lineage_num_skipped": 1,
                "lineage_bfs_truncated_count": 0,
            }
        source_count = min(num_nodes, max(1, self._lineage_pair_sample_size // max(1, self._lineage_k_hop * 8)))
        sampled_sources = torch.randperm(num_nodes)[:source_count].tolist()
        reachability = {}
        positive_pairs = []
        bfs_truncated_count = 0

        def get_reachable(node_id):
            nonlocal bfs_truncated_count
            node_id = int(node_id)
            if node_id not in reachability:
                reachable, truncated = self._bounded_bfs_khop(node_id, adjacency)
                reachability[node_id] = reachable
                bfs_truncated_count += truncated
            return reachability[node_id]

        for source in sampled_sources:
            reachable = get_reachable(source)
            if not reachable:
                continue
            for target in reachable:
                if source == target:
                    continue
                positive_pairs.append((int(source), int(target), 1))
                positive_pairs.append((int(target), int(source), 2))
                if len(positive_pairs) >= self._lineage_pair_sample_size:
                    break
            if len(positive_pairs) >= self._lineage_pair_sample_size:
                break
        pos_ancestor = sum(1 for _, _, label in positive_pairs if label == 1)
        pos_descendant = sum(1 for _, _, label in positive_pairs if label == 2)
        required_neg = min(len(positive_pairs) * self._lineage_negative_ratio, self._lineage_pair_sample_size)
        negative_pairs = []
        negative_pair_set = set()
        max_trials = max(1, required_neg * 10)
        trial = 0
        while len(negative_pairs) < required_neg and trial < max_trials:
            trial += 1
            u = random.randrange(num_nodes)
            v = random.randrange(num_nodes)
            if u == v:
                continue
            if v in get_reachable(u):
                continue
            if u in get_reachable(v):
                continue
            pair = (u, v, 0)
            if pair in negative_pair_set:
                continue
            negative_pair_set.add(pair)
            negative_pairs.append(pair)
        total_pos = pos_ancestor + pos_descendant
        if total_pos < self._causal_lineage_min_samples or len(negative_pairs) < self._causal_lineage_min_samples:
            return None, None, {
                "lineage_k_hop": self._lineage_k_hop,
                "lineage_num_sources_sampled": len(sampled_sources),
                "lineage_num_pos_ancestor": pos_ancestor,
                "lineage_num_pos_descendant": pos_descendant,
                "lineage_num_neg": len(negative_pairs),
                "lineage_num_skipped": 1,
                "lineage_bfs_truncated_count": bfs_truncated_count,
            }
        all_pairs = positive_pairs + negative_pairs
        src_idx = torch.tensor([u for u, _, _ in all_pairs], dtype=torch.long, device=rep.device)
        dst_idx = torch.tensor([v for _, v, _ in all_pairs], dtype=torch.long, device=rep.device)
        labels = torch.tensor([label for _, _, label in all_pairs], dtype=torch.long, device=rep.device)
        pair_repr = self._make_pair_representation(rep[src_idx], rep[dst_idx])
        stats = {
            "lineage_k_hop": self._lineage_k_hop,
            "lineage_num_sources_sampled": len(sampled_sources),
            "lineage_num_pos_ancestor": pos_ancestor,
            "lineage_num_pos_descendant": pos_descendant,
            "lineage_num_neg": len(negative_pairs),
            "lineage_num_skipped": 0,
            "lineage_bfs_truncated_count": bfs_truncated_count,
        }
        return pair_repr, labels, stats

    def _compute_causal_direction_loss(self, g, rep, edge_set, src_list, dst_list):
        pair_repr, labels, stats = self._sample_causal_direction_pairs(g, rep, edge_set, src_list, dst_list)
        if pair_repr is None or labels is None:
            return torch.tensor(0.0, device=rep.device), stats
        logits = self.causal_direction_head(pair_repr)
        return self.causal_direction_loss(logits, labels), stats

    def _compute_lineage_loss(self, g, rep, adjacency):
        pair_repr, labels, stats = self._build_khop_reachability_samples(g, rep, adjacency)
        if pair_repr is None or labels is None:
            return torch.tensor(0.0, device=rep.device), stats
        logits = self.lineage_head(pair_repr)
        return self.lineage_loss(logits, labels), stats

    def extract_edge_timestamps(self, g, candidate_keys):
        for key in candidate_keys:
            if key not in g.edata:
                continue
            values = g.edata[key]
            try:
                ts = values.reshape(-1).float()
            except (TypeError, ValueError, RuntimeError):
                continue
            if ts.numel() != g.num_edges():
                continue
            if torch.isnan(ts).any() or torch.isinf(ts).any():
                continue
            return ts, key
        if self._time_bucket_missing_policy == "fail":
            raise ValueError(
                "B4 requires existing timestamp edge attribute, but no valid timestamp field "
                f"was found in the current graph. Checked candidates: {candidate_keys}"
            )
        raise NotImplementedError

    def _normalize_timestamps(self, timestamps):
        median_value = float(torch.median(timestamps).item()) if timestamps.numel() > 0 else 0.0
        if median_value > 1e15:
            return timestamps / 1e9, "ns"
        if median_value > 1e12:
            return timestamps / 1e3, "ms"
        return timestamps, "s"

    def _bucketize_delta_t(self, delta_t):
        for idx, boundary in enumerate(self._time_bucket_boundaries):
            if delta_t <= boundary:
                return idx
        return len(self._time_bucket_boundaries)

    def _build_time_bucket_targets(self, g, rep):
        timestamps, timestamp_attr_used = self.extract_edge_timestamps(g, self._time_bucket_attr_candidates)
        timestamps, time_unit_detected = self._normalize_timestamps(timestamps)
        src_nodes, dst_nodes = g.edges()
        sorted_edge_idx = torch.argsort(timestamps)
        last_seen_time = {}
        valid_edge_indices = []
        bucket_labels = []
        bucket_counts = [0 for _ in range(self._time_bucket_num_classes)]

        sorted_edge_idx_cpu = sorted_edge_idx.detach().cpu().tolist()
        src_cpu = src_nodes.detach().cpu().tolist()
        dst_cpu = dst_nodes.detach().cpu().tolist()
        timestamps_cpu = timestamps.detach().cpu().tolist()

        for edge_idx in sorted_edge_idx_cpu:
            src = int(src_cpu[edge_idx])
            dst = int(dst_cpu[edge_idx])
            edge_time = float(timestamps_cpu[edge_idx])
            prev_candidates = []
            if src in last_seen_time:
                prev_candidates.append(last_seen_time[src])
            if dst in last_seen_time:
                prev_candidates.append(last_seen_time[dst])
            if prev_candidates:
                prev_t = max(prev_candidates)
                delta_t = max(edge_time - prev_t, 0.0)
                bucket = self._bucketize_delta_t(delta_t)
                valid_edge_indices.append(edge_idx)
                bucket_labels.append(bucket)
                bucket_counts[bucket] += 1
            last_seen_time[src] = edge_time
            last_seen_time[dst] = edge_time

        num_valid = len(valid_edge_indices)
        if num_valid < self._time_bucket_min_samples:
            stats = {
                "split": "train",
                "timestamp_attr_used": timestamp_attr_used,
                "time_unit_detected": time_unit_detected,
                "num_graphs_seen": 1,
                "num_graphs_with_timestamp": 1,
                "num_valid_temporal_edges": num_valid,
                "num_sampled_temporal_edges": 0,
                "num_skipped_graphs": 1,
            }
            for idx, count in enumerate(bucket_counts):
                stats[f"bucket_{idx}_count"] = count
                stats[f"bucket_{idx}_ratio"] = (count / num_valid) if num_valid > 0 else 0.0
            return None, None, stats

        sampled_count = min(num_valid, self._time_bucket_sample_size)
        sample_perm = torch.randperm(num_valid, device=rep.device)[:sampled_count]
        valid_edge_idx_tensor = torch.tensor(valid_edge_indices, dtype=torch.long, device=rep.device)
        bucket_label_tensor = torch.tensor(bucket_labels, dtype=torch.long, device=rep.device)
        sampled_edge_idx = valid_edge_idx_tensor[sample_perm]
        sampled_bucket_labels = bucket_label_tensor[sample_perm]
        sampled_src = src_nodes[sampled_edge_idx].long()
        sampled_dst = dst_nodes[sampled_edge_idx].long()
        pair_z = torch.cat(
            [
                rep[sampled_src],
                rep[sampled_dst],
                torch.abs(rep[sampled_src] - rep[sampled_dst]),
                rep[sampled_src] * rep[sampled_dst],
            ],
            dim=-1,
        )
        stats = {
            "split": "train",
            "timestamp_attr_used": timestamp_attr_used,
            "time_unit_detected": time_unit_detected,
            "num_graphs_seen": 1,
            "num_graphs_with_timestamp": 1,
            "num_valid_temporal_edges": num_valid,
            "num_sampled_temporal_edges": sampled_count,
            "num_skipped_graphs": 0,
        }
        for idx, count in enumerate(bucket_counts):
            stats[f"bucket_{idx}_count"] = count
            stats[f"bucket_{idx}_ratio"] = (count / num_valid) if num_valid > 0 else 0.0
        return pair_z, sampled_bucket_labels, stats

    def stable_hash(self, token):
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        return int(digest, 16)

    def infer_node_type(self, g, node_id):
        return self._infer_node_type_from_id(int(g.ndata["type"][node_id].item()))

    def _infer_node_type_from_id(self, node_type_id):
        node_type_id = int(node_type_id)
        if node_type_id == 0:
            return "process"
        if node_type_id == 1:
            return "file"
        if node_type_id == 4:
            return "network"
        if node_type_id == 5:
            return "session"
        return f"node_type_{node_type_id}"

    def infer_edge_token(self, g, edge_id):
        if "type" in g.edata:
            return f"edge_type_{int(g.edata['type'][edge_id].item())}"
        if "attr" in g.edata:
            attr = g.edata["attr"][edge_id].detach().cpu().view(-1)
            if attr.numel() > 0:
                return f"edge_attr_{int(torch.argmax(attr).item())}"
        return "edge_unknown"

    def _graph_cache_key(self, g):
        src, dst = g.edges(order="eid")
        src = src.detach().cpu()
        dst = dst.detach().cpu()
        head = min(16, src.numel())
        node_type_sum = int(g.ndata["type"].sum().item()) if "type" in g.ndata else 0
        signature = [
            str(int(g.num_nodes())),
            str(int(g.num_edges())),
            str(node_type_sum),
        ]
        for idx in range(head):
            signature.append(f"{int(src[idx].item())}->{int(dst[idx].item())}")
        return "|".join(signature)

    def _build_reverse_adjacency(self, g):
        key = self._graph_cache_key(g)
        cached = self._root_context_graph_cache.get(key)
        if cached is not None:
            return key, cached
        src, dst = g.edges(order="eid")
        src_list = src.detach().cpu().tolist()
        dst_list = dst.detach().cpu().tolist()
        reverse_adj = [[] for _ in range(g.num_nodes())]
        node_type_ids = g.ndata["type"].detach().cpu().tolist()
        edge_tokens = [self.infer_edge_token(g, edge_id) for edge_id in range(g.num_edges())]
        for edge_id, (u, v) in enumerate(zip(src_list, dst_list)):
            reverse_adj[int(v)].append((int(u), edge_id))
        for node_id in range(len(reverse_adj)):
            reverse_adj[node_id].sort(key=lambda item: (item[0], item[1]))
        cached = {
            "reverse_adj": reverse_adj,
            "node_type_ids": node_type_ids,
            "edge_tokens": edge_tokens,
        }
        self._root_context_graph_cache[key] = cached
        return key, cached

    def _bounded_reverse_bfs(self, reverse_adj, center_nodes, k_hop, max_frontier):
        results = {}
        total_edges_visited = 0
        frontier_truncated_count = 0
        for center in center_nodes:
            center = int(center)
            visited = {center}
            frontier = [center]
            traversed = []
            for hop in range(1, k_hop + 1):
                next_frontier = []
                hop_edges = []
                for cur in frontier:
                    for parent, edge_id in reverse_adj[cur]:
                        total_edges_visited += 1
                        hop_edges.append((int(parent), int(cur), int(edge_id), hop))
                        if parent not in visited:
                            visited.add(parent)
                            next_frontier.append(int(parent))
                next_frontier = sorted(dict.fromkeys(next_frontier))
                if len(next_frontier) > max_frontier:
                    next_frontier = next_frontier[:max_frontier]
                    frontier_truncated_count += 1
                traversed.extend(hop_edges)
                frontier = next_frontier
                if not frontier:
                    break
            results[center] = traversed
        return results, frontier_truncated_count, total_edges_visited

    def _select_root_context_nodes(self, g, mask_nodes):
        num_nodes = int(g.num_nodes())
        if num_nodes <= self._root_context_node_sample_size:
            return torch.arange(num_nodes, device=g.device, dtype=torch.long)
        node_types = g.ndata["type"]
        mask_set = set(int(x) for x in mask_nodes.detach().cpu().tolist())
        categories = self._categorize_node_types(node_types).detach().cpu().tolist()
        buckets = OrderedDict((name, {"masked": [], "other": []}) for name in self._mask_rate_by_category.keys())
        for node_id, category_id in enumerate(categories):
            category_name = list(self._mask_rate_by_category.keys())[int(category_id)]
            if node_id in mask_set:
                buckets[category_name]["masked"].append(node_id)
            else:
                buckets[category_name]["other"].append(node_id)
        selected = []
        per_category_target = max(1, self._root_context_node_sample_size // max(1, len(buckets)))
        for category_name, payload in buckets.items():
            masked_nodes = payload["masked"]
            other_nodes = payload["other"]
            selected.extend(masked_nodes[:per_category_target])
            if len(selected) >= self._root_context_node_sample_size:
                break
            remaining = max(0, per_category_target - len(masked_nodes[:per_category_target]))
            if remaining > 0:
                selected.extend(other_nodes[:remaining])
            if len(selected) >= self._root_context_node_sample_size:
                break
        if len(selected) < self._root_context_node_sample_size:
            leftovers = []
            for payload in buckets.values():
                leftovers.extend(payload["masked"][per_category_target:])
                leftovers.extend(payload["other"][per_category_target:])
            selected.extend(leftovers[: self._root_context_node_sample_size - len(selected)])
        selected = sorted(dict.fromkeys(selected))[: self._root_context_node_sample_size]
        return torch.tensor(selected, dtype=torch.long, device=g.device)

    def _build_root_context_targets(self, g, rep, mask_nodes):
        cache_key, graph_cache = self._build_reverse_adjacency(g)
        sampled_nodes = self._select_root_context_nodes(g, mask_nodes)
        if int(sampled_nodes.numel()) < self._root_context_min_nodes:
            raise ValueError(
                "B8 requires root context targets from official graph edges, "
                f"but only {int(sampled_nodes.numel())} sampled nodes are available (< {self._root_context_min_nodes})."
            )
        bfs_results, frontier_truncated_count, edges_visited = self._bounded_reverse_bfs(
            graph_cache["reverse_adj"],
            sampled_nodes.detach().cpu().tolist(),
            self._root_context_k_hop,
            self._root_context_max_frontier,
        )
        targets = torch.zeros((int(sampled_nodes.numel()), self._root_context_hash_buckets), dtype=torch.float32, device=rep.device)
        unique_tokens = set()
        total_tokens = 0
        root_none_count = 0
        bucket_nonempty = set()
        node_type_ids = graph_cache["node_type_ids"]
        edge_tokens = graph_cache["edge_tokens"]
        for row_idx, node_id in enumerate(sampled_nodes.detach().cpu().tolist()):
            traversed = bfs_results[int(node_id)]
            tokens = []
            for src_id, dst_id, edge_id, hop in traversed:
                src_type = self._infer_node_type_from_id(node_type_ids[src_id])
                dst_type = self._infer_node_type_from_id(node_type_ids[dst_id])
                parts = [src_type]
                if self._root_context_include_edge:
                    parts.append(edge_tokens[edge_id])
                parts.append(dst_type)
                if self._root_context_include_hop:
                    parts.append(f"h{hop}")
                tokens.append("_".join(parts))
                if len(tokens) >= self._root_context_max_tokens_per_node:
                    break
            if not tokens:
                node_type = self._infer_node_type_from_id(node_type_ids[node_id])
                tokens = [f"ROOT_NONE_{node_type}"]
                root_none_count += 1
            for token in tokens:
                unique_tokens.add(token)
                bucket = self.stable_hash(token) % self._root_context_hash_buckets
                targets[row_idx, bucket] = 1.0
                bucket_nonempty.add(int(bucket))
            total_tokens += len(tokens)
        collision_estimated = max(0, len(unique_tokens) - len(bucket_nonempty))
        stats = {
            "split": "train",
            "num_graphs_seen": 1,
            "num_graphs_with_edges": 1 if g.num_edges() > 0 else 0,
            "num_nodes_seen": int(g.num_nodes()),
            "num_nodes_sampled": int(sampled_nodes.numel()),
            "num_nodes_with_upstream_context": int(sampled_nodes.numel()) - root_none_count,
            "num_root_none_nodes": int(root_none_count),
            "num_root_context_tokens": int(total_tokens),
            "avg_tokens_per_node": float(total_tokens / max(1, int(sampled_nodes.numel()))),
            "unique_token_count_estimated": int(len(unique_tokens)),
            "hash_bucket_count": int(self._root_context_hash_buckets),
            "hash_bucket_nonempty_count": int(len(bucket_nonempty)),
            "hash_collision_estimated": int(collision_estimated),
            "k_hop": int(self._root_context_k_hop),
            "frontier_truncated_count": int(frontier_truncated_count),
            "root_context_num_edges_visited": int(edges_visited),
            "graph_cache_key": cache_key,
        }
        return sampled_nodes, targets, stats

    def _compute_root_context_loss(self, g, rep, mask_nodes):
        sampled_nodes, targets, stats = self._build_root_context_targets(g, rep, mask_nodes)
        logits = self.root_context_head(rep[sampled_nodes])
        pos_count = float(targets.sum().item())
        neg_count = float(targets.numel() - pos_count)
        pos_weight_value = 1.0
        if self._root_context_use_pos_weight and pos_count > 0:
            pos_weight_value = max(1.0, min(self._root_context_pos_weight_max, neg_count / pos_count))
        pos_weight = torch.full((self._root_context_hash_buckets,), pos_weight_value, dtype=rep.dtype, device=rep.device)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        loss = loss_fn(logits, targets)
        stats.update(
            {
                "loss_root_context": float(loss.detach().item()),
                "pos_weight": float(pos_weight_value),
                "root_context_num_nodes": int(sampled_nodes.numel()),
                "root_context_num_tokens": int(stats["num_root_context_tokens"]),
                "root_context_avg_tokens_per_node": float(stats["avg_tokens_per_node"]),
                "root_context_num_root_none": int(stats["num_root_none_nodes"]),
                "root_context_num_skipped": 0,
                "root_context_frontier_truncated_count": int(stats["frontier_truncated_count"]),
                "root_context_pos_weight": float(pos_weight_value),
                "root_context_hash_buckets": int(self._root_context_hash_buckets),
                "root_context_k_hop": int(self._root_context_k_hop),
            }
        )
        return loss, stats

    def compute_loss(self, g):
        self._last_root_context_stats = None
        # Feature Reconstruction
        pre_use_g, (mask_nodes, keep_nodes) = self.encoding_mask_noise(g, self._mask_rate)
        pre_use_x = pre_use_g.ndata['attr'].to(pre_use_g.device)
        use_g = pre_use_g
        enc_rep, all_hidden = self.encoder(use_g, pre_use_x, return_hidden=True)
        enc_rep = torch.cat(all_hidden, dim=1)
        rep = self.encoder_to_decoder(enc_rep)

        recon = self.decoder(pre_use_g, rep)
        x_init = g.ndata['attr'][mask_nodes]
        x_rec = recon[mask_nodes]
        loss_feature = self.criterion(x_rec, x_init)
        loss = loss_feature
        loss_multiview = torch.tensor(0.0, device=g.device)
        if self._use_multiview_remask and self._num_remask_views > 0:
            view_losses = []
            for _ in range(self._num_remask_views):
                remasked_rep = self._apply_latent_remask(rep)
                remask_recon = self.decoder(pre_use_g, remasked_rep)
                remask_x_rec = remask_recon[mask_nodes]
                view_losses.append(self.criterion(remask_x_rec, x_init))
            loss_multiview = torch.stack(view_losses).mean()

        # Structural Reconstruction
        threshold = min(10000, g.num_nodes())

        negative_edge_pairs = dgl.sampling.global_uniform_negative_sampling(g, threshold)
        positive_edge_indices = random.sample(range(g.number_of_edges()), threshold)
        positive_edge_pairs = (g.edges()[0][positive_edge_indices], g.edges()[1][positive_edge_indices])
        sample_src = enc_rep[torch.cat([positive_edge_pairs[0], negative_edge_pairs[0]])].to(g.device)
        sample_dst = enc_rep[torch.cat([positive_edge_pairs[1], negative_edge_pairs[1]])].to(g.device)
        y_pred = self.edge_recon_fc(torch.cat([sample_src, sample_dst], dim=-1)).squeeze(-1)
        y = torch.cat([torch.ones(len(positive_edge_pairs[0])), torch.zeros(len(negative_edge_pairs[0]))]).to(
            g.device)
        loss_structure = self.recon_loss(y_pred, y)
        loss_official = loss_feature + loss_structure
        loss = loss_official + self._multiview_loss_weight * loss_multiview
        loss_edge_type = torch.tensor(0.0, device=g.device)
        edge_type_acc = 0.0
        if self._use_edge_type_recon:
            positive_edge_idx = torch.tensor(positive_edge_indices, dtype=torch.long, device=g.device)
            positive_src = enc_rep[positive_edge_pairs[0]].to(g.device)
            positive_dst = enc_rep[positive_edge_pairs[1]].to(g.device)
            edge_repr = torch.cat(
                [positive_src, positive_dst, positive_src * positive_dst, torch.abs(positive_src - positive_dst)],
                dim=-1
            )
            edge_logits = self.edge_type_decoder(edge_repr)
            edge_labels = self._build_edge_type_labels(g, positive_edge_idx)
            loss_edge_type = self.edge_type_loss(edge_logits, edge_labels)
            loss = loss + self._edge_type_loss_weight * loss_edge_type
            edge_pred = edge_logits.argmax(dim=-1)
            edge_type_acc = float((edge_pred == edge_labels).float().mean().item())
        loss_causal_direction = torch.tensor(0.0, device=g.device)
        loss_lineage = torch.tensor(0.0, device=g.device)
        self._last_causal_lineage_stats = None
        causal_lineage_stats = {
            "split": "train",
            "num_graphs_seen": 1,
            "num_graphs_with_edges": 1 if g.number_of_edges() > 0 else 0,
            "num_edges_seen": int(g.number_of_edges()),
            "num_edges_sampled": 0,
            "causal_direction_num_pos": 0,
            "causal_direction_num_reverse_neg": 0,
            "causal_direction_num_random_neg": 0,
            "causal_direction_num_skipped": 0,
            "lineage_k_hop": self._lineage_k_hop,
            "lineage_num_sources_sampled": 0,
            "lineage_num_pos_ancestor": 0,
            "lineage_num_pos_descendant": 0,
            "lineage_num_neg": 0,
            "lineage_num_skipped": 0,
            "lineage_bfs_truncated_count": 0,
            "loss_causal_direction": 0.0,
            "loss_lineage": 0.0,
        }
        if self._use_causal_lineage_recon:
            edge_set, adjacency, src_list, dst_list = self._build_directed_edge_set(g)
            loss_causal_direction, causal_stats = self._compute_causal_direction_loss(g, rep, edge_set, src_list, dst_list)
            loss_lineage, lineage_stats = self._compute_lineage_loss(g, rep, adjacency)
            loss = loss + self._causal_direction_loss_weight * loss_causal_direction
            loss = loss + self._lineage_loss_weight * loss_lineage
            causal_lineage_stats.update({
                "num_edges_seen": causal_stats["num_edges_seen"],
                "num_edges_sampled": causal_stats["num_edges_sampled"],
                "causal_direction_num_pos": causal_stats["causal_direction_num_pos"],
                "causal_direction_num_reverse_neg": causal_stats["causal_direction_num_reverse_neg"],
                "causal_direction_num_random_neg": causal_stats["causal_direction_num_random_neg"],
                "causal_direction_num_skipped": causal_stats["causal_direction_num_skipped"],
                "lineage_k_hop": lineage_stats["lineage_k_hop"],
                "lineage_num_sources_sampled": lineage_stats["lineage_num_sources_sampled"],
                "lineage_num_pos_ancestor": lineage_stats["lineage_num_pos_ancestor"],
                "lineage_num_pos_descendant": lineage_stats["lineage_num_pos_descendant"],
                "lineage_num_neg": lineage_stats["lineage_num_neg"],
                "lineage_num_skipped": lineage_stats["lineage_num_skipped"],
                "lineage_bfs_truncated_count": lineage_stats["lineage_bfs_truncated_count"],
                "loss_causal_direction": float(loss_causal_direction.detach().item()),
                "loss_lineage": float(loss_lineage.detach().item()),
            })
            self._last_causal_lineage_stats = causal_lineage_stats
        loss_time_bucket = torch.tensor(0.0, device=g.device)
        time_bucket_num_samples = 0
        time_bucket_num_skipped_batches = 0
        time_bucket_attr_used = ""
        time_unit_detected = ""
        self._last_time_bucket_stats = None
        if self._use_time_bucket_recon:
            pair_z, time_bucket_labels, time_bucket_stats = self._build_time_bucket_targets(g, rep)
            self._last_time_bucket_stats = time_bucket_stats
            time_bucket_attr_used = time_bucket_stats["timestamp_attr_used"]
            time_unit_detected = time_bucket_stats["time_unit_detected"]
            time_bucket_num_samples = int(time_bucket_stats["num_sampled_temporal_edges"])
            time_bucket_num_skipped_batches = int(time_bucket_stats["num_skipped_graphs"])
            if pair_z is not None and time_bucket_labels is not None:
                time_logits = self.time_bucket_head(pair_z)
                loss_time_bucket = self.time_bucket_loss(time_logits, time_bucket_labels)
                loss = loss + self._time_bucket_loss_weight * loss_time_bucket
        loss_root_context = torch.tensor(0.0, device=g.device)
        if self._use_root_context_recon:
            loss_root_context, root_context_stats = self._compute_root_context_loss(g, rep, mask_nodes)
            loss = loss + self._root_context_loss_weight * loss_root_context
            self._last_root_context_stats = root_context_stats
        else:
            self._last_root_context_stats = {
                "split": "train",
                "num_graphs_seen": 1,
                "num_graphs_with_edges": 1 if g.num_edges() > 0 else 0,
                "num_nodes_seen": int(g.num_nodes()),
                "num_nodes_sampled": 0,
                "num_nodes_with_upstream_context": 0,
                "num_root_none_nodes": 0,
                "num_root_context_tokens": 0,
                "avg_tokens_per_node": 0.0,
                "unique_token_count_estimated": 0,
                "hash_bucket_count": int(self._root_context_hash_buckets),
                "hash_bucket_nonempty_count": 0,
                "hash_collision_estimated": 0,
                "k_hop": int(self._root_context_k_hop),
                "frontier_truncated_count": 0,
                "root_context_num_edges_visited": 0,
                "loss_root_context": 0.0,
                "pos_weight": 1.0,
                "root_context_num_nodes": 0,
                "root_context_num_tokens": 0,
                "root_context_avg_tokens_per_node": 0.0,
                "root_context_num_root_none": 0,
                "root_context_num_skipped": 1,
                "root_context_frontier_truncated_count": 0,
                "root_context_pos_weight": 1.0,
                "root_context_hash_buckets": int(self._root_context_hash_buckets),
                "root_context_k_hop": int(self._root_context_k_hop),
            }
        self._last_train_stats = {
            "loss_feature_reconstruction": float(loss_feature.detach().item()),
            "loss_structure_reconstruction": float(loss_structure.detach().item()),
            "loss_official": float(loss_official.detach().item()),
            "loss_total": float(loss.detach().item()),
            "loss_edge_type": float(loss_edge_type.detach().item()),
            "loss_multiview": float(loss_multiview.detach().item()),
            "loss_causal_direction": float(loss_causal_direction.detach().item()),
            "loss_lineage": float(loss_lineage.detach().item()),
            "loss_time_bucket": float(loss_time_bucket.detach().item()),
            "loss_root_context": float(loss_root_context.detach().item()),
            "edge_type_acc": edge_type_acc,
            "time_bucket_num_samples": time_bucket_num_samples,
            "time_bucket_num_skipped_batches": time_bucket_num_skipped_batches,
            "time_bucket_attr_used": time_bucket_attr_used,
            "time_unit_detected": time_unit_detected,
        }
        return loss

    def embed(self, g):
        x = g.ndata['attr'].to(g.device)
        rep = self.encoder(g, x)
        return rep

    @property
    def enc_params(self):
        return self.encoder.parameters()

    @property
    def dec_params(self):
        return chain(*[self.encoder_to_decoder.parameters(), self.decoder.parameters()])
