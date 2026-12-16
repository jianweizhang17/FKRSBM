import os

import numpy as np
import torch


level_vertices_nums = [12, 42, 162, 642, 2562, 10242, 40962]
abs_dir = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CACHE_PATH = os.path.join(abs_dir, "ico_level_cache.npz")


def load_level_data(cache_path=DEFAULT_CACHE_PATH):
    """Load precomputed icosahedral mesh vertices, 1-ring neighbor orders, and upsampling indices."""
    if not os.path.exists(cache_path):
        raise FileNotFoundError(
            f"Missing cache file: {cache_path}. "
            "Please provide ico_level_cache.npz in aux_data."
        )

    level_data = {}
    with np.load(cache_path, allow_pickle=False) as cache:
        if "level_vertices_nums" in cache:
            cached_counts = cache["level_vertices_nums"].tolist()
            if cached_counts != level_vertices_nums:
                raise ValueError(
                    "Cached level_vertices_nums do not match expected values: "
                    f"{cached_counts} vs {level_vertices_nums}"
                )

        for level_idx, n_verts in enumerate(level_vertices_nums):
            verts_key = f"verts_{level_idx}"
            ico_key = f"ico_order_{level_idx}"
            if verts_key not in cache or ico_key not in cache:
                raise KeyError(f"Missing keys in cache: {verts_key}, {ico_key}")

            entry = {
                "verts": torch.from_numpy(np.array(cache[verts_key], copy=True)).float(),
                "verts_num": n_verts,
                "ico_order": np.array(cache[ico_key], copy=True),
            }

            if level_idx > 0:
                top_key = f"upconv_top_index_{level_idx}"
                down_key = f"upconv_down_index_{level_idx}"
                if top_key not in cache or down_key not in cache:
                    raise KeyError(f"Missing keys in cache: {top_key}, {down_key}")
                entry["upconv_top_index"] = np.array(cache[top_key], copy=True)
                entry["upconv_down_index"] = np.array(cache[down_key], copy=True)

            level_data[level_idx] = entry

    return level_data


level_data_dict = load_level_data()
