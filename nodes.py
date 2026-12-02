import numpy as np
import torch
from PIL import Image
from .seg_core import labels_from_output, masks_from_labels

_PIPE_CACHE = {}


def _get_pipe(device):
    key = ("mask2former", device)
    if key not in _PIPE_CACHE:
        try:
            from anime_seg import AnimeSegPipeline
        except ImportError as e:
            raise RuntimeError(
                "anime_seg is not installed in this ComfyUI environment. "
                "Install it via ComfyUI-Manager 'Install PIP packages' "
                "(package name: anime_seg), then restart ComfyUI."
            ) from e
        pipe = AnimeSegPipeline.from_mask2former()
        if device == "cuda":
            pipe = pipe.to("cuda")
        _PIPE_CACHE[key] = pipe
    return _PIPE_CACHE[key]


class AnimeSegParts:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "device": (["cuda", "cpu"], {"default": "cuda"}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK", "MASK", "MASK", "MASK", "MASK", "MASK", "MASK")
    RETURN_NAMES = ("part_map", "hair", "skin_all", "face", "skin", "eyes",
                    "clothes", "accessory")
    FUNCTION = "run"
    CATEGORY = "manga"

    def run(self, image, device):
        pipe = _get_pipe(device)
        arr = (image.cpu().numpy() * 255).astype(np.uint8)
        maps, collected = [], {k: [] for k in
                               ("hair", "skin_all", "face", "skin", "eyes",
                                "clothes", "accessory")}
        for i in range(arr.shape[0]):
            src = Image.fromarray(arr[i])
            out = pipe(src)
            if not isinstance(out, Image.Image):
                out = Image.fromarray(np.asarray(out))
            if out.size != src.size:
                out = out.resize(src.size, Image.NEAREST)
            maps.append(np.asarray(out.convert("RGB")).astype(np.float32) / 255.0)
            masks = masks_from_labels(labels_from_output(np.asarray(out)))
            for k in collected:
                collected[k].append(masks[k])
        result = [torch.from_numpy(np.stack(maps))]
        for k in ("hair", "skin_all", "face", "skin", "eyes", "clothes",
                  "accessory"):
            result.append(torch.from_numpy(np.stack(collected[k])))
        return tuple(result)


NODE_CLASS_MAPPINGS = {"AnimeSegParts": AnimeSegParts}
NODE_DISPLAY_NAME_MAPPINGS = {"AnimeSegParts": "Anime Seg Parts (part masks)"}
