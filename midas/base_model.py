import re
import torch


class BaseModel(torch.nn.Module):
    def load(self, path):
        """Load model from file with timm >= 0.9 state_dict compatibility."""
        parameters = torch.load(path, map_location=torch.device("cpu"), weights_only=False)

        if "optimizer" in parameters:
            parameters = parameters["model"]

        model_state = self.state_dict()
        adapted = {}

        # Swin / SwinV2 in timm >= 0.9 moved downsample from end of layers.0/1/2 to start of layers.1/2/3
        has_new_swin_downsample = any(
            k.startswith("pretrained.model.layers.3.downsample.") for k in model_state
        )
        has_old_swin_downsample = any(
            k.startswith("pretrained.model.layers.0.downsample.") for k in parameters
        )
        has_new_head_fc = "pretrained.model.head.fc.weight" in model_state

        for key, value in parameters.items():
            new_key = key
            if has_new_swin_downsample and has_old_swin_downsample:
                m = re.match(r"^(pretrained\.model\.layers\.)([012])(\.downsample\..+)$", new_key)
                if m:
                    new_key = f"{m.group(1)}{int(m.group(2)) + 1}{m.group(3)}"
            if has_new_head_fc and new_key in ("pretrained.model.head.weight", "pretrained.model.head.bias"):
                new_key = new_key.replace("pretrained.model.head.", "pretrained.model.head.fc.", 1)

            # Drop non-persistent buffers removed in timm >= 0.9 (e.g. relative_position_index, attn_mask)
            if new_key not in model_state and (
                new_key.endswith(".relative_position_index") or new_key.endswith(".attn_mask")
            ):
                continue

            adapted[new_key] = value

        self.load_state_dict(adapted, strict=True)
