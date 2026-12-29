"""Describe the logical outputs of the kernels emitted by TinyNet-C's Plan."""

from math import isqrt


class LayerProfile:
    def __init__(self, plan, buffers, layers):
        self.buffers = buffers
        self.layers = layers
        # The validated graph's convolution order matches the Plan's unpack order.
        self.weight_names = {
            unpack.args[0]: name
            for name, unpack in zip((*plan.convs, "classifier"), plan.init, strict=True)
        }
        self.stage, self.block = "Entrée", ""
        self.maps = {}

    def group(self, weights):
        name = self.weight_names[weights.packed]
        if name.startswith("blocks."):
            _, stage, block, _ = name.split(".", 3)
            self.stage, self.block = f"Étape {int(stage) + 1}", f"Bloc {int(block) + 1}"
        elif name == "conv_head":
            self.stage, self.block = "Classification", ""
        return name

    def feature_map(self, buffer, side, channels, stride):
        output = {
            "offset": self.buffers[buffer],
            "side": side,
            "channels": channels,
            "stride": stride,
        }
        self.maps[buffer] = output
        return output

    def describe(self, op):
        match op.name, op.args:
            case "patches", ():
                yield (
                    "Préparation de l’entrée",
                    "patches",
                    self.feature_map("expanded", 112, 27, 27),
                )
            case "pointwise", (_, dst, pixels, _, stride, weights):
                weight = self.group(weights)
                if weight == "conv_stem":
                    label = "Convolution initiale 3 × 3"
                elif weight == "conv_head":
                    label = "Convolution 1 × 1"
                elif weight.startswith("blocks.0.") or weight.endswith(".conv_pwl"):
                    label = "Projection 1 × 1"
                else:
                    label = "Expansion 1 × 1"
                yield (
                    label,
                    "pointwise",
                    self.feature_map(dst, isqrt(pixels), weights.rows, stride),
                )
            case "spatial", (_, side, stride, kernel, step, weights):
                self.group(weights)
                yield (
                    f"Conv. par canal {kernel} × {kernel}",
                    "depthwise",
                    self.feature_map("depth", side // step, weights.rows, stride),
                )
            case "silu", (buffer, _):
                yield "SiLU", "silu", self.maps[buffer]
            case "excite", (_, _, _, reduce, expand):
                yield "Attention · moyenne", "pool", expand.rows
                yield "Attention · réduction", "dense", reduce.rows
                yield "Attention · SiLU", "silu", reduce.rows
                yield "Attention · expansion", "dense", expand.rows
                yield "Attention · sigmoïde", "sigmoid", expand.rows
                yield "Attention · pondération", "scale", self.maps["depth"]
            case "residual", (dst, _, _):
                yield "Addition résiduelle", "residual", self.maps[dst]
            case "pool", (src, _, _):
                yield "Moyenne globale", "pool", self.maps[src]["channels"]
            case "dense", (_, _, _, _, weights):
                yield "Scores des classes", "dense", weights.rows
            case _:
                raise ValueError("Missing profile description for " + op.name)

    def emit(self, module, run, op, calls):
        for (kernel, args), (label, kind, output) in zip(
            calls, self.describe(op), strict=True
        ):
            entry = f"layer{len(self.layers)}"
            module.function(entry, export=True)(*args, module.call(kernel))
            run(module.call(entry))
            layer = {
                "name": label,
                "op": kind,
                "stage": self.stage,
                "block": self.block,
            }
            if isinstance(output, int):
                unit = "valeur" if output == 1 else "valeurs"
                layer["shape"] = f"{output} {unit}"
            else:
                side, channels = output["side"], output["channels"]
                layer["shape"] = f"{side} × {side} × {channels}"
                layer["map"] = output
            self.layers.append(layer)
