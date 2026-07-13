import torch
from typing import List, Optional, Tuple


class DivBias:
    """One floor-division bias term: phys_addr += (idx[dim] // divisor) * multiplier.

    Captures the only non-affine case in the mapping function.
    """

    def __init__(self, dim: int, divisor: int, multiplier: int):
        self.dim = int(dim)
        self.divisor = int(divisor)
        self.multiplier = int(multiplier)

    def __repr__(self):
        return (
            f"DivBias(dim={self.dim}, divisor={self.divisor}, "
            f"multiplier={self.multiplier})"
        )

    def __eq__(self, other):
        if not isinstance(other, DivBias):
            return False
        return (
            self.dim == other.dim
            and self.divisor == other.divisor
            and self.multiplier == other.multiplier
        )

    def __hash__(self):
        return hash((self.dim, self.divisor, self.multiplier))


class AffineMap:

    def __init__(
        self,
        strides: List[int],
        offset: int = 0,
        biases: Optional[List["DivBias"]] = None,
    ):
        self.strides = list(strides)
        self.offset = offset
        self.biases = list(biases) if biases else []

    def __repr__(self):
        if self.biases:
            return (
                f"AffineMap(strides={self.strides}, offset={self.offset}, "
                f"biases={self.biases})"
            )
        return f"AffineMap(strides={self.strides}, offset={self.offset})"


class Segment:

    def __init__(self, ptr_idx: int, affine: AffineMap):
        self.ptr_idx = ptr_idx
        self.affine = affine

    def __repr__(self):
        return f"Segment(ptr_idx={self.ptr_idx}, affine={self.affine})"


class VirtualLayout:

    def __init__(
        self,
        dims_virtual: List[int],
        segments: List[Segment],
        split_dim: int = -1,
        split_points: Optional[List[int]] = None,
    ):
        self.ndim = len(dims_virtual)
        self.dims_virtual = list(dims_virtual)
        self.segments = list(segments)
        self.split_dim = split_dim

        if split_points is not None:
            self.split_points = list(split_points)
        else:
            self.split_points = [0, dims_virtual[0]] if dims_virtual else [0]

        assert len(segments) >= 1
        if len(segments) > 1:
            assert split_dim >= 0
            assert len(self.split_points) == len(segments) + 1
        for seg in segments:
            assert len(seg.affine.strides) == self.ndim

    def __repr__(self):
        return (
            f"VirtualLayout(dims={self.dims_virtual}, "
            f"segments={self.segments}, split_dim={self.split_dim})"
        )


class VirtualTensor:

    def __init__(
        self,
        physical_tensors: List[torch.Tensor],
        layout: VirtualLayout,
        suffix: str,
    ):
        self.physical_tensors = physical_tensors
        self.layout = layout
        self.suffix = suffix

    @staticmethod
    def from_physical(tensor: torch.Tensor, suffix: str) -> "VirtualTensor":
        layout = VirtualLayout(
            dims_virtual=list(tensor.shape),
            segments=[Segment(ptr_idx=0, affine=AffineMap(list(tensor.stride()), 0))],
        )
        return VirtualTensor([tensor], layout, suffix)


    def _scalar_idx_expr_map(
        self, scalar_dims: Optional[List[Tuple[int, str]]]
    ) -> dict:
        return dict(scalar_dims) if scalar_dims else {}

    def _bias_contribution_for_segment(
        self,
        seg_idx: int,
        prefix: str,
        tile_dims: List[int],
        scalar_dims: Optional[List[Tuple[int, str]]],
    ) -> List[str]:
        seg = self.layout.segments[seg_idx]
        biases = seg.affine.biases
        if not biases:
            return []
        scalar_dim_to_expr = self._scalar_idx_expr_map(scalar_dims)
        out_parts: List[str] = []
        for b_idx, b in enumerate(biases):
            assert b.dim not in tile_dims
            assert b.dim in scalar_dim_to_expr
            idx_expr = scalar_dim_to_expr[b.dim]
            out_parts.append(
                f"(({idx_expr}) // {b.divisor}) * {prefix}_b_mul_{seg_idx}_{b_idx}"
            )
        return out_parts

    def gen_block_ptr_code(
        self,
        var_name: str,
        prefix: str,
        tile_dims: List[int],
        dim_size_exprs: List[str],
        offset_exprs: List[str],
        block_shape_exprs: List[str],
        scalar_dims: Optional[List[Tuple[int, str]]] = None,
        indent: str = '    ',
    ) -> str:
        nseg = len(self.layout.segments)
        sd = self.layout.split_dim
        ntile = len(tile_dims)

        assert nseg == 1

        base_parts = [f"{prefix}_ptr_0", f"{prefix}_off_0"]
        if scalar_dims:
            for dim_idx, off_expr in scalar_dims:
                base_parts.append(f"{off_expr} * {prefix}_ms_0_{dim_idx}")
        base_parts.extend(
            self._bias_contribution_for_segment(0, prefix, tile_dims, scalar_dims)
        )
        base = " + ".join(base_parts)

        shape_parts = list(dim_size_exprs)
        stride_parts = [f"{prefix}_ms_0_{td}" for td in tile_dims]
        offset_parts = list(offset_exprs)
        order = tuple(range(ntile - 1, -1, -1))

        return (
            f"{indent}{var_name} = tl.make_block_ptr("
            f"base={base}, "
            f"shape=({', '.join(shape_parts)},), "
            f"strides=({', '.join(stride_parts)},), "
            f"offsets=({', '.join(offset_parts)},), "
            f"block_shape=({', '.join(block_shape_exprs)},), "
            f"order={order})\n"
        )

    def gen_multi_segment_store(
        self,
        prefix: str,
        tile_dims: List[int],
        offset_exprs: List[str],
        block_shape_exprs: List[str],
        value_expr: str,
        dim_size_exprs: List[str],
        scalar_dims: Optional[List[Tuple[int, str]]] = None,
        indent: str = '    ',
    ) -> str:
        nseg = len(self.layout.segments)
        sd = self.layout.split_dim
        ntile = len(tile_dims)

        td_to_ti = {td: ti for ti, td in enumerate(tile_dims)}

        split_expr = None
        if sd in td_to_ti:
            split_expr = offset_exprs[td_to_ti[sd]]
        elif scalar_dims:
            for dim_idx, off_expr in scalar_dims:
                if dim_idx == sd:
                    split_expr = off_expr
                    break
        assert split_expr is not None

        code = ''
        offs_names = []
        for ti in range(ntile):
            name = f"_offs_t{ti}"
            offs_names.append(name)
            expr = f"{offset_exprs[ti]} + tl.arange(0, {block_shape_exprs[ti]})"
            code += f"{indent}{name} = {expr}\n"

        mask_parts = []
        for ti in range(ntile):
            shaped = offs_names[ti]
            if ntile == 2:
                shaped = f"{shaped}[:, None]" if ti == 0 else f"{shaped}[None, :]"
            mask_parts.append(f"({shaped} < {dim_size_exprs[ti]})")
        code += f"{indent}_mask = {' & '.join(mask_parts)}\n"

        for i in range(nseg):
            if i == 0:
                code += f"{indent}if {split_expr} < {prefix}_sp_1:\n"
            elif i < nseg - 1:
                code += f"{indent}elif {split_expr} < {prefix}_sp_{i + 1}:\n"
            else:
                code += f"{indent}else:\n"

            ind = indent + '    '
            base_parts = [f"{prefix}_ptr_{i}", f"{prefix}_off_{i}"]
            if scalar_dims:
                for dim_idx, off_expr in scalar_dims:
                    base_parts.append(f"{off_expr} * {prefix}_ms_{i}_{dim_idx}")
            base_parts.extend(
                self._bias_contribution_for_segment(i, prefix, tile_dims, scalar_dims)
            )
            base = " + ".join(base_parts)

            ptr_parts = [base]
            for ti, td in enumerate(tile_dims):
                if td == sd and i > 0:
                    offs = f"({offs_names[ti]} - {prefix}_sp_{i})"
                else:
                    offs = offs_names[ti]
                if ntile == 2:
                    offs = f"{offs}[:, None]" if ti == 0 else f"{offs}[None, :]"
                ptr_parts.append(f"{offs} * {prefix}_ms_{i}_{td}")
            code += f"{ind}_ptrs = {' + '.join(ptr_parts)}\n"

        code += f"{indent}tl.store(_ptrs, {value_expr}, mask=_mask)\n"
        return code


    def _param_names(self) -> List[str]:
        nseg = len(self.layout.segments)
        ndim = self.layout.ndim
        names: List[str] = []
        for i in range(nseg):
            names.append(f"ptr_{i}")
        for i in range(nseg):
            names.append(f"off_{i}")
            for d in range(ndim):
                names.append(f"ms_{i}_{d}")
        if nseg > 1:
            for i in range(1, nseg):
                names.append(f"sp_{i}")
            names.append("split_idx")
        for d in range(ndim):
            names.append(f"offs_d{d}")
        return names

    def _gen_ptr_expr(self, seg_idx: int) -> str:
        ndim = self.layout.ndim
        sd = self.layout.split_dim
        nseg = len(self.layout.segments)
        parts = [f"ptr_{seg_idx}", f"off_{seg_idx}"]
        for d in range(ndim):
            if d == sd and seg_idx > 0 and nseg > 1:
                parts.append(f"(offs_d{d} - sp_{seg_idx}) * ms_{seg_idx}_{d}")
            else:
                parts.append(f"offs_d{d} * ms_{seg_idx}_{d}")
        return " + ".join(parts)

    def code_gen_load_v(self) -> str:
        nseg = len(self.layout.segments)
        params = self._param_names() + ["mask"]
        sig = ", ".join(params)
        code = f"@triton.jit\ndef load_v_{self.suffix}({sig}):\n"
        if nseg == 1:
            code += f"\tptrs = {self._gen_ptr_expr(0)}\n"
            code += "\treturn tl.load(ptrs, mask=mask, other=0.0)\n\n"
        else:
            for i in range(nseg):
                if i == 0:
                    code += f"\tif split_idx < sp_1:\n"
                elif i < nseg - 1:
                    code += f"\telif split_idx < sp_{i + 1}:\n"
                else:
                    code += "\telse:\n"
                code += f"\t\tptrs = {self._gen_ptr_expr(i)}\n"
            code += "\treturn tl.load(ptrs, mask=mask, other=0.0)\n\n"
        return code

    def code_gen_store_v(self) -> str:
        nseg = len(self.layout.segments)
        params = self._param_names() + ["value", "mask"]
        sig = ", ".join(params)
        code = f"@triton.jit\ndef store_v_{self.suffix}({sig}):\n"
        if nseg == 1:
            code += f"\tptrs = {self._gen_ptr_expr(0)}\n"
            code += "\ttl.store(ptrs, value, mask=mask)\n\n"
        else:
            for i in range(nseg):
                if i == 0:
                    code += f"\tif split_idx < sp_1:\n"
                elif i < nseg - 1:
                    code += f"\telif split_idx < sp_{i + 1}:\n"
                else:
                    code += "\telse:\n"
                code += f"\t\tptrs = {self._gen_ptr_expr(i)}\n"
            code += "\ttl.store(ptrs, value, mask=mask)\n\n"
        return code


    def gen_kernel_param_names(self, prefix: str) -> List[str]:
        nseg = len(self.layout.segments)
        ndim = self.layout.ndim
        names: List[str] = []
        for i in range(nseg):
            names.append(f"{prefix}_ptr_{i}")
        for i in range(nseg):
            names.append(f"{prefix}_off_{i}")
            for d in range(ndim):
                names.append(f"{prefix}_ms_{i}_{d}")
        if nseg > 1:
            for i in range(1, nseg):
                names.append(f"{prefix}_sp_{i}")
        for i, seg in enumerate(self.layout.segments):
            for b_idx, _b in enumerate(seg.affine.biases):
                names.append(f"{prefix}_b_mul_{i}_{b_idx}")
        return names

    def get_launch_args(self) -> list:
        args: list = []
        for seg in self.layout.segments:
            args.append(self.physical_tensors[seg.ptr_idx])
        for seg in self.layout.segments:
            args.append(seg.affine.offset)
            args.extend(seg.affine.strides)
        if len(self.layout.segments) > 1:
            for sp in self.layout.split_points[1:-1]:
                args.append(sp)
        for seg in self.layout.segments:
            for b in seg.affine.biases:
                args.append(b.multiplier)
        return args
