import torch
from typing import Optional, Tuple

from torch._inductor.vtc.layout import (
    VirtualTensor,
)


_AUTOTUNE_CONFIGS_2D = """\
def get_cuda_autotune_config():
    return [
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=8),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=5, num_warps=2),
        triton.Config({'BLOCK_SIZE_M': 32, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=5, num_warps=2),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=8),
        triton.Config({'BLOCK_SIZE_M': 256, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=8),
        triton.Config({'BLOCK_SIZE_M': 256, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
    ]
"""

_AUTOTUNE_CONFIGS_3D = """\
def get_cuda_autotune_config():
    return [
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 256, 'BLOCK_K': 64, 'GROUP_M': 8}, num_stages=3, num_warps=8),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 256, 'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64, 'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 128, 'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 32, 'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 32, 'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=5, num_warps=2),
        triton.Config({'BLOCK_M': 32, 'BLOCK_N': 64, 'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=5, num_warps=2),
    ]
"""


class VirtualMatMulTemplate:

    def __init__(self, a: VirtualTensor, b: VirtualTensor, c: VirtualTensor):
        assert a.layout.ndim == 2
        assert b.layout.ndim == 2
        assert c.layout.ndim == 2
        self.a = a
        self.b = b
        self.c = c

    def render(self) -> str:
        code = "import torch\nimport triton\nimport triton.language as tl\n\n"
        code += _AUTOTUNE_CONFIGS_2D + "\n"
        code += self._gen_kernel()
        code += self._gen_launch()
        return code

    def _gen_kernel(self) -> str:
        a_params = self.a.gen_kernel_param_names('a')
        b_params = self.b.gen_kernel_param_names('b')
        c_params = self.c.gen_kernel_param_names('c')
        constexpr = [
            'BLOCK_SIZE_M: tl.constexpr', 'BLOCK_SIZE_N: tl.constexpr',
            'BLOCK_SIZE_K: tl.constexpr', 'GROUP_SIZE_M: tl.constexpr',
        ]
        all_params = a_params + b_params + c_params + ['M', 'N', 'K'] + constexpr
        sig = ', '.join(all_params)

        c = "@triton.autotune(\n"
        c += "    configs=get_cuda_autotune_config(),\n"
        c += "    key=['M', 'N', 'K'],\n"
        c += ")\n@triton.jit\n"
        c += f"def matmul_kernel({sig}):\n"

        c += "    pid = tl.program_id(axis=0)\n"
        c += "    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)\n"
        c += "    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)\n"
        c += "    num_pid_in_group = GROUP_SIZE_M * num_pid_n\n"
        c += "    group_id = pid // num_pid_in_group\n"
        c += "    first_pid_m = group_id * GROUP_SIZE_M\n"
        c += "    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)\n"
        c += "    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)\n"
        c += "    pid_n = (pid % num_pid_in_group) // group_size_m\n\n"

        c += self.a.gen_block_ptr_code(
            'a_block_ptr', 'a', tile_dims=[0, 1],
            dim_size_exprs=['M', 'K'],
            offset_exprs=['pid_m * BLOCK_SIZE_M', '0'],
            block_shape_exprs=['BLOCK_SIZE_M', 'BLOCK_SIZE_K'],
        )
        c += self.b.gen_block_ptr_code(
            'b_block_ptr', 'b', tile_dims=[0, 1],
            dim_size_exprs=['K', 'N'],
            offset_exprs=['0', 'pid_n * BLOCK_SIZE_N'],
            block_shape_exprs=['BLOCK_SIZE_K', 'BLOCK_SIZE_N'],
        )

        c += "    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)\n"
        c += "    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):\n"
        c += "        a = tl.load(a_block_ptr, boundary_check=(0, 1))\n"
        c += "        b = tl.load(b_block_ptr, boundary_check=(0, 1))\n"
        c += "        accumulator = tl.dot(a, b, accumulator)\n"
        c += "        a_block_ptr = tl.advance(a_block_ptr, (0, BLOCK_SIZE_K))\n"
        c += "        b_block_ptr = tl.advance(b_block_ptr, (BLOCK_SIZE_K, 0))\n\n"

        c += "    c = accumulator.to(c_ptr_0.dtype.element_ty)\n"
        if len(self.c.layout.segments) == 1:
            c += self.c.gen_block_ptr_code(
                'c_block_ptr', 'c', tile_dims=[0, 1],
                dim_size_exprs=['M', 'N'],
                offset_exprs=['pid_m * BLOCK_SIZE_M', 'pid_n * BLOCK_SIZE_N'],
                block_shape_exprs=['BLOCK_SIZE_M', 'BLOCK_SIZE_N'],
            )
            c += "    tl.store(c_block_ptr, c, boundary_check=(0, 1))\n\n"
        else:
            c += self.c.gen_multi_segment_store(
                'c', tile_dims=[0, 1],
                offset_exprs=['pid_m * BLOCK_SIZE_M', 'pid_n * BLOCK_SIZE_N'],
                block_shape_exprs=['BLOCK_SIZE_M', 'BLOCK_SIZE_N'],
                value_expr='c',
                dim_size_exprs=['M', 'N'],
            )
        return c

    def _gen_launch(self) -> str:
        c = "def virtual_matmul(A, B, C):\n"
        c += "    M = A.layout.dims_virtual[0]\n"
        c += "    K = A.layout.dims_virtual[1]\n"
        c += "    N = B.layout.dims_virtual[1]\n"
        c += '    grid = lambda META: (triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),)\n'
        c += "    matmul_kernel[grid](\n"
        c += "        *A.get_launch_args(), *B.get_launch_args(), *C.get_launch_args(),\n"
        c += "        M, N, K,\n"
        c += "    )\n"
        c += "    return C\n"
        return c


class VirtualBatchedMatMulTemplate:

    def __init__(self, a: VirtualTensor, b: VirtualTensor, c: VirtualTensor):
        ndim = a.layout.ndim
        assert ndim >= 3
        assert b.layout.ndim == ndim
        assert c.layout.ndim == ndim
        for i in range(ndim - 2):
            assert (
                a.layout.dims_virtual[i]
                == b.layout.dims_virtual[i]
                == c.layout.dims_virtual[i]
            )
        self.a = a
        self.b = b
        self.c = c
        self.ndim = ndim
        self.batch_ndim = ndim - 2
        self.batch_dims = list(a.layout.dims_virtual[:self.batch_ndim])

    def render(self) -> str:
        code = "import torch\nimport triton\nimport triton.language as tl\n\n"
        code += _AUTOTUNE_CONFIGS_3D + "\n"
        code += self._gen_kernel()
        code += self._gen_launch()
        return code

    def _gen_kernel(self) -> str:
        a_params = self.a.gen_kernel_param_names('a')
        b_params = self.b.gen_kernel_param_names('b')
        c_params = self.c.gen_kernel_param_names('c')
        constexpr = [
            'BLOCK_M: tl.constexpr', 'BLOCK_N: tl.constexpr',
            'BLOCK_K: tl.constexpr', 'GROUP_M: tl.constexpr',
        ]
        all_params = a_params + b_params + c_params + ['_M', '_N', '_K'] + constexpr
        sig = ', '.join(all_params)

        c = "@triton.autotune(\n"
        c += "    configs=get_cuda_autotune_config(),\n"
        c += "    key=['_M', '_N', '_K'],\n"
        c += ")\n@triton.jit\n"
        c += f"def bmm_kernel({sig}):\n"
        c += "    M = _M\n    N = _N\n    K = _K\n\n"

        c += "    pid = tl.program_id(0)\n"
        c += "    grid_m = (M + BLOCK_M - 1) // BLOCK_M\n"
        c += "    grid_n = (N + BLOCK_N - 1) // BLOCK_N\n"
        c += "    width = GROUP_M * grid_n\n"
        c += "    group_id = pid // width\n"
        c += "    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)\n"
        c += "    pid_m = group_id * GROUP_M + (pid % group_size)\n"
        c += "    pid_n = (pid % width) // (group_size)\n"

        c += "    _pid_batch = tl.program_id(1)\n"
        for i in range(self.batch_ndim):
            trailing = 1
            for j in range(i + 1, self.batch_ndim):
                trailing *= self.batch_dims[j]
            size = self.batch_dims[i]
            if trailing == 1 and size == 1:
                c += f"    idx_b{i} = 0\n"
            elif trailing == 1:
                c += f"    idx_b{i} = _pid_batch % {size}\n"
            elif i == 0:
                c += f"    idx_b{i} = _pid_batch // {trailing}\n"
            else:
                c += f"    idx_b{i} = (_pid_batch // {trailing}) % {size}\n"
        c += "\n"

        batch_scalar = [(i, f'idx_b{i}') for i in range(self.batch_ndim)]
        m_dim = self.batch_ndim
        k_dim = self.batch_ndim + 1
        c += self.a.gen_block_ptr_code(
            'a_block_ptr', 'a', tile_dims=[m_dim, k_dim],
            dim_size_exprs=['M', 'K'],
            offset_exprs=['pid_m * BLOCK_M', '0'],
            block_shape_exprs=['BLOCK_M', 'BLOCK_K'],
            scalar_dims=batch_scalar,
        )
        c += self.b.gen_block_ptr_code(
            'b_block_ptr', 'b', tile_dims=[m_dim, k_dim],
            dim_size_exprs=['K', 'N'],
            offset_exprs=['0', 'pid_n * BLOCK_N'],
            block_shape_exprs=['BLOCK_K', 'BLOCK_N'],
            scalar_dims=batch_scalar,
        )

        c += "    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)\n"
        c += "    for k in range(0, tl.cdiv(K, BLOCK_K)):\n"
        c += "        a = tl.load(a_block_ptr, boundary_check=(0, 1))\n"
        c += "        b = tl.load(b_block_ptr, boundary_check=(0, 1))\n"
        c += "        acc += tl.dot(a, b)\n"
        c += "        a_block_ptr = tl.advance(a_block_ptr, (0, BLOCK_K))\n"
        c += "        b_block_ptr = tl.advance(b_block_ptr, (BLOCK_K, 0))\n\n"

        c += "    out = acc.to(c_ptr_0.dtype.element_ty)\n"
        if len(self.c.layout.segments) == 1:
            c += self.c.gen_block_ptr_code(
                'c_block_ptr', 'c', tile_dims=[m_dim, k_dim],
                dim_size_exprs=['M', 'N'],
                offset_exprs=['pid_m * BLOCK_M', 'pid_n * BLOCK_N'],
                block_shape_exprs=['BLOCK_M', 'BLOCK_N'],
                scalar_dims=batch_scalar,
            )
            c += "    tl.store(c_block_ptr, out, boundary_check=(0, 1))\n\n"
        else:
            c += self.c.gen_multi_segment_store(
                'c', tile_dims=[m_dim, k_dim],
                offset_exprs=['pid_m * BLOCK_M', 'pid_n * BLOCK_N'],
                block_shape_exprs=['BLOCK_M', 'BLOCK_N'],
                value_expr='out',
                dim_size_exprs=['M', 'N'],
                scalar_dims=batch_scalar,
            )
        return c

    def _gen_launch(self) -> str:
        m_dim = self.batch_ndim
        k_dim = self.batch_ndim + 1
        c = "def virtual_batched_matmul(A, B, C):\n"
        c += "    batch_total = 1\n"
        for i in range(self.batch_ndim):
            c += f"    batch_total *= A.layout.dims_virtual[{i}]\n"
        c += f"    M = A.layout.dims_virtual[{m_dim}]\n"
        c += f"    K = A.layout.dims_virtual[{k_dim}]\n"
        c += f"    N = B.layout.dims_virtual[{k_dim}]\n"
        c += '    grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]), batch_total)\n'
        c += "    bmm_kernel[grid](\n"
        c += "        *A.get_launch_args(), *B.get_launch_args(), *C.get_launch_args(),\n"
        c += "        M, N, K,\n"
        c += "    )\n"
        c += "    return C\n"
        return c


def _conv_autotune_src(m: int, n: int, k: int) -> str:
    from torch._inductor.kernel.conv import platform_configs

    def _npow2(x: int) -> int:
        x = max(int(x), 1)
        return 1 << (x - 1).bit_length()

    mc, nc, kc = max(_npow2(m), 16), max(_npow2(n), 16), max(_npow2(k), 16)
    seen = set()
    lines = ["def get_conv_autotune_config():", "    return ["]
    for bm, bn, bk, num_stages, num_warps in platform_configs:
        bm, bn, bk = min(bm, mc), min(bn, nc), min(bk, kc)
        key = (bm, bn, bk, num_stages, num_warps)
        if key in seen:
            continue
        seen.add(key)
        lines.append(
            f"        triton.Config({{'BLOCK_M': {bm}, 'BLOCK_N': {bn}, "
            f"'BLOCK_K': {bk}}}, num_stages={num_stages}, num_warps={num_warps}),"
        )
    lines.append("    ]")
    return "\n".join(lines) + "\n"


_ACT_CODE = {
    "silu": "{a} = {a} * tl.sigmoid({a})",
    "relu": "{a} = tl.maximum({a}, 0.0)",
    "sigmoid": "{a} = tl.sigmoid({a})",
    "tanh": "{a} = 2.0 * tl.sigmoid(2.0 * {a}) - 1.0",
    "gelu": "{a} = 0.5 * {a} * (1.0 + tl.math.erf({a} * 0.7071067811865476))",
}


class VirtualConvTemplate:

    def __init__(
        self,
        a: VirtualTensor,
        b: VirtualTensor,
        c: VirtualTensor,
        *,
        stride: Tuple[int, int] = (1, 1),
        padding: Tuple[int, int] = (0, 0),
        dilation: Tuple[int, int] = (1, 1),
        groups: int = 1,
        kernel_hw: Optional[Tuple[int, int]] = None,
        operands: Tuple[VirtualTensor, ...] = (),
        epilogue: Tuple = (),
        allow_tf32: bool = True,
    ):
        assert a.layout.ndim == 4
        assert b.layout.ndim == 4
        assert c.layout.ndim == 4
        assert groups == 1
        if len(c.layout.segments) > 1:
            assert c.layout.split_dim == 1
        assert len(a.layout.segments) == 1
        assert all(bd.dim == 0 for bd in a.layout.segments[0].affine.biases)
        assert not any(s.affine.biases for s in b.layout.segments)
        for op in operands:
            assert op.layout.ndim in (1, 4)
            assert len(op.layout.segments) == 1
        self.a = a
        self.b = b
        self.c = c
        self.stride = tuple(stride)
        self.padding = tuple(padding)
        self.dilation = tuple(dilation)
        self.groups = groups
        self.operands = tuple(operands)
        self.epilogue = tuple(epilogue)
        self.allow_tf32 = bool(allow_tf32)

        self.N = int(a.layout.dims_virtual[0])
        self.IN_C = int(a.layout.dims_virtual[1])
        self.IN_H = int(a.layout.dims_virtual[2])
        self.IN_W = int(a.layout.dims_virtual[3])
        self.OUT_C = int(c.layout.dims_virtual[1])
        self.OUT_H = int(c.layout.dims_virtual[2])
        self.OUT_W = int(c.layout.dims_virtual[3])
        if kernel_hw is not None:
            self.KH, self.KW = int(kernel_hw[0]), int(kernel_hw[1])
        else:
            self.KH = int(b.layout.dims_virtual[2])
            self.KW = int(b.layout.dims_virtual[3])

    def render(self) -> str:
        code = "import torch\nimport triton\nimport triton.language as tl\n\n"
        code += _conv_autotune_src(self.N * self.OUT_H * self.OUT_W, self.OUT_C, self.IN_C) + "\n"
        code += self._gen_kernel()
        code += self._gen_launch()
        return code

    def _gen_kernel(self) -> str:
        x_params = self.a.gen_kernel_param_names('x')
        w_params = self.b.gen_kernel_param_names('w')
        c_params = self.c.gen_kernel_param_names('c')
        op_params = []
        for k, op in enumerate(self.operands):
            op_params += op.gen_kernel_param_names(f'e{k}')
        constexpr = [
            'BLOCK_M: tl.constexpr', 'BLOCK_N: tl.constexpr', 'BLOCK_K: tl.constexpr',
        ]
        all_params = x_params + w_params + c_params + op_params + constexpr
        sig = ', '.join(all_params)

        c = "@triton.autotune(\n    configs=get_conv_autotune_config(),\n    key=[],\n)\n@triton.jit\n"
        c += f"def conv_kernel({sig}):\n"
        c += f"    BATCH: tl.constexpr = {self.N}\n"
        c += f"    IN_C: tl.constexpr = {self.IN_C}\n"
        c += f"    IN_H: tl.constexpr = {self.IN_H}\n"
        c += f"    IN_W: tl.constexpr = {self.IN_W}\n"
        c += f"    OUT_C: tl.constexpr = {self.OUT_C}\n"
        c += f"    OUT_H: tl.constexpr = {self.OUT_H}\n"
        c += f"    OUT_W: tl.constexpr = {self.OUT_W}\n"
        c += f"    KERNEL_H: tl.constexpr = {self.KH}\n"
        c += f"    KERNEL_W: tl.constexpr = {self.KW}\n"
        c += f"    PADDING_H: tl.constexpr = {self.padding[0]}\n"
        c += f"    PADDING_W: tl.constexpr = {self.padding[1]}\n"
        c += f"    STRIDE_H: tl.constexpr = {self.stride[0]}\n"
        c += f"    STRIDE_W: tl.constexpr = {self.stride[1]}\n"
        c += f"    DIL_H: tl.constexpr = {self.dilation[0]}\n"
        c += f"    DIL_W: tl.constexpr = {self.dilation[1]}\n"
        c += "    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)\n"
        c += "    idx_y_w = nhw % OUT_W\n"
        c += "    nh = nhw // OUT_W\n"
        c += "    idx_y_h = nh % OUT_H\n"
        c += "    idx_n = nh // OUT_H\n"
        c += "    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)\n"
        x_terms = ["idx_n * x_ms_0_0"]
        for bk, bd in enumerate(self.a.layout.segments[0].affine.biases):
            x_terms.append(f"(idx_n // {bd.divisor}) * x_b_mul_0_{bk}")
        c += f"    x_base = x_ptr_0 + x_off_0 + ({' + '.join(x_terms)})[:, None]\n"
        c += "    w_base = w_ptr_0 + w_off_0 + (idx_y_c * w_ms_0_0)[None, :]\n"
        c += "    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)\n"
        c += "    BLOCK_K_COUNT: tl.constexpr = (IN_C + BLOCK_K - 1) // BLOCK_K\n"
        c += "    for ijk in range(KERNEL_H * KERNEL_W * BLOCK_K_COUNT):\n"
        c += "        k = (ijk % BLOCK_K_COUNT) * BLOCK_K\n"
        c += "        ij = ijk // BLOCK_K_COUNT\n"
        c += "        i = ij // KERNEL_W\n"
        c += "        j = ij % KERNEL_W\n"
        c += "        idx_x_h = i * DIL_H - PADDING_H + idx_y_h * STRIDE_H\n"
        c += "        idx_x_w = j * DIL_W - PADDING_W + idx_y_w * STRIDE_W\n"
        c += "        idx_x_c = tl.arange(0, BLOCK_K) + k\n"
        c += ("        x_ptrs = x_base + ((idx_x_h * x_ms_0_2)[:, None] "
              "+ (idx_x_w * x_ms_0_3)[:, None] + (idx_x_c * x_ms_0_1)[None, :])\n")
        c += ("        mask_x = (idx_n < BATCH)[:, None] & (idx_x_h >= 0)[:, None] "
              "& (idx_x_h < IN_H)[:, None] & (idx_x_w >= 0)[:, None] "
              "& (idx_x_w < IN_W)[:, None] & (idx_x_c < IN_C)[None, :]\n")
        c += "        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)\n"
        c += ("        w_ptrs = w_base + ((idx_x_c * w_ms_0_1)[:, None] "
              "+ i * w_ms_0_2 + j * w_ms_0_3)\n")
        c += "        mask_w = (idx_x_c[:, None] < IN_C) & (idx_y_c[None, :] < OUT_C)\n"
        c += "        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)\n"
        c += f"        acc += tl.dot(matrix_x, matrix_w, allow_tf32={self.allow_tf32})\n"
        c += ("    mask = (idx_n < BATCH)[:, None] & (idx_y_h < OUT_H)[:, None] "
              "& (idx_y_w < OUT_W)[:, None] & (idx_y_c < OUT_C)[None, :]\n")
        c += "    o_n = idx_n[:, None]\n"
        c += "    o_c = idx_y_c[None, :]\n"
        c += "    o_h = idx_y_h[:, None]\n"
        c += "    o_w = idx_y_w[:, None]\n"
        c += self._gen_epilogue()
        c += "    out_val = acc.to(c_ptr_0.dtype.element_ty)\n"
        c += self._gen_store()
        return c

    def _gen_epilogue(self) -> str:
        c = ""
        for step in self.epilogue:
            if step[0] == "act":
                c += "    " + _ACT_CODE[step[1]].format(a="acc") + "\n"
                continue
            k = step[1]
            pfx = f"e{k}"
            sym = "+" if step[0] == "add" else "*"
            if self.operands[k].layout.ndim == 1:
                c += (f"    {pfx}_v = tl.load({pfx}_ptr_0 + {pfx}_off_0 "
                      f"+ idx_y_c * {pfx}_ms_0_0, mask=idx_y_c < OUT_C, other=0.0)\n")
                c += f"    acc = acc {sym} {pfx}_v[None, :]\n"
            else:
                c += (f"    {pfx}_a = {pfx}_ptr_0 + {pfx}_off_0 + o_n * {pfx}_ms_0_0 "
                      f"+ o_c * {pfx}_ms_0_1 + o_h * {pfx}_ms_0_2 + o_w * {pfx}_ms_0_3\n")
                c += f"    {pfx}_v = tl.load({pfx}_a, mask=mask, other=0.0)\n"
                c += f"    acc = acc {sym} {pfx}_v\n"
        return c

    def _gen_store(self) -> str:
        nseg = len(self.c.layout.segments)

        def addr(i: int) -> str:
            oc = "o_c" if i == 0 else f"(o_c - c_sp_{i})"
            return (f"c_ptr_{i} + c_off_{i} + o_n * c_ms_{i}_0 + {oc} * c_ms_{i}_1 "
                    f"+ o_h * c_ms_{i}_2 + o_w * c_ms_{i}_3")

        if nseg == 1:
            return (f"    store_addr = {addr(0)}\n"
                    "    tl.store(store_addr, out_val, mask=mask)\n")
        expr = f"({addr(nseg - 1)})"
        for i in range(nseg - 2, -1, -1):
            expr = f"tl.where(o_c < c_sp_{i + 1}, ({addr(i)}), {expr})"
        return (f"    store_addr = {expr}\n"
                "    tl.store(store_addr, out_val, mask=mask)\n")

    def _gen_launch(self) -> str:
        e_names = [f"E{k}" for k in range(len(self.operands))]
        e_sig = "".join(f", {n}" for n in e_names)
        e_pass = "".join(f", *{n}.get_launch_args()" for n in e_names)
        c = f"def virtual_conv(X, W, C{e_sig}):\n"
        c += "    N = C.layout.dims_virtual[0]\n"
        c += "    OC = C.layout.dims_virtual[1]\n"
        c += "    OH = C.layout.dims_virtual[2]\n"
        c += "    OW = C.layout.dims_virtual[3]\n"
        c += "    M = N * OH * OW\n"
        c += ('    grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]), '
              'triton.cdiv(OC, META["BLOCK_N"]))\n')
        c += "    conv_kernel[grid](\n"
        c += f"        *X.get_launch_args(), *W.get_launch_args(), *C.get_launch_args(){e_pass},\n"
        c += "    )\n"
        c += "    return C\n"
        return c
