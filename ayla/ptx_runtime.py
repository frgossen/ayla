"""PTX custom calls: host-side glue for launching generated PTX kernels.

A :class:`PtxLauncher` bundles:
    - the PTX source (driver-JIT'd via ``cuModuleLoadDataEx``), or the cubin
      :func:`assemble_ptx` makes from it ahead of time, off the GPU,
    - a :class:`~ayla.ptx.PtxKernel` (entry point, grid/block/cluster dims,
      shared memory, and tensor-map setup),
    - the host-side wrapper that converts ``torch.Tensor`` args into kernel
      params and calls ``cuLaunchKernel`` on the current torch CUDA stream.

From the framework's perspective each instance is opaque: tensors in,
side-effects out.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from functools import cache
from math import prod
from pathlib import Path
from typing import Protocol, cast

import torch
from torch.utils.cpp_extension import load_inline

from .gpu_dialect import GmemTensorType, TmaDescType, physical_layout
from .ptx_codegen import PtxKernel



_LAUNCHER_CPP = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include <stdexcept>
#include <string>
#include <map>
#include <tuple>
#include <vector>

namespace py = pybind11;

static void cu_check(CUresult res, const char* expr) {
    if (res == CUDA_SUCCESS) return;
    const char* msg = nullptr;
    cuGetErrorString(res, &msg);
    throw std::runtime_error(
        std::string("CUDA driver error (") + expr + "): "
        + (msg ? msg : "unknown")
    );
}

#define CU_CHECK(expr) cu_check((expr), #expr)

static uintptr_t module_load_data(
    const std::string& ptx,
    int optimization_level
) {
    CUmodule mod = nullptr;
    // Emit line info during JIT so Nsight Compute can correlate the
    // generated PTX with the SASS in its source view.
    CUjit_option options[] = {
        CU_JIT_GENERATE_LINE_INFO,
        CU_JIT_OPTIMIZATION_LEVEL,
    };
    void* values[] = {
        reinterpret_cast<void*>(1),
        reinterpret_cast<void*>(static_cast<uintptr_t>(optimization_level)),
    };
    unsigned int num_options = optimization_level < 0 ? 1 : 2;
    CU_CHECK(cuModuleLoadDataEx(
        &mod, ptx.c_str(), num_options, options, values
    ));
    return reinterpret_cast<uintptr_t>(mod);
}

static void module_unload(uintptr_t handle) {
    auto mod = reinterpret_cast<CUmodule>(handle);
    CU_CHECK(cuModuleUnload(mod));
}

static uintptr_t module_get_function(
    uintptr_t module_handle, const std::string& name
) {
    auto mod = reinterpret_cast<CUmodule>(module_handle);
    CUfunction fn = nullptr;
    CU_CHECK(cuModuleGetFunction(&fn, mod, name.c_str()));
    return reinterpret_cast<uintptr_t>(fn);
}

static int resident_clusters(
    uintptr_t function_handle,
    std::tuple<int, int, int> block_dim,
    std::tuple<int, int, int> cluster_dim,
    unsigned int shared_mem_bytes
) {
    auto fn = reinterpret_cast<CUfunction>(function_handle);
    auto [bx, by, bz] = block_dim;
    auto [cx, cy, cz] = cluster_dim;
    if (cx * cy * cz == 1) {
        int blocks_per_sm, sms;
        CUdevice device;
        CU_CHECK(cuCtxGetDevice(&device));
        CU_CHECK(cuDeviceGetAttribute(
            &sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device));
        CU_CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, fn, bx * by * bz, shared_mem_bytes));
        return blocks_per_sm * sms;
    }

    // Keep the grid aligned to the compiled cluster shape and large enough
    // that the number of jobs in the actual launch cannot cap occupancy.
    CUlaunchConfig config{};
    config.gridDimX = cx * 4096;
    config.gridDimY = cy;
    config.gridDimZ = cz;
    config.blockDimX = bx;
    config.blockDimY = by;
    config.blockDimZ = bz;
    config.sharedMemBytes = shared_mem_bytes;
    // PTX declares the required dimensions with .reqnctapercluster.
    int clusters;
    CU_CHECK(cuOccupancyMaxActiveClusters(&clusters, fn, &config));
    return clusters;
}

static CUtensorMapL2promotion parse_l2_promotion(
    const std::string& l2_promotion
) {
    if (l2_promotion == "64B") return CU_TENSOR_MAP_L2_PROMOTION_L2_64B;
    if (l2_promotion == "128B") return CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
    if (l2_promotion == "256B") return CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
    TORCH_CHECK(l2_promotion.empty(), "unsupported TMA L2 promotion");
    return CU_TENSOR_MAP_L2_PROMOTION_NONE;
}

static CUtensorMap tensor_map_encode_tiled(
    const at::Tensor& tensor,
    const std::vector<int64_t>& tile_shape,
    CUtensorMapDataType dtype,
    CUtensorMapSwizzle swizzle,
    int64_t block_width,
    const std::string& block_order,
    const std::string& l2_promotion
) {
    int64_t logical_rank = tensor.dim();
    TORCH_CHECK(logical_rank >= 1 && logical_rank <= 5,
                "TMA tensors must have rank in [1, 5]");
    TORCH_CHECK(static_cast<int64_t>(tile_shape.size()) == logical_rank,
                "TMA tile rank must match tensor rank");
    TORCH_CHECK(tensor.stride(logical_rank - 1) == 1,
                "TMA tensors must be contiguous in their innermost dimension");

    std::vector<cuuint64_t> global_dim;
    std::vector<cuuint64_t> global_strides;
    std::vector<cuuint32_t> box_dim;
    int64_t tensor_map_rank = logical_rank;

    if (block_width > 0) {
        TORCH_CHECK(logical_rank >= 2 && logical_rank <= 4,
                    "blocked TMA layouts require logical rank in [2, 4]");
        TORCH_CHECK(tensor.size(logical_rank - 1) % block_width == 0,
                    "tensor columns must be divisible by TMA block width");
        TORCH_CHECK(tile_shape[logical_rank - 1] % block_width == 0,
                    "tile columns must be divisible by TMA block width");
        TORCH_CHECK(block_order == "row_major" || block_order == "block_major",
                    "unsupported TMA blocked layout order");

        bool block_major = block_order == "block_major";
        auto rows = tensor.size(logical_rank - 2);
        auto blocks = tensor.size(logical_rank - 1) / block_width;
        auto tile_rows = tile_shape[logical_rank - 2];
        auto tile_blocks = tile_shape[logical_rank - 1] / block_width;
        global_dim = {
            static_cast<cuuint64_t>(block_width),
            static_cast<cuuint64_t>(block_major ? rows : blocks),
            static_cast<cuuint64_t>(block_major ? blocks : rows),
        };
        global_strides = {
            static_cast<cuuint64_t>((block_major
                ? tensor.stride(logical_rank - 2) : block_width)
                * tensor.element_size()),
            static_cast<cuuint64_t>((block_major
                ? block_width : tensor.stride(logical_rank - 2))
                * tensor.element_size()),
        };
        box_dim = {
            static_cast<cuuint32_t>(block_width),
            static_cast<cuuint32_t>(block_major ? tile_rows : tile_blocks),
            static_cast<cuuint32_t>(block_major ? tile_blocks : tile_rows),
        };
        for (int64_t dim = logical_rank - 3; dim >= 0; --dim) {
            global_dim.push_back(static_cast<cuuint64_t>(tensor.size(dim)));
            global_strides.push_back(static_cast<cuuint64_t>(
                tensor.stride(dim) * tensor.element_size()));
            box_dim.push_back(static_cast<cuuint32_t>(tile_shape[dim]));
        }
        tensor_map_rank += 1;
    } else {
        for (int64_t dim = logical_rank - 1; dim >= 0; --dim) {
            global_dim.push_back(static_cast<cuuint64_t>(tensor.size(dim)));
            box_dim.push_back(static_cast<cuuint32_t>(tile_shape[dim]));
            if (dim != logical_rank - 1) {
                global_strides.push_back(static_cast<cuuint64_t>(
                    tensor.stride(dim) * tensor.element_size()));
            }
        }
    }

    std::vector<cuuint32_t> elem_strides(tensor_map_rank, 1);
    CUtensorMap map{};
    CU_CHECK(cuTensorMapEncodeTiled(
        &map, dtype, static_cast<cuuint32_t>(tensor_map_rank),
        tensor.data_ptr(), global_dim.data(), global_strides.data(),
        box_dim.data(), elem_strides.data(),
        CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
        parse_l2_promotion(l2_promotion),
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    ));
    return map;
}

// Return a stable pointer to a cached CUtensorMap, encoding it once per
// distinct (ptr, dtype, shape, row-stride, tile, swizzle). The descriptor
// is a pure function of those inputs, so a cache hit is byte-identical to a
// fresh encode — safe even when a device pointer is reused for a new tensor
// of the same layout (the map describes memory layout, not contents).
// std::map keeps element references stable across inserts, so the returned
// pointer stays valid for use as a kernel param. Calls are serialized by the
// Python GIL (this function never releases it).
static const CUtensorMap* tensor_map_cached(
    at::Tensor tensor,
    std::vector<int64_t> tile_shape,
    std::string swizzle,
    int64_t block_width,
    std::string block_order,
    std::string l2_promotion
) {
    TORCH_CHECK(tensor.is_cuda(), "tensor must be on CUDA");

    CUtensorMapDataType dtype;
    auto scalar_type = tensor.scalar_type();
    if (scalar_type == at::kFloat) dtype = CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
    else if (scalar_type == at::kHalf) dtype = CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
    else if (scalar_type == at::kBFloat16) dtype = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    else if (scalar_type == at::kDouble) dtype = CU_TENSOR_MAP_DATA_TYPE_FLOAT64;
    else if (scalar_type == at::kFloat8_e4m3fn || scalar_type == at::kFloat8_e5m2)
        dtype = CU_TENSOR_MAP_DATA_TYPE_UINT8;
    else TORCH_CHECK(false, "unsupported dtype for TMA descriptor");

    CUtensorMapSwizzle tensor_swizzle = CU_TENSOR_MAP_SWIZZLE_NONE;
    if (swizzle == "32B") tensor_swizzle = CU_TENSOR_MAP_SWIZZLE_32B;
    else if (swizzle == "64B") tensor_swizzle = CU_TENSOR_MAP_SWIZZLE_64B;
    else if (swizzle == "128B") tensor_swizzle = CU_TENSOR_MAP_SWIZZLE_128B;

    std::vector<int64_t> tensor_shape(
        tensor.sizes().begin(), tensor.sizes().end());
    std::vector<int64_t> tensor_strides(
        tensor.strides().begin(), tensor.strides().end());
    auto key = std::make_tuple(
        reinterpret_cast<uintptr_t>(tensor.data_ptr()),
        static_cast<int>(tensor.scalar_type()),
        tensor_shape, tensor_strides, tile_shape,
        swizzle, block_width, block_order, l2_promotion
    );
    static std::map<decltype(key), CUtensorMap> cache;
    auto it = cache.find(key);
    if (it == cache.end()) {
        CUtensorMap map = tensor_map_encode_tiled(
            tensor, tile_shape, dtype, tensor_swizzle,
            block_width, block_order, l2_promotion);
        it = cache.emplace(key, map).first;
    }
    return &it->second;
}

static void launch_kernel(
    uintptr_t function_handle,
    std::tuple<int, int, int> grid_dim,
    std::tuple<int, int, int> block_dim,
    py::list params,
    int64_t shared_mem_bytes,
    bool cooperative
) {
    auto fn = reinterpret_cast<CUfunction>(function_handle);

    // reserve() guarantees no reallocation, so &vec.back() pointers
    // stored in arg_ptrs remain valid for the lifetime of the vectors.
    size_t n = params.size();
    std::vector<int64_t> ptr_storage;
    std::vector<void*> arg_ptrs;
    ptr_storage.reserve(n);
    arg_ptrs.reserve(n);
    for (size_t i = 0; i < n; i++) {
        auto obj = params[i];
        if (py::isinstance<py::tuple>(obj)) {
            auto tup = obj.cast<py::tuple>();
            auto tensor = tup[0].cast<at::Tensor>();
            auto tile_shape = tup[1].cast<std::vector<int64_t>>();
            auto swizzle = tup[2].cast<std::string>();
            auto block_width = tup[3].cast<int64_t>();
            auto block_order = tup[4].cast<std::string>();
            auto l2_promotion = tup[5].cast<std::string>();
            arg_ptrs.push_back(const_cast<CUtensorMap*>(
                tensor_map_cached(
                    tensor, tile_shape, swizzle, block_width, block_order,
                    l2_promotion)));
        } else {
            auto t = obj.cast<at::Tensor>();
            ptr_storage.push_back(reinterpret_cast<int64_t>(t.data_ptr()));
            arg_ptrs.push_back(&ptr_storage.back());
        }
    }

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto [gx, gy, gz] = grid_dim;
    auto [bx, by, bz] = block_dim;
    if (cooperative) {
        CUdevice device;
        int supported = 0, sms = 0, blocks_per_sm = 0;
        CU_CHECK(cuCtxGetDevice(&device));
        CU_CHECK(cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, device));
        TORCH_CHECK(supported, "device does not support cooperative launch");
        CU_CHECK(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device));
        CU_CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, fn, bx * by * bz, shared_mem_bytes));
        TORCH_CHECK(static_cast<int64_t>(gx) * gy * gz <= static_cast<int64_t>(sms) * blocks_per_sm,
                    "cooperative grid exceeds resident capacity: ", gx * gy * gz,
                    " CTAs requested, ", sms * blocks_per_sm, " supported");
        CU_CHECK(cuLaunchCooperativeKernel(
            fn, gx, gy, gz, bx, by, bz,
            static_cast<unsigned int>(shared_mem_bytes), stream, arg_ptrs.data()));
    } else {
        CU_CHECK(cuLaunchKernel(
            fn, gx, gy, gz, bx, by, bz,
            static_cast<unsigned int>(shared_mem_bytes),
            stream, arg_ptrs.data(), /*extra=*/nullptr
        ));
    }
}

static uint64_t stream_capture_id() {
    CUstreamCaptureStatus status;
    cuuint64_t id = 0;
    CU_CHECK(cuStreamGetCaptureInfo(at::cuda::getCurrentCUDAStream().stream(), &status, &id,
        nullptr, nullptr,
#if CUDA_VERSION >= 13000
        nullptr, // CUDA 13 adds dependency edge data to the capture-info API.
#endif
        nullptr));
    return status == CU_STREAM_CAPTURE_STATUS_ACTIVE ? id : 0;
}

static void memset_zero(const at::Tensor& tensor) {
    TORCH_CHECK(tensor.is_cuda(), "scratch initialization requires a CUDA tensor");
    TORCH_CHECK(tensor.is_contiguous(), "scratch initialization requires contiguous storage");
    c10::cuda::CUDAGuard guard(tensor.device());
    if (tensor.numel() == 0) return;
    CU_CHECK(cuMemsetD8Async(
        reinterpret_cast<CUdeviceptr>(tensor.data_ptr()), 0,
        tensor.numel() * tensor.element_size(),
        at::cuda::getCurrentCUDAStream(tensor.get_device()).stream()));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("memset_zero", &memset_zero);
    m.def("stream_capture_id", &stream_capture_id);
    m.def("module_load_data", &module_load_data,
          py::arg("ptx"), py::arg("optimization_level") = -1);
    m.def("module_unload", &module_unload);
    m.def("module_get_function", &module_get_function);
    m.def("resident_clusters", &resident_clusters);
    m.def("launch_kernel", &launch_kernel,
          py::arg("function_handle"),
          py::arg("grid_dim"),
          py::arg("block_dim"),
          py::arg("params"),
          py::arg("shared_mem_bytes") = 0,
          py::arg("cooperative") = false);
}
"""


class _LauncherExtension(Protocol):
    def memset_zero(self, tensor: torch.Tensor) -> None: ...

    def stream_capture_id(self) -> int: ...

    def module_load_data(
        self, ptx: str | bytes, optimization_level: int,
    ) -> int: ...

    def module_unload(self, module: int) -> None: ...

    def module_get_function(self, module: int, name: str) -> int: ...

    def resident_clusters(
        self,
        function: int,
        block_dim: tuple[int, int, int],
        cluster_dim: tuple[int, int, int],
        shared_mem_bytes: int,
    ) -> int: ...

    def launch_kernel(
        self,
        function: int,
        grid_dim: tuple[int, int, int],
        block_dim: tuple[int, int, int],
        params: list[object],
        shared_mem_bytes: int,
        cooperative: bool = False,
    ) -> None: ...


@cache
def _get_ext() -> _LauncherExtension:
    """JIT-build the C++ launcher extension (cached after first call)."""
    return cast(
        _LauncherExtension,
        load_inline(
            name="ayla_ptx_launcher",
            cpp_sources=[_LAUNCHER_CPP],
            extra_ldflags=["-lcuda"],  # CUDA Driver API
            with_cuda=True,
            verbose=False,
        ),
    )


def current_capture_id() -> int:
    """Return the current CUDA capture identity, or zero outside capture."""
    return _get_ext().stream_capture_id()


def memset_zero(tensor: torch.Tensor) -> None:
    """Initialize contiguous CUDA scratch on its current stream.

    CUDA graph capture records a memset node rather than a zero-fill kernel.
    """
    _get_ext().memset_zero(tensor)


def assemble_ptx(kernel: PtxKernel, ptxas: str | Path) -> bytes:
    """Assemble ``kernel``'s PTX into the cubin the driver's JIT would make.

    The options mirror ``module_load_data``'s JIT options, so a ``ptxas``
    from the driver's CUDA release emits identical SASS. Needs no GPU.
    """
    target = re.search(r"^\s*\.target\s+(\w+)", kernel.ptx, re.MULTILINE)
    if target is None:
        raise ValueError(f"{kernel.name}: PTX names no .target")
    level = kernel.ptx_optimization_level
    options = ["-lineinfo", *([] if level is None or level < 0 else [f"-O{level}"])]
    with tempfile.TemporaryDirectory() as directory:
        source, image = Path(directory, "kernel.ptx"), Path(directory, "kernel.cubin")
        source.write_text(kernel.ptx)
        result = subprocess.run(
            [str(ptxas), f"-arch={target[1]}", *options, str(source), "-o", str(image)],
            capture_output=True, text=True,
        )
        if result.returncode:
            raise RuntimeError(f"{kernel.name}: ptxas failed: {result.stderr.strip()}")
        return image.read_bytes()




class PtxLauncher:
    """Opaque host-side function that launches a PTX kernel.

    Constructed from a :class:`PtxKernel`, and optionally the cubin
    :func:`assemble_ptx` made from it, which is then loaded instead of
    JIT-compiling the PTX. Calling the instance with tensors performs all
    required host-side setup and issues the launch on the current torch CUDA
    stream.
    """

    def __init__(
        self,
        kernel: PtxKernel,
        image: bytes | None = None,
    ):
        self._ext: _LauncherExtension | None = None
        self._kernel = kernel
        self._image = image
        self._optimization_level = kernel.ptx_optimization_level
        self._module: int | None = None
        self._function: int | None = None
        # Map kernel arg index → user tensor index.
        self._arg_to_tensor: dict[int, int] = {}
        ti = 0
        for i, typ in enumerate(kernel.signature):
            if isinstance(typ, GmemTensorType):
                self._arg_to_tensor[i] = ti
                ti += 1

    def ensure_loaded(self) -> None:
        """Load the cubin, or JIT-compile the PTX, without launching."""
        if self._module is None:
            self._ext = _get_ext()
            # The driver takes a cubin through the same call; a cubin carries
            # its own code, so the JIT options do not apply to it.
            self._module = self._ext.module_load_data(
                self._kernel.ptx if self._image is None else self._image,
                self._optimization_level
                if self._optimization_level is not None else -1,
            )
            self._function = self._ext.module_get_function(
                self._module, self._kernel.name,
            )

    @property
    def name(self):
        return self._kernel.name

    @property
    def signature(self):
        return self._kernel.signature

    @property
    def cluster_jobs(self) -> int:
        """Count physical clusters launched by this kernel."""
        return prod(self._kernel.grid_dim) // prod(self._kernel.cluster_dim or (1, 1, 1))

    def resident_clusters(self) -> int:
        """Query capacity in whole clusters on the current CUDA device.

        For an unclustered kernel, each block counts as a cluster of one.
        """
        self.ensure_loaded()
        assert self._ext is not None and self._function is not None
        return self._ext.resident_clusters(
            self._function,
            self._kernel.block_dim,
            self._kernel.cluster_dim or (1, 1, 1),
            self._kernel.shared_mem_bytes,
        )

    def __call__(self, *tensors) -> None:
        self.ensure_loaded()
        assert self._ext is not None
        assert self._function is not None
        params = self._build_params(tensors)
        self._assert_params(params)
        launch_args = (
            self._function, self._kernel.grid_dim, self._kernel.block_dim,
            params, self._kernel.shared_mem_bytes,
        )
        if self._kernel.cooperative:
            self._ext.launch_kernel(*launch_args, cooperative=True)
        else:
            self._ext.launch_kernel(*launch_args)

    def _build_params(self, tensors):
        params = []
        for i, typ in enumerate(self._kernel.signature):
            if isinstance(typ, GmemTensorType):
                params.append(tensors[self._arg_to_tensor[i]])
            elif isinstance(typ, TmaDescType):
                layout = physical_layout(typ)
                block_width, block_order = (
                    (0, "row_major") if layout is None else layout
                )
                params.append((
                    tensors[self._arg_to_tensor[typ.arg_idx]],
                    list(typ.tile_sizes),
                    typ.swizzle or "",
                    block_width,
                    block_order,
                    typ.l2_promotion or "",
                ))
        return params

    @staticmethod
    def _assert_params(params: list) -> None:
        for i, p in enumerate(params):
            if isinstance(p, torch.Tensor):
                assert p.is_cuda, f"param {i}: expected CUDA tensor, got {p.device}"
            elif isinstance(p, tuple):
                assert len(p) == 6, f"param {i}: expected 6-tuple, got {len(p)}"
                t, tile, swz, block_width, block_order, promotion = p
                assert isinstance(t, torch.Tensor) and t.is_cuda, (
                    f"param {i}: first element must be a CUDA tensor"
                )
                assert isinstance(tile, list) and all(isinstance(x, int) for x in tile), (
                    f"param {i}: second element must be list[int]"
                )
                assert isinstance(swz, str), f"param {i}: third element must be str"
                assert isinstance(block_width, int) and block_width >= 0, (
                    f"param {i}: fourth element must be a nonnegative int"
                )
                assert block_order in ("row_major", "block_major"), (
                    f"param {i}: fifth element must be a supported block order"
                )
                assert promotion in ("", "64B", "128B", "256B"), (
                    f"param {i}: sixth element must be a supported L2 promotion"
                )
            else:
                raise TypeError(f"param {i}: expected Tensor or tuple, got {type(p)}")

    def __del__(self):
        if self._module is None or self._ext is None:
            return
        try:
            self._ext.module_unload(self._module)
        except Exception:
            pass


def make_ptx_launcher(
    kernel: PtxKernel, image: bytes | None = None,
) -> PtxLauncher:
    return PtxLauncher(kernel, image)
