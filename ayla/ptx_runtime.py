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

import math
import re
import subprocess
import tempfile
from functools import cache
from pathlib import Path
from typing import Protocol, cast

import torch
from torch.utils.cpp_extension import load_inline

from .gpu_dialect import GmemTensorType, TmaDescType, physical_layout
from .ptx_codegen import PtxKernel
from .torch_custom_call import to_torch_dtype



_LAUNCHER_CPP = r"""
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include <stdexcept>
#include <algorithm>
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
    // Loading before any tensor allocation is supported. PyTorch may defer
    // primary-context creation until its first device allocation.
    CUcontext context = nullptr;
    CU_CHECK(cuCtxGetCurrent(&context));
    if (context == nullptr) {
        auto error = cudaFree(nullptr);
        if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    }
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

static py::dict kernel_resources(
    uintptr_t function_handle,
    std::tuple<int, int, int> grid_dim,
    std::tuple<int, int, int> block_dim,
    std::tuple<int, int, int> cluster_dim,
    int64_t shared_mem_bytes
) {
    auto fn = reinterpret_cast<CUfunction>(function_handle);
    CUdevice device;
    CU_CHECK(cuCtxGetDevice(&device));
    int sms, local, blocks;
    CU_CHECK(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device));
    CU_CHECK(cuFuncGetAttribute(&local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn));
    auto [gx, gy, gz] = grid_dim;
    auto [bx, by, bz] = block_dim;
    auto [cx, cy, cz] = cluster_dim;
    int cluster_size = cx * cy * cz;
    CU_CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, fn, bx * by * bz, shared_mem_bytes));
    int resident_clusters = blocks * sms;
    if (cluster_size > 1) {
        CUlaunchAttribute attr{};
        attr.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
        attr.value.clusterDim = {static_cast<unsigned>(cx), static_cast<unsigned>(cy),
                                 static_cast<unsigned>(cz)};
        CUlaunchConfig config{};
        // A saturated query must remain aligned to the compiled cluster shape.
        config.gridDimX = cx * 4096; config.gridDimY = cy; config.gridDimZ = cz;
        config.blockDimX = bx; config.blockDimY = by; config.blockDimZ = bz;
        config.sharedMemBytes = shared_mem_bytes;
        config.attrs = &attr; config.numAttrs = 1;
        CU_CHECK(cuOccupancyMaxActiveClusters(&resident_clusters, fn, &config));
    }
    py::dict result;
    result["local_bytes_per_thread"] = local;
    result["blocks_per_sm"] = blocks;
    result["resident_clusters"] = resident_clusters;
    result["cluster_jobs"] = static_cast<int64_t>(gx) * gy * gz / cluster_size;
    return result;
}

static void function_allow_nonportable_cluster(uintptr_t function_handle) {
    auto fn = reinterpret_cast<CUfunction>(function_handle);
    CU_CHECK(cuFuncSetAttribute(
        fn, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1
    ));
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
    bool cooperative = false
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
        CUlaunchAttribute attr{};
        attr.id = CU_LAUNCH_ATTRIBUTE_COOPERATIVE;
        attr.value.cooperative = 1;
        CUlaunchConfig config{};
        config.gridDimX = gx; config.gridDimY = gy; config.gridDimZ = gz;
        config.blockDimX = bx; config.blockDimY = by; config.blockDimZ = bz;
        config.sharedMemBytes = static_cast<unsigned int>(shared_mem_bytes);
        config.hStream = stream;
        config.attrs = &attr; config.numAttrs = 1;
        CU_CHECK(cuLaunchKernelEx(&config, fn, arg_ptrs.data(), nullptr));
        return;
    }
    CU_CHECK(cuLaunchKernel(
        fn, gx, gy, gz, bx, by, bz,
        static_cast<unsigned int>(shared_mem_bytes),
        stream, arg_ptrs.data(), /*extra=*/nullptr
    ));
}

static py::dict resident_capacity(uintptr_t handle, int threads,
                                 std::tuple<int, int, int> cluster) {
    auto fn = reinterpret_cast<CUfunction>(handle);
    CUdevice device;
    CU_CHECK(cuCtxGetDevice(&device));
    int smem_sm, static_smem, coop, sms;
    CU_CHECK(cuDeviceGetAttribute(&smem_sm, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, device));
    CU_CHECK(cuDeviceGetAttribute(&coop, CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, device));
    CU_CHECK(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device));
    CU_CHECK(cuFuncGetAttribute(&static_smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn));
    // Reserve more than half an SM's shared memory, so SM-ID ownership
    // cannot be duplicated by multiple resident CTAs on one SM.
    int dynamic = std::max(0, smem_sm / 2 + 256 - static_smem);
    if (dynamic) CU_CHECK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dynamic));
    int blocks;
    CU_CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, threads, dynamic));
    auto [cx, cy, cz] = cluster;
    CUlaunchAttribute attr{};
    attr.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
    attr.value.clusterDim.x = cx; attr.value.clusterDim.y = cy; attr.value.clusterDim.z = cz;
    CUlaunchConfig config{};
    config.gridDimX = sms * cx; config.gridDimY = cy; config.gridDimZ = cz;
    config.blockDimX = threads; config.blockDimY = config.blockDimZ = 1;
    config.sharedMemBytes = dynamic;
    config.attrs = &attr; config.numAttrs = 1;
    int clusters;
    CU_CHECK(cuOccupancyMaxActiveClusters(&clusters, fn, &config));
    py::dict result;
    result["clusters"] = clusters; result["blocks_per_sm"] = blocks;
    result["dynamic_shared_bytes"] = dynamic; result["static_shared_bytes"] = static_smem;
    result["sm_count"] = sms; result["cooperative"] = coop != 0;
    return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("module_load_data", &module_load_data,
          py::arg("ptx"), py::arg("optimization_level") = -1);
    m.def("module_unload", &module_unload);
    m.def("module_get_function", &module_get_function);
    m.def("kernel_resources", &kernel_resources);
    m.def("function_allow_nonportable_cluster", &function_allow_nonportable_cluster);
    m.def("resident_capacity", &resident_capacity);
    m.def("launch_kernel", &launch_kernel,
          py::arg("function_handle"),
          py::arg("grid_dim"),
          py::arg("block_dim"),
          py::arg("params"),
          py::arg("shared_mem_bytes") = 0, py::arg("cooperative") = false);
}
"""


class _LauncherExtension(Protocol):
    def module_load_data(
        self, ptx: str | bytes, optimization_level: int,
    ) -> int: ...

    def module_unload(self, module: int) -> None: ...

    def module_get_function(self, module: int, name: str) -> int: ...

    def kernel_resources(self, function: int, grid: tuple[int, int, int],
                         block: tuple[int, int, int], cluster: tuple[int, int, int],
                         shared_mem_bytes: int) -> dict: ...

    def function_allow_nonportable_cluster(self, function: int) -> None: ...

    def resident_capacity(self, function: int, threads: int,
                          cluster: tuple[int, int, int]) -> dict: ...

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

    Tensor arguments must match the declared shape, strides and dtype.
    Collapsed broadcast/singleton storage and exact transposed coordinate
    views are normalized without copying. Descriptors are checked again
    after transpose and interior-extent preparation.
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
        self._resident_configured = False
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
            try:
                function = self._ext.module_get_function(
                    self._module, self._kernel.name,
                )
                cluster = self._kernel.cluster_dim
                if cluster is not None and math.prod(cluster) > 8:
                    self._ext.function_allow_nonportable_cluster(function)
                self._function = function
            except BaseException:
                # A failed opt-in must not leave a callable, partially loaded
                # function behind for the next call.
                try:
                    self._ext.module_unload(self._module)
                finally:
                    self._module = None
                    self._function = None
                raise

    @property
    def name(self):
        return self._kernel.name

    @property
    def signature(self):
        return self._kernel.signature

    @property
    def kernel(self):
        """The compiled program and launch geometry."""
        return self._kernel

    def resources(self) -> dict:
        """Query placement capacity at this kernel's ordinary resource usage."""
        self.ensure_loaded()
        assert self._ext is not None and self._function is not None
        kernel = self._kernel
        return self._ext.kernel_resources(
            self._function, kernel.grid_dim, kernel.block_dim,
            kernel.cluster_dim or (1, 1, 1), kernel.shared_mem_bytes,
        )

    def __call__(self, *tensors) -> None:
        if self._kernel.requires_residency and not self._resident_configured:
            raise RuntimeError("configure the resident launch before invoking this scheduler")
        params = self._build_params(tensors)
        self._assert_params(params)
        self.ensure_loaded()
        assert self._ext is not None
        assert self._function is not None
        extra = (True,) if self._kernel.cooperative else ()
        self._ext.launch_kernel(
            self._function,
            self._kernel.grid_dim,
            self._kernel.block_dim,
            params,
            self._kernel.shared_mem_bytes,
            *extra,
        )

    def configure_resident_launch(self) -> dict:
        """Prepare one CTA per SM and query the cluster residency bound.

        Call outside graph capture. This reserves dynamic shared memory and
        enables a cooperative launch; the caller must choose a fitting grid.
        """
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("resident launch preparation must precede graph capture")
        self.ensure_loaded()
        assert self._ext is not None and self._function is not None
        capacity = self._ext.resident_capacity(
            self._function, math.prod(self._kernel.block_dim),
            self._kernel.cluster_dim or (1, 1, 1),
        )
        if not capacity["cooperative"] or capacity["blocks_per_sm"] != 1:
            raise RuntimeError("resident scheduler requires cooperative launch and one CTA per SM")
        self._kernel.shared_mem_bytes = capacity["dynamic_shared_bytes"]
        self._kernel.cooperative = True
        self._resident_configured = (
            math.prod(self._kernel.grid_dim)
            <= capacity["clusters"] * math.prod(self._kernel.cluster_dim or (1, 1, 1))
        )
        return capacity

    @staticmethod
    def _tensor_for_type(tensor, typ, label):
        """Preserve the declared address map, including collapsed broadcasts.

        A pointer-only broadcast argument may supply just its nonbroadcast
        storage axes. Exact transposed coordinate representations also share
        the declared address map. Other shape/stride mismatches cannot be
        used to build descriptors or satisfy compiler region proofs.
        """
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{label}: expected Tensor, got {type(tensor)}")
        expected_dtype = to_torch_dtype(typ.dtype)
        if tensor.dtype != expected_dtype:
            raise ValueError(f"{label}: expected dtype {expected_dtype}, got {tensor.dtype}")
        sizes, strides = tuple(typ.sizes), tuple(typ.strides)
        if len(sizes) != len(strides):
            raise ValueError(f"{label}: malformed declared layout {sizes}, {strides}")
        if tuple(tensor.shape) == sizes and tensor.stride() == strides:
            return tensor

        def matches(view, expected_sizes, expected_strides):
            return (view.ndim == len(expected_sizes)
                    and all(size is None or actual == size for actual, size in zip(view.shape, expected_sizes))
                    and all(size == 1 or stride is None or actual == stride
                            for size, actual, stride in zip(view.shape, view.stride(), expected_strides)))

        for transpose in (False, True) if tensor.ndim >= 2 else (False,):
            view = tensor.transpose(-1, -2) if transpose else tensor
            if matches(view, sizes, strides):
                resolved = tuple(actual if expected is None else expected
                                 for actual, expected in zip(view.stride(), strides))
                return view if view.stride() == resolved else view.as_strided(view.shape, resolved)

        active = [axis for axis, (size, stride) in enumerate(zip(sizes, strides)) if size != 1 and stride != 0]
        reduced = tensor
        if tensor.ndim == len(sizes):
            for axis in reversed(range(len(sizes))):
                if axis not in active:
                    if (tensor.shape[axis] != 1 and not
                            (strides[axis] == 0 and tensor.stride(axis) == 0
                             and (sizes[axis] is None or tensor.shape[axis] == sizes[axis]))):
                        break
                    reduced = reduced.select(axis, 0)
        if matches(reduced, [sizes[axis] for axis in active], [strides[axis] for axis in active]):
            shape = list(sizes)
            resolved = list(strides)
            for index, axis in enumerate(active):
                if shape[axis] is None:
                    shape[axis] = reduced.shape[index]
                if resolved[axis] is None:
                    resolved[axis] = reduced.stride(index)
            if all(size is not None for size in shape):
                return tensor.as_strided(shape, [0 if stride is None else stride for stride in resolved])
        raise ValueError(f"{label}: tensor layout {tuple(tensor.shape)}, {tensor.stride()} "
                         f"does not match declared layout {sizes}, {strides}")

    def _build_params(self, tensors):
        if len(tensors) != len(self._arg_to_tensor):
            raise ValueError(f"{self.name}: expected {len(self._arg_to_tensor)} tensors, got {len(tensors)}")
        arguments = {i: self._tensor_for_type(tensors[index], self._kernel.signature[i], f"arg {i}")
                     for i, index in self._arg_to_tensor.items()}
        params = []
        for i, typ in enumerate(self._kernel.signature):
            if isinstance(typ, GmemTensorType):
                params.append(arguments[i])
            elif isinstance(typ, TmaDescType):
                layout = physical_layout(typ)
                block_width, block_order = (
                    (0, "row_major") if layout is None else layout
                )
                if typ.arg_idx not in arguments:
                    raise ValueError(f"param {i}: TMA descriptor does not reference a global argument")
                tensor = arguments[typ.arg_idx]
                extent = typ.attrs.get("global_extent")
                if extent is not None and (type(extent) is not int or extent <= 0):
                    raise ValueError("invalid TMA interior extent")
                if (tensor.ndim >= 2 and tensor.stride(-1) != 1
                        and tensor.stride(-2) == 1):
                    transposed = tensor.transpose(-1, -2)
                    shape_matches = tuple(transposed.shape) == tuple(typ.gmem_type.sizes)
                    if extent is not None:
                        shape_matches = (
                            tuple(transposed.shape[:-1]) == tuple(typ.gmem_type.sizes[:-1])
                            and transposed.shape[-1] >= extent
                        )
                    if (shape_matches
                            and tuple(transposed.stride()) == tuple(typ.gmem_type.strides)):
                        tensor = transposed
                if extent is not None:
                    if not tensor.ndim or not extent <= tensor.shape[-1]:
                        raise ValueError("invalid TMA interior extent")
                    tensor = tensor.narrow(-1, 0, extent)
                tensor = self._tensor_for_type(tensor, typ.gmem_type, f"TMA param {i}")
                params.append((
                    tensor,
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
