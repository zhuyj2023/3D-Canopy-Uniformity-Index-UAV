"""Optional OpenCL forest inference using the packed native-study models.

The Windows OpenCL runtime is loaded only when this backend is instantiated.
Use one context per process and close it when processing finishes.
"""

import ctypes as ct

import numpy as np

from native_forests import ARRAY_DTYPES, MEMBERS, TRAITS, ForestCache


_HANDLE = ct.c_void_p
_UINT = ct.c_uint
_ULONG = ct.c_uint64
_INT = ct.c_int
_SIZE = ct.c_size_t
_P = ct.POINTER

_DEVICE_DOUBLE_FP_CONFIG = 0x1032
_PROGRAM_BUILD_LOG = 0x1183
_DEVICE_GPU = 1 << 2
_MEM_READ_WRITE = 1
_MEM_READ_ONLY = 4
_MEM_COPY_HOST_PTR = 32
_WORK_GROUP_SIZE = 64


_SOURCE = b"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

__kernel void forest(
    __global const float *x, __global const int *column_start,
    int n, int prediction_group, int n_traits, int n_members, int n_trees,
    __global const short *feature, __global const short *left,
    __global const short *right, __global const double *threshold,
    __global const double *value, __global const long *roots,
    __global const double *weights, __global double *out
) {
    size_t row = get_global_id(0);
    int trait = get_global_id(1);
    if (row >= n) return;

    size_t column_offset = (size_t)column_start[trait];
    size_t trait_offset = (size_t)(prediction_group * n_traits + trait) * n_members;
    double prediction = 0.0;
    for (int m = 0; m < n_members; m++) {
        double sum = 0.0;
        for (int j = 0; j < n_trees; j++) {
            long root = roots[(trait_offset + m) * n_trees + j];
            long node = root;
            while (left[node] >= 0) {
                size_t col = column_offset + feature[node];
                double input = x[col * n + row];
                node = root + (input <= threshold[node] ? left[node] : right[node]);
            }
            sum += value[node];
        }
        prediction += weights[trait_offset + m] * (sum / (double)n_trees);
    }
    out[(size_t)trait * n + row] = prediction;
}
"""


def _check(code, operation):
    if code != 0:
        raise RuntimeError(f"OpenCL {operation} returned error {code}")


class _Runtime:
    def __init__(self):
        try:
            self.library = ct.WinDLL("OpenCL.dll")
        except (AttributeError, OSError) as exc:
            raise RuntimeError("The Windows OpenCL runtime is unavailable") from exc

        self.platform_ids = self.bind("clGetPlatformIDs", _INT, _UINT, _P(_HANDLE), _P(_UINT))
        self.device_ids = self.bind("clGetDeviceIDs", _INT, _HANDLE, _ULONG, _UINT, _P(_HANDLE), _P(_UINT))
        self.device_info = self.bind("clGetDeviceInfo", _INT, _HANDLE, _UINT, _SIZE, _HANDLE, _P(_SIZE))
        self.context = self.bind("clCreateContext", _HANDLE, _HANDLE, _UINT, _P(_HANDLE), _HANDLE, _HANDLE, _P(_INT))
        self.queue = self.bind("clCreateCommandQueue", _HANDLE, _HANDLE, _HANDLE, _ULONG, _P(_INT))
        self.program = self.bind("clCreateProgramWithSource", _HANDLE, _HANDLE, _UINT, _P(ct.c_char_p), _P(_SIZE), _P(_INT))
        self.build = self.bind("clBuildProgram", _INT, _HANDLE, _UINT, _P(_HANDLE), ct.c_char_p, _HANDLE, _HANDLE)
        self.build_info = self.bind("clGetProgramBuildInfo", _INT, _HANDLE, _HANDLE, _UINT, _SIZE, _HANDLE, _P(_SIZE))
        self.kernel = self.bind("clCreateKernel", _HANDLE, _HANDLE, ct.c_char_p, _P(_INT))
        self.buffer = self.bind("clCreateBuffer", _HANDLE, _HANDLE, _ULONG, _SIZE, _HANDLE, _P(_INT))
        self.set_arg = self.bind("clSetKernelArg", _INT, _HANDLE, _UINT, _SIZE, _HANDLE)
        self.enqueue = self.bind("clEnqueueNDRangeKernel", _INT, _HANDLE, _HANDLE, _UINT, _P(_SIZE), _P(_SIZE), _P(_SIZE), _UINT, _HANDLE, _HANDLE)
        self.read = self.bind("clEnqueueReadBuffer", _INT, _HANDLE, _HANDLE, _UINT, _SIZE, _SIZE, _HANDLE, _UINT, _HANDLE, _HANDLE)
        self.release_buffer = self.bind("clReleaseMemObject", _INT, _HANDLE)
        self.release_kernel = self.bind("clReleaseKernel", _INT, _HANDLE)
        self.release_program = self.bind("clReleaseProgram", _INT, _HANDLE)
        self.release_queue = self.bind("clReleaseCommandQueue", _INT, _HANDLE)
        self.release_context = self.bind("clReleaseContext", _INT, _HANDLE)

    def bind(self, name, output, *inputs):
        function = getattr(self.library, name)
        function.restype = output
        function.argtypes = inputs
        return function

    def gpu_device(self):
        count = _UINT()
        _check(self.platform_ids(0, None, ct.byref(count)), "platform count")
        platforms = (_HANDLE * count.value)()
        _check(self.platform_ids(count, platforms, None), "platform list")
        # OpenCL floating-point configuration bits: denorm, INF/NAN, round to
        # nearest. These preserve the comparisons and accumulation in the CPU.
        required_fp_flags = 0b111
        for platform in platforms:
            status = self.device_ids(platform, _DEVICE_GPU, 0, None, ct.byref(count))
            if status == -1:
                continue
            _check(status, "GPU device count")
            devices = (_HANDLE * count.value)()
            _check(self.device_ids(platform, _DEVICE_GPU, count, devices, None), "GPU device list")
            for candidate in devices:
                config = _ULONG()
                status = self.device_info(candidate, _DEVICE_DOUBLE_FP_CONFIG, ct.sizeof(config), ct.byref(config), None)
                if not status and config.value & required_fp_flags == required_fp_flags:
                    return _HANDLE(candidate)
        raise RuntimeError("No OpenCL GPU found with suitable double-precision arithmetic")


class OpenCLForest(ForestCache):
    """Lazily use native GPU inference for a packed, verified forest cache."""

    def __init__(self, directory):
        super().__init__(directory)
        self.runtime = _Runtime()
        self.context = self.queue = self.program = self.kernel = None
        self.forest_buffers = []
        self.point_buffers = []
        self.matrices = None
        try:
            self._open()
        except BaseException:
            self.close()
            raise

    def _open(self):
        cl = self.runtime
        device = cl.gpu_device()
        status = _INT()
        self.context = cl.context(None, 1, ct.byref(device), None, None, ct.byref(status))
        _check(status.value, "context creation")
        self.queue = cl.queue(self.context, device, 0, ct.byref(status))
        _check(status.value, "queue creation")
        source = ct.c_char_p(_SOURCE)
        self.program = cl.program(self.context, 1, ct.byref(source), None, ct.byref(status))
        _check(status.value, "program creation")
        build = cl.build(self.program, 1, ct.byref(device), b"-cl-std=CL1.2", None, None)
        if build:
            size = _SIZE()
            cl.build_info(self.program, device, _PROGRAM_BUILD_LOG, 0, None, ct.byref(size))
            log = ct.create_string_buffer(size.value)
            cl.build_info(self.program, device, _PROGRAM_BUILD_LOG, size, log, None)
            raise RuntimeError(f"OpenCL program build failed ({build}): {log.value.decode('utf-8', errors='replace')}")
        self.kernel = cl.kernel(self.program, b"forest", ct.byref(status))
        _check(status.value, "kernel creation")
        for field in (*ARRAY_DTYPES, "roots", "weights"):
            self.forest_buffers.append(self._buffer(np.ascontiguousarray(self.arrays[field])))

    def _buffer(self, x=None, size=0):
        if x is None:
            flags, ptr = _MEM_READ_WRITE, None
        else:
            flags, ptr, size = _MEM_READ_ONLY | _MEM_COPY_HOST_PTR, x.ctypes.data, x.nbytes
        status = _INT()
        buffer = self.runtime.buffer(self.context, flags, size, ptr, ct.byref(status))
        _check(status.value, "buffer allocation")
        return buffer

    def standardized(self, matrix, feature_names):
        scaled = super().standardized(matrix, feature_names)
        for array in scaled:
            array.flags.writeable = False
        return scaled

    def _release_points(self):
        for buffer in self.point_buffers:
            self.runtime.release_buffer(buffer)
        self.point_buffers.clear()
        self.matrices = None

    def _upload_points(self, matrices, n):
        if self.matrices is not None and all(a is b and not a.flags.writeable for a, b in zip(matrices, self.matrices)):
            return
        self._release_points()
        packed = np.concatenate([matrix.ravel(order="F") for matrix in matrices])
        starts = np.asarray([0, *np.cumsum([m.shape[1] for m in matrices[:-1]])], dtype=np.int32)
        self.point_buffers.append(self._buffer(packed))
        self.point_buffers.append(self._buffer(starts))
        self.point_buffers.append(self._buffer(size=n * len(TRAITS) * np.dtype(np.float64).itemsize))
        if all(not m.flags.writeable for m in matrices):
            self.matrices = tuple(matrices)

    def predict(self, matrices, split, annual_id):
        if not self.kernel:
            raise RuntimeError("The OpenCL forest context is closed")
        if len(matrices) != len(TRAITS):
            raise ValueError("Expected one standardized feature matrix per trait")
        n = len(matrices[0])
        if any(m.ndim != 2 or len(m) != n or m.dtype != np.float32 or m.shape[1] != len(self.design[trait]["features"])
               for m, trait in zip(matrices, TRAITS)):
            raise ValueError("Expected aligned float32 matrices in the saved feature order")
        out = np.empty((len(TRAITS), n), dtype=np.float64)
        if n == 0:
            return out.T.copy()

        self._upload_points(matrices, n)
        points, offsets, result = self.point_buffers
        cl = self.runtime
        group_size = self.arrays["roots"].shape[1]
        fold = int(self.arrays["folds"][split - 1, annual_id - 1])
        group = (split - 1) * group_size + fold
        args = (
            _HANDLE(points), _HANDLE(offsets), _INT(n), _INT(group),
            _INT(len(TRAITS)), _INT(len(MEMBERS)), _INT(self.arrays["roots"].shape[-1]),
            *map(_HANDLE, self.forest_buffers), _HANDLE(result),
        )
        for i, arg in enumerate(args):
            _check(cl.set_arg(self.kernel, i, ct.sizeof(arg), ct.byref(arg)), f"kernel argument {i}")
        rounded = (n + _WORK_GROUP_SIZE - 1) // _WORK_GROUP_SIZE * _WORK_GROUP_SIZE
        global_size = (_SIZE * 2)(rounded, len(TRAITS))
        local_size = (_SIZE * 2)(_WORK_GROUP_SIZE, 1)
        _check(cl.enqueue(self.queue, self.kernel, 2, None, global_size, local_size, 0, None, None), "kernel launch")
        _check(cl.read(self.queue, result, 1, 0, out.nbytes, out.ctypes.data, 0, None, None), "prediction copy")
        return out.T.copy()

    def close(self):
        self._release_points()
        for buffer in self.forest_buffers:
            self.runtime.release_buffer(buffer)
        self.forest_buffers.clear()
        for attr in ("kernel", "program", "queue", "context"):
            value = getattr(self, attr)
            if value:
                getattr(self.runtime, f"release_{attr}")(value)
                setattr(self, attr, None)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, tb):
        self.close()
