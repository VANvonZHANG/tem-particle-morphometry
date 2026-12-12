import ctypes as c


def check(status):
    if status:
        raise RuntimeError(f"CUDA returned {status}")


cuda = c.CDLL("libcuda.so.1")
check(cuda.cuInit(0))
count = c.c_int()
check(cuda.cuDeviceGetCount(c.byref(count)))
assert count.value == 1
name = c.create_string_buffer(100)
driver = c.c_int()
check(cuda.cuDeviceGetName(name, len(name), 0))
check(cuda.cuDriverGetVersion(c.byref(driver)))
context = c.c_void_p()
check(cuda.cuDevicePrimaryCtxRetain(c.byref(context), 0))
check(cuda.cuCtxSetCurrent(context))
pointer = c.c_uint64()
output = c.c_ubyte()
check(cuda.cuMemAlloc_v2(c.byref(pointer), c.c_size_t(1)))
try:
    check(cuda.cuMemsetD8_v2(pointer, c.c_ubyte(42), c.c_size_t(1)))
    check(cuda.cuMemcpyDtoH_v2(c.byref(output), pointer, c.c_size_t(1)))
    assert output.value == 42
finally:
    check(cuda.cuMemFree_v2(pointer))
print(f"{name.value.decode()}, {count.value} visible GPU, CUDA driver API {driver.value}, device readback {output.value}")
