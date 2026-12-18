// Included in namespace bjg. Limit every barrier grid to its resident CTAs.
template<class Kernel, class... Args>
static int resident_ram_sized(cudaStream_t stream, Kernel kernel, unsigned requested, size_t bytes, Args... args) {
  int device, supported, sms, active;
  if (auto err = cudaGetDevice(&device); err != cudaSuccess) return err;
  if (auto err = cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, device);
      err != cudaSuccess) return err;
  if (!supported) return cudaErrorNotSupported;
  if (auto err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
      err != cudaSuccess) return err;
  if (bytes)
    if (auto err = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,int(bytes));
        err != cudaSuccess) return err;
  if (auto err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, kBlockThreads, bytes);
      err != cudaSuccess) return err;
  if (!requested || sms <= 0 || active <= 0) return cudaErrorInvalidConfiguration;
  const unsigned limit = unsigned(sms * active);
  void* params[] = {static_cast<void*>(&args)...};
  return cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel),
      requested < limit ? requested : limit, kBlockThreads, params, bytes, stream);
}

template<class Kernel, class... Args>
static int resident_ram(cudaStream_t stream, Kernel kernel, unsigned requested, Args... args) {
  return resident_ram_sized(stream,kernel,requested,0,args...);
}
