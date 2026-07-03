function(probe_cuda_arch compute_arch code_arch out_var)
  set(probe_dir "${CMAKE_BINARY_DIR}/arch_probe/${code_arch}")
  file(MAKE_DIRECTORY "${probe_dir}")
  set(probe_src "${probe_dir}/probe.cu")
  set(probe_obj "${probe_dir}/probe.o")
  file(WRITE "${probe_src}" "extern \"C\" __global__ void probe_kernel(int *x) { if (threadIdx.x == 0) *x = 1; }\n")

  execute_process(
    COMMAND "${CMAKE_CUDA_COMPILER}" -c "${probe_src}" -o "${probe_obj}" "-gencode=arch=${compute_arch},code=${code_arch}"
    RESULT_VARIABLE probe_result
    OUTPUT_VARIABLE probe_stdout
    ERROR_VARIABLE probe_stderr
  )

  file(WRITE "${probe_dir}/compile.log" "command=${CMAKE_CUDA_COMPILER} -c ${probe_src} -o ${probe_obj} -gencode=arch=${compute_arch},code=${code_arch}\nexit=${probe_result}\nstdout:\n${probe_stdout}\nstderr:\n${probe_stderr}\n")

  if(probe_result EQUAL 0)
    set(${out_var} TRUE PARENT_SCOPE)
  else()
    set(${out_var} FALSE PARENT_SCOPE)
  endif()
endfunction()
