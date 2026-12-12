set(TACHYLITE_NATIVE_DIR "${CMAKE_CURRENT_LIST_DIR}")

function(tachylite_attach_qwen4)
  if(NOT TARGET model_qwen4exp OR NOT BASALT_MODELS STREQUAL "qwen4exp")
    message(FATAL_ERROR "The Tachylite native build requires BASALT_MODELS=qwen4exp")
  endif()

  # Rename only the donor call at the point where a loaded session is ready.
  set_property(SOURCE src/models/qwen4exp/serve/qfn_serve.cpp APPEND PROPERTY
    COMPILE_DEFINITIONS run_session=tachylite_session)
  get_target_property(loader_sources basalt SOURCES)
  list(REMOVE_ITEM loader_sources src/program/generate.cpp)
  add_library(tachylite_qwen4 SHARED "${TACHYLITE_NATIVE_DIR}/qwen4.cpp" ${loader_sources})
  target_include_directories(tachylite_qwen4 PRIVATE src "${CMAKE_BINARY_DIR}/generated")
  target_link_libraries(tachylite_qwen4 PRIVATE models serve_shared engine_session CUDA::cudart)
endfunction()

cmake_language(DEFER CALL tachylite_attach_qwen4)
