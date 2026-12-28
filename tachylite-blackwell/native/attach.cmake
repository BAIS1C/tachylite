set(TACHYLITE_NATIVE_DIR "${CMAKE_CURRENT_LIST_DIR}")

function(tachylite_attach_native)
  if(NOT BASALT_MODELS)
    message(FATAL_ERROR "The Tachylite native build requires BASALT_MODELS to be set")
  endif()
  if(NOT TARGET basalt)
    message(FATAL_ERROR "The Tachylite native build requires the basalt executable target")
  endif()

  # Rename only the donor call at the point where a loaded session is ready.
  if(TARGET model_qwen4exp AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/models/qwen4exp/serve/serve.cpp")
    set_property(SOURCE src/models/qwen4exp/serve/serve.cpp APPEND PROPERTY
      COMPILE_DEFINITIONS run_session=tachylite_session)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/program/generate/adapter.cpp")
    set_property(SOURCE src/program/generate/adapter.cpp APPEND PROPERTY
      COMPILE_DEFINITIONS run_session=tachylite_session)
  endif()

  get_target_property(loader_sources basalt SOURCES)
  list(REMOVE_ITEM loader_sources src/program/generate.cpp)

  add_library(tachylite_native SHARED "${TACHYLITE_NATIVE_DIR}/bridge.cpp" ${loader_sources})
  target_include_directories(tachylite_native PRIVATE
    src
    include
    "${CMAKE_BINARY_DIR}/generated"
    "${CMAKE_BINARY_DIR}/stamp"
    ${CUDAToolkit_INCLUDE_DIRECTORIES})
  target_link_libraries(tachylite_native PRIVATE
    models
    serve_shared
    engine_session
    tokenizer
    grammar
    spec
    CUDA::cudart)
  # `src/program/cli/startup.cpp` includes the commit stamp this target writes.
  add_dependencies(tachylite_native git_stamp)

  if(TARGET model_qwen4exp AND BASALT_MODELS STREQUAL "qwen4exp")
    add_library(tachylite_qwen4 SHARED "${TACHYLITE_NATIVE_DIR}/qwen4.cpp" ${loader_sources})
    target_include_directories(tachylite_qwen4 PRIVATE src "${CMAKE_BINARY_DIR}/generated" "${CMAKE_BINARY_DIR}/stamp")
    target_link_libraries(tachylite_qwen4 PRIVATE models serve_shared engine_session CUDA::cudart)
  endif()
endfunction()

cmake_language(DEFER CALL tachylite_attach_native)
