# ./quadrants/rhi/CMakeLists.txt

set(QUADRANTS_DEVICE_API qd_device_api)
add_library(${QUADRANTS_DEVICE_API} STATIC)
target_sources(${QUADRANTS_DEVICE_API}
  PRIVATE
    arch.cpp
    device.cpp
    device_capability.cpp
  )

target_include_directories(${QUADRANTS_DEVICE_API}
  PRIVATE
    ${PROJECT_SOURCE_DIR}
  )

target_include_directories(${QUADRANTS_DEVICE_API} SYSTEM
    PRIVATE
      ${PROJECT_SOURCE_DIR}/external/spdlog/include
    )

if (QD_WITH_METAL)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DQD_WITH_METAL")
    add_subdirectory(metal)
    target_link_libraries(${QUADRANTS_DEVICE_API} PRIVATE metal_rhi)
endif()

if (QD_WITH_VULKAN)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DQD_WITH_VULKAN")
    if (APPLE)
        # build.py provisions the pinned MoltenVK translator independently of the Vulkan SDK.
        if(NOT "$ENV{MOLTENVK_DIR}" STREQUAL "")
            set(MOLTEN_VK "$ENV{MOLTENVK_DIR}/libMoltenVK.dylib" CACHE FILEPATH "Bundled MoltenVK dylib" FORCE)
        endif()
        if(NOT EXISTS "${MOLTEN_VK}")
            message(FATAL_ERROR
                "MoltenVK: set MOLTENVK_DIR to the directory containing libMoltenVK.dylib "
                "or run ./build.py --shell to provision the pinned driver.")
        endif()
        message(STATUS "MoltenVK: using ${MOLTEN_VK}")
        configure_file(${MOLTEN_VK} ${CMAKE_BINARY_DIR}/libMoltenVK.dylib COPYONLY)
        install(FILES ${CMAKE_BINARY_DIR}/libMoltenVK.dylib DESTINATION ${INSTALL_LIB_DIR}/runtime)
    endif()
    add_subdirectory(vulkan)

    # TODO: this dependency is here because program.cpp includes vulkan_program.h
    # Should be removed
    target_link_libraries(${QUADRANTS_DEVICE_API} PUBLIC vulkan_rhi)
endif ()

if(QD_WITH_LLVM)
    add_subdirectory(cpu)
    target_link_libraries(${QUADRANTS_DEVICE_API} PUBLIC cpu_rhi)

    if (QD_WITH_CUDA)
        add_subdirectory(cuda)
        target_link_libraries(${QUADRANTS_DEVICE_API} PUBLIC cuda_rhi)
    endif()

    if (QD_WITH_AMDGPU)
        add_subdirectory(amdgpu)
        target_link_libraries(${QUADRANTS_DEVICE_API} PUBLIC amdgpu_rhi)
    endif()

    add_subdirectory(llvm)
    target_link_libraries(${QUADRANTS_DEVICE_API} PUBLIC llvm_rhi)
endif()

add_subdirectory(interop)
target_link_libraries(${QUADRANTS_DEVICE_API} PUBLIC interop_rhi)

add_subdirectory(common)
target_link_libraries(${QUADRANTS_DEVICE_API} PUBLIC common_rhi)

# Generate shared library
add_library(qd_device_api_shared SHARED public_device.h)
target_link_libraries(qd_device_api_shared PUBLIC ${QUADRANTS_DEVICE_API})

# When building targets on Windows using Ninja + MSVC, the linker requires at least 1 object file
# to work properly, else link.exe would complain about LNK4001 warning, and fail afterwards.
# Adding a dummy file to workaround this.
target_sources(qd_device_api_shared PRIVATE dummy.cpp)
