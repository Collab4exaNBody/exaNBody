
# Copy example folder for microStamp
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/samples DESTINATION share/microStamp_examples)

# Install potential files so they are found via ONIKA_DATA_PATH at runtime.
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/potentials/ DESTINATION share/potentials)

# Add regression tests for microStamp
if(ONIKA_REGRESSION_TEST_ENABLE)
  file(GLOB_RECURSE POTENTIAL_FILES "${CMAKE_CURRENT_SOURCE_DIR}/potentials/*")
  file(COPY ${POTENTIAL_FILES} DESTINATION "${CMAKE_BINARY_DIR}/contribs/microStamp")
  # check_values creates the reference file when it does not find it in the folder of the test: these have to be compared
  file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/samples/fluid_friction/check_values_fluid_friction.dat DESTINATION "${CMAKE_BINARY_DIR}/contribs/microStamp")
  file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/samples/deterministic/check_values_lattice_periodic_faces.dat" DESTINATION "${CMAKE_BINARY_DIR}/contribs/microStamp")
  AddRegressionTestDir(${CMAKE_CURRENT_SOURCE_DIR}/samples)
  # Reference files of check_values, which creates them when they are not in the folder of the tests. Written on Linux:
  # the random numbers of the initial positions are different with the standard library of macOS.
  if(NOT APPLE)
    file(GLOB REFERENCE_FILES "${CMAKE_CURRENT_SOURCE_DIR}/samples/benchmark_lj_snap/*.dat" "${CMAKE_CURRENT_SOURCE_DIR}/samples/deterministic/*.dat")
    file(COPY ${REFERENCE_FILES} DESTINATION "${CMAKE_BINARY_DIR}/contribs/microStamp")
  endif()
endif()

