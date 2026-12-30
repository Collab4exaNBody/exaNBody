
# Copy example folder for microStamp
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/samples DESTINATION share/microStamp_examples)

# Install potential files so they are found via ONIKA_DATA_PATH at runtime.
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/potentials/ DESTINATION share/potentials)

# Add regression tests for microStamp
if(ONIKA_REGRESSION_TEST_ENABLE)
  file(GLOB_RECURSE POTENTIAL_FILES "${CMAKE_CURRENT_SOURCE_DIR}/potentials/*")
  file(COPY ${POTENTIAL_FILES} DESTINATION "${CMAKE_BINARY_DIR}/contribs/microStamp")
  # without its reference file, check_values compares nothing
  file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/samples/deterministic/check_values_lattice_periodic_faces.dat" DESTINATION "${CMAKE_BINARY_DIR}/contribs/microStamp")
  AddRegressionTestDir(${CMAKE_CURRENT_SOURCE_DIR}/samples)
endif()

