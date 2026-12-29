
# Copy example folder for microStamp
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/samples DESTINATION share/microStamp_examples)

# Install potential files so they are found via ONIKA_DATA_PATH at runtime.
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/potentials/ DESTINATION share/potentials)

# Add regression tests for microStamp
if(ONIKA_REGRESSION_TEST_ENABLE)
  file(GLOB_RECURSE POTENTIAL_FILES "${CMAKE_CURRENT_SOURCE_DIR}/potentials/*")
  file(COPY ${POTENTIAL_FILES} DESTINATION "${CMAKE_BINARY_DIR}/contribs/microStamp")
  # check_values creates the reference file when it does not find it in the folder of the test: this one has to be compared
  file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/samples/fluid_friction/check_values_fluid_friction.dat DESTINATION "${CMAKE_BINARY_DIR}/contribs/microStamp")
  AddRegressionTestDir(${CMAKE_CURRENT_SOURCE_DIR}/samples)
endif()

