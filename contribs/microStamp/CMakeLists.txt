
# Copy example folder for microStamp
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/samples DESTINATION share/microStamp_examples)

# Add regression tests for microStamp
if(ONIKA_REGRESSION_TEST_ENABLE)
  file(GLOB_RECURSE POTENTIAL_FILES "${CMAKE_CURRENT_SOURCE_DIR}/potentials/*")
  file(COPY ${POTENTIAL_FILES} DESTINATION "${CMAKE_BINARY_DIR}/contribs/microStamp")
  AddRegressionTestDir(${CMAKE_CURRENT_SOURCE_DIR}/samples)
  # egl_viz samples need the EGL contrib (egl_init operator)
  if(NOT EXANB_BUILD_CONTRIB_EGL)
    file(GLOB egl_runs RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}/samples/egl_viz ${CMAKE_CURRENT_SOURCE_DIR}/samples/egl_viz/*.msp)
    foreach(egl_run ${egl_runs})
      string(REGEX REPLACE ".msp$" "" egl_variant ${egl_run})
      foreach(mode seq mt par)
        if(TEST exaNBody_egl_viz_${egl_variant}_${mode})
          set_tests_properties(exaNBody_egl_viz_${egl_variant}_${mode} PROPERTIES DISABLED TRUE)
        endif()
      endforeach()
    endforeach()
  endif()
endif()

