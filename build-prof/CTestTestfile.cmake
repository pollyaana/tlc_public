# CMake generated Testfile for 
# Source directory: /mnt/c/Users/Полина/мпр/tlc
# Build directory: /mnt/c/Users/Полина/мпр/tlc/build-prof
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(unit "/mnt/c/Users/Полина/мпр/tlc/build-prof/tlc_tests" "/mnt/c/Users/Полина/мпр/tlc/data")
set_tests_properties(unit PROPERTIES  _BACKTRACE_TRIPLES "/mnt/c/Users/Полина/мпр/tlc/CMakeLists.txt;40;add_test;/mnt/c/Users/Полина/мпр/tlc/CMakeLists.txt;0;")
add_test(fuzz_smoke "/mnt/c/Users/Полина/мпр/tlc/build-prof/tlc_fuzz" "5000" "1")
set_tests_properties(fuzz_smoke PROPERTIES  _BACKTRACE_TRIPLES "/mnt/c/Users/Полина/мпр/tlc/CMakeLists.txt;45;add_test;/mnt/c/Users/Полина/мпр/tlc/CMakeLists.txt;0;")
add_test(python_tlcpy "/usr/bin/python3.10" "-m" "pytest" "-q" "-p" "no:cacheprovider" "python/tests")
set_tests_properties(python_tlcpy PROPERTIES  WORKING_DIRECTORY "/mnt/c/Users/Полина/мпр/tlc" _BACKTRACE_TRIPLES "/mnt/c/Users/Полина/мпр/tlc/CMakeLists.txt;128;add_test;/mnt/c/Users/Полина/мпр/tlc/CMakeLists.txt;0;")
add_test(python_publicpc "/usr/bin/python3.10" "-m" "pytest" "-q" "-p" "no:cacheprovider" "analogs/publicPC/tests" "-k" "not T5")
set_tests_properties(python_publicpc PROPERTIES  WORKING_DIRECTORY "/mnt/c/Users/Полина/мпр/tlc" _BACKTRACE_TRIPLES "/mnt/c/Users/Полина/мпр/tlc/CMakeLists.txt;130;add_test;/mnt/c/Users/Полина/мпр/tlc/CMakeLists.txt;0;")
add_test(control_examples "/usr/bin/python3.10" "scripts/check_control.py" "--tlc" "/mnt/c/Users/Полина/мпр/tlc/build-prof/tlc")
set_tests_properties(control_examples PROPERTIES  WORKING_DIRECTORY "/mnt/c/Users/Полина/мпр/tlc" _BACKTRACE_TRIPLES "/mnt/c/Users/Полина/мпр/tlc/CMakeLists.txt;132;add_test;/mnt/c/Users/Полина/мпр/tlc/CMakeLists.txt;0;")
