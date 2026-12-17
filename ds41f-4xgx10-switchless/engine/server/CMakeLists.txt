add_executable(dsgb10_rank main.cpp cmd.cpp serve.cpp)
target_link_libraries(dsgb10_rank PRIVATE dsmodel)
add_executable(weave_model tests/weave_model.cpp)  # the interleave's decisions (weave.h), model checked
add_executable(policy_hash_test tests/policy_hash_test.cpp)
