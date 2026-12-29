cmake_minimum_required(VERSION 3.15)
project(lunar_lander)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall")

#Librerie da trovare
find_package(Eigen3 QUIET)
find_package(OpenCV REQUIRED)
message(STATUS "OpenCV ${OpenCV_VERSION} trovata")

# AddressSanitizer
#add_compile_options(-fsanitize=address -g)
#add_link_options(-fsanitize=address)
add_executable(main ./src/main.cpp)
add_executable(evolution ./src/evolution.cpp)
add_executable(lunar_lander ./src/lunar_lander.cpp)
add_executable(test ./src/test.cpp)


if(Eigen3_FOUND)
    target_link_libraries(lunar_lander Eigen3::Eigen)
    target_link_libraries(main Eigen3::Eigen)
    target_link_libraries(evolution Eigen3::Eigen)
    target_link_libraries(test Eigen3::Eigen)
else()
    message(STATUS "Eigen non trovata: uso libs/eigen")
    target_include_directories(lunar_lander PRIVATE libs/eigen)
endif()
target_link_libraries(lunar_lander ${OpenCV_LIBS})
target_link_libraries(main ${OpenCV_LIBS})
