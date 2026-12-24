// Copyright Salvatore Pennacchio 2026.
// Portability of the headers: M_PI is not part of the C++ standard (it is missing under -std=c++17 on MinGW and in strict mode of other compilers).
#ifndef DENSE_AI_PORTABLE_HPP
#define DENSE_AI_PORTABLE_HPP
#include <cmath>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#endif
